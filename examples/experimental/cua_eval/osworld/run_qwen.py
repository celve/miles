"""Run upstream OSWorld's Qwen runner (``scripts/python/run_multienv_qwen.py``) with four runtime additions.

1. ``--provider_name agentenv`` (``provider.py``); every other provider is upstream's.
2. Thinking reaches SGLang: upstream ``QwenAgent`` sends ``enable_thinking`` only to DashScope URLs, and SGLang reads
   it from ``chat_template_kwargs`` (Qwen3.8's template defaults to thinking on), so the agent's
   ``enable_thinking`` (the runner's ``--enable_thinking``, off by default) is sent there.
3. Token usage: every completion's ``usage`` is appended to ``usage.jsonl`` in its task's result directory, which
   upstream's client discards.
4. Past turns replay as generated: upstream folds the server's ``reasoning_content`` into the reply text as
   ``<think>...</think>``, which Qwen3.8's template (it reads only the ``reasoning_content`` field) renders after an
   empty think block of its own. Each past turn is sent back with the server's own ``content`` and
   ``reasoning_content`` instead, so the history is the tokens the model produced (Linyu, NYU-923, 2026-12-19).

Everything else, from arguments to result files, is upstream's. Example, from an OSWorld checkout with the miles
root on PYTHONPATH:

    python -m examples.experimental.cua_eval.osworld.run_qwen --provider_name agentenv --headless \\
        --model qwen3.8-27b --base_url http://127.0.0.1:30000/v1 --api_key EMPTY \\
        --temperature 1.0 --max_steps 100 --num_envs 64 --result_dir results/verified
"""

import json
import logging
import multiprocessing
import os
import sys
import time
from pathlib import Path
from typing import Any

_current_result_dir: str | None = None


def pin_thinking() -> None:
    from mm_agents.qwen import QwenAgent

    if getattr(QwenAgent._build_payload, "_pins_thinking", False):
        return
    original = QwenAgent._build_payload

    def build_payload(self, messages):
        payload = original(self, messages)
        extra_body = dict(payload.get("extra_body") or {})
        extra_body["chat_template_kwargs"] = {
            **extra_body.get("chat_template_kwargs", {}),
            "enable_thinking": bool(self.enable_thinking),
        }
        payload["extra_body"] = extra_body
        return payload

    build_payload._pins_thinking = True
    QwenAgent._build_payload = build_payload


def record_usage(lib_run_single) -> None:
    """Append each completion's usage to ``usage.jsonl`` in the result directory of the task the runner is on."""
    from openai.resources.chat.completions import Completions

    original_run = lib_run_single.run_single_example
    original_create = Completions.create

    def run_single_example(agent, env, example, max_steps, instruction, args, example_result_dir, scores):
        global _current_result_dir
        _current_result_dir = example_result_dir
        try:
            return original_run(agent, env, example, max_steps, instruction, args, example_result_dir, scores)
        finally:
            _current_result_dir = None

    def create(self, *args, **kwargs):
        t0 = time.time()
        response = original_create(self, *args, **kwargs)
        usage = getattr(response, "usage", None)
        if _current_result_dir and usage is not None:
            details = getattr(usage, "completion_tokens_details", None)
            row = {
                "t": round(t0, 3),
                "latency_s": round(time.time() - t0, 3),
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "reasoning_tokens": getattr(details, "reasoning_tokens", None) if details else None,
                "finish_reason": response.choices[0].finish_reason if response.choices else None,
            }
            try:
                with open(os.path.join(_current_result_dir, "usage.jsonl"), "a") as f:
                    f.write(json.dumps(row) + "\n")
            except OSError as e:  # raising would make the runner retry or fail a completion that succeeded
                logging.getLogger("desktopenv.agentenv.usage").warning("usage.jsonl write failed: %s", e)
        return response

    lib_run_single.run_single_example = run_single_example
    Completions.create = create


class _Reply(str):
    """Upstream's merged reply text, still carrying the two fields the server returned."""

    content: Any = None
    reasoning_content: Any = None


def replay_reasoning_separately() -> None:
    from mm_agents.qwen import client
    from mm_agents.qwen import main as qwen_main

    if getattr(qwen_main.build_messages, "_replays_reasoning", False):
        return
    original_merge = client.merge_reasoning_content
    original_build = qwen_main.build_messages

    def merge_reasoning_content(content, reasoning_content):
        reply = _Reply(original_merge(content, reasoning_content))
        reply.content, reply.reasoning_content = content, reasoning_content
        return reply

    def build_messages(*, responses, start_step, total_steps, **kwargs):
        messages = original_build(responses=responses, start_step=start_step, total_steps=total_steps, **kwargs)
        replies = iter(responses[start_step - 1 : total_steps - 1])
        for i, message in enumerate(messages):
            if message["role"] != "assistant":
                continue
            reply = next(replies)
            if isinstance(reply, _Reply):
                replayed = {"role": "assistant", "content": reply.content}
                if reply.reasoning_content is not None:
                    replayed["reasoning_content"] = reply.reasoning_content
                messages[i] = replayed
        return messages

    build_messages._replays_reasoning = True
    client.merge_reasoning_content = merge_reasoning_content
    qwen_main.build_messages = build_messages


def allow_agentenv_choice() -> None:
    import argparse

    original = argparse.ArgumentParser.add_argument

    def add_argument(self, *args, **kwargs):
        if "--provider_name" in args and "choices" in kwargs:
            kwargs["choices"] = [*kwargs["choices"], "agentenv"]
        return original(self, *args, **kwargs)

    argparse.ArgumentParser.add_argument = add_argument


def main() -> None:
    import runpy

    osworld = Path(os.environ.get("OSWORLD_DIR", os.getcwd())).resolve()
    runner = osworld / "scripts/python/run_multienv_qwen.py"
    os.chdir(osworld)
    sys.path.insert(0, str(osworld))
    # The runner forks one process per env; the patches below must be inherited, which spawn would not do.
    multiprocessing.set_start_method("fork", force=True)
    # Upstream's recording updater installs through systemd-run, which the sandbox lacks; it never changes a score.
    os.environ.setdefault("OSWORLD_RECORDING_UPDATE", "off")

    import lib_run_single

    from .provider import install
    from .rl_pools import install as install_rl_pools

    install()
    # Registering the CUA-Gym / HybridCUA metric costs nothing on OSWorld's own tasks, which never
    # name it, and it has to happen before the runner forks one process per env.
    install_rl_pools()
    pin_thinking()
    replay_reasoning_separately()
    record_usage(lib_run_single)
    allow_agentenv_choice()
    sys.argv = [str(runner), *sys.argv[1:]]
    runpy.run_path(str(runner), run_name="__main__")


if __name__ == "__main__":
    main()
