"""Run upstream OSWorld's Qwen runner (``scripts/python/run_multienv_qwen.py``) with three runtime additions.

1. ``--provider_name agentenv`` (``provider.py``); every other provider is upstream's.
2. Thinking reaches SGLang: upstream ``QwenAgent`` sends ``enable_thinking`` only to DashScope URLs, and SGLang reads
   it from ``chat_template_kwargs`` (Qwen3.8's template defaults to thinking on), so the agent's
   ``enable_thinking`` (the runner's ``--enable_thinking``, off by default) is sent there.
3. Token usage: every completion's ``usage`` is appended to ``usage.jsonl`` in its task's result directory, which
   upstream's client discards.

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

_current_result_dir: str | None = None


def _pin_thinking() -> None:
    from mm_agents.qwen import QwenAgent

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


def _allow_agentenv_choice() -> None:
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
    _pin_thinking()
    record_usage(lib_run_single)
    _allow_agentenv_choice()
    sys.argv = [str(runner), *sys.argv[1:]]
    runpy.run_path(str(runner), run_name="__main__")


if __name__ == "__main__":
    main()
