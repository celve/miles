"""Run OSWorld 2.1's Qwen runner (``scripts/python/run_multienv_qwen.py``) with four runtime additions.

1. ``--provider_name agentenv`` (``provider.py``); every other provider is upstream's.
2. Thinking reaches SGLang: upstream's agent sends ``enable_thinking`` as a top-level ``extra_body`` key, which
   this SGLang build ignores, so the agent's own flag is also sent as ``chat_template_kwargs.enable_thinking``,
   which it honours. Without this ``--no-enable_thinking`` is a silent no-op.
3. Token usage: every completion's ``usage`` is appended to ``usage.jsonl`` in its task's result directory, which
   upstream's client discards.
4. Context rescue's hard-truncation fallback keeps the task instruction instead of sending a request the chat
   template refuses; see ``_keep_instruction_on_truncation``.

Everything else, from arguments to result files, is upstream's. Example, from an OSWorld-V2 checkout at tag
``osworld-v2.1`` with it and the miles root on PYTHONPATH:

    OSWORLD_DIR=/path/to/OSWorld-V2 python -m examples.experimental.cua_eval.osworld_v2.run_qwen \\
        --provider_name agentenv --headless --eval_version v2 \\
        --test_all_meta_path evaluation_examples/test_v2_offline_no_internet.json \\
        --client_password osworld-public-evaluation --max_steps 200 --no-enable_proxy \\
        --model qwen3.8-27b --base_url http://127.0.0.1:25100/v1 --api_key EMPTY --result_dir results/arm-a
"""

import contextlib
import json
import logging
import multiprocessing
import os
import sys
import time
from pathlib import Path

_current_result_dir: str | None = None


def _pin_thinking() -> None:
    """Send the agent's own per-call thinking choice in the form this SGLang build honours.

    `QwenAgent._payload` sets `extra_body["enable_thinking"]`, which SGLang ignores: it reads
    `chat_template_kwargs.enable_thinking`. Upstream turns thinking off deliberately for context-rescue
    summaries and the terminal-status judge, so without this those calls silently run with it on.
    """
    from mm_agents.qwen import QwenAgent

    original = QwenAgent._payload

    def payload(self, *args, **kwargs):
        built = original(self, *args, **kwargs)
        extra_body = dict(built.get("extra_body") or {})
        extra_body["chat_template_kwargs"] = {
            **extra_body.get("chat_template_kwargs", {}),
            "enable_thinking": bool(extra_body.get("enable_thinking", True)),
        }
        built["extra_body"] = extra_body
        return built

    QwenAgent._payload = payload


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
        # A streamed completion reports no usage unless asked, and the agent streams every turn, so without this
        # the token accounting would cover only the summary and terminal-judge calls.
        if kwargs.get("stream"):
            kwargs.setdefault("stream_options", {"include_usage": True})
        try:
            response = original_create(self, *args, **kwargs)
        except Exception as exc:
            _dump_rejected(kwargs, exc)
            raise
        purpose = _purpose(kwargs.get("messages") or [])
        if kwargs.get("stream"):
            return _UsageStream(response, t0, _current_result_dir, purpose)
        usage = getattr(response, "usage", None)
        finish = response.choices[0].finish_reason if response.choices else None
        _write_usage(_current_result_dir, t0, getattr(response, "model", None), usage, finish, purpose)
        return response

    lib_run_single.run_single_example = run_single_example
    Completions.create = create


class _UsageStream:
    """Pass a streamed completion through unchanged, writing its usage when the final chunk carries it.

    A `Stream` has no `usage` attribute: with `include_usage` the counts arrive in a last chunk with no choices.
    A stream the agent closes early (its generation timeout) never reaches that chunk and writes a row with no counts.
    """

    def __init__(self, stream, t0: float, result_dir: str | None, purpose: str):
        self._stream, self._t0, self._dir, self._purpose = stream, t0, result_dir, purpose
        self._model = self._usage = self._finish = None
        self._written = False

    def __iter__(self):
        try:
            for chunk in self._stream:
                self._model = getattr(chunk, "model", None) or self._model
                if getattr(chunk, "usage", None) is not None:
                    self._usage = chunk.usage
                for choice in getattr(chunk, "choices", None) or []:
                    self._finish = getattr(choice, "finish_reason", None) or self._finish
                yield chunk
        finally:
            self._flush()

    def close(self):
        self._flush()
        close = getattr(self._stream, "close", None)
        if callable(close):
            close()

    def _flush(self):
        if not self._written:
            self._written = True
            _write_usage(self._dir, self._t0, self._model, self._usage, self._finish, self._purpose)

    def __getattr__(self, name):
        return getattr(self._stream, name)


def _purpose(messages: list) -> str:
    """Name the agent's call by its system prompt: a context-rescue summary, the terminal-status judge, or a turn."""
    from mm_agents.qwen import prompts

    first = messages[0] if messages else {}
    content = first.get("content")
    text = content[0].get("text") if isinstance(content, list) and content and isinstance(content[0], dict) else content
    if first.get("role") == "system" and text == prompts.SUMMARY_SYSTEM_PROMPT:
        return "summary"
    if first.get("role") == "system" and text == prompts.TERMINAL_JUDGE_SYSTEM_PROMPT:
        return "terminal_judge"
    return "turn"


def _write_usage(result_dir, t0, model, usage, finish, purpose: str) -> None:
    if not result_dir:
        return
    details = getattr(usage, "completion_tokens_details", None) if usage is not None else None
    row = {
        "t": round(t0, 3),
        "latency_s": round(time.time() - t0, 3),
        "model": model,
        "purpose": purpose,
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "reasoning_tokens": getattr(details, "reasoning_tokens", None) if details else None,
        "finish_reason": finish,
    }
    try:
        with open(os.path.join(result_dir, "usage.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")
    except OSError as e:  # raising would make the runner retry or fail a completion that succeeded
        logging.getLogger("desktopenv.agentenv.usage").warning("usage.jsonl write failed: %s", e)


def _dump_rejected(kwargs: dict, exc: Exception) -> None:
    """Record the shape of a request the server refused, so a 400 names its cause instead of ending an episode.

    Contents are not written, only roles and part types: enough to tell a malformed message list from a long one.
    """
    if _current_result_dir is None:
        return
    shape = [
        {
            "role": message.get("role"),
            "parts": [part.get("type") for part in message.get("content", [])]
            if isinstance(message.get("content"), list)
            else type(message.get("content")).__name__,
        }
        for message in kwargs.get("messages", [])
    ]
    row = {
        "t": round(time.time(), 3),
        "error": f"{type(exc).__name__}: {exc}"[:400],
        "n_messages": len(shape),
        "roles": [m["role"] for m in shape],
        "shape": shape[:4] + shape[-4:] if len(shape) > 8 else shape,
        "extra_body": kwargs.get("extra_body"),
    }
    try:
        with open(os.path.join(_current_result_dir, "rejected.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")
    except OSError:
        pass


def _keep_instruction_on_truncation() -> None:
    """Keep the task instruction when context rescue falls back to hard truncation.

    Upstream's `hard_truncate_messages` keeps the last `image_max` user turns, which drops the window's first user
    turn, the only one holding the instruction; every turn left is a `<tool_response>`, and the chat template refuses
    the request with 400 "No user query found in messages", ending the episode as an error. Both canaries died this
    way. This puts the instruction's text back as the first user turn. Each firing is logged to `truncation.jsonl`, so
    upstream's own score (each such episode an error at that step) stays computable from the same run.
    """
    from mm_agents.qwen import main as qwen_main

    original = qwen_main.hard_truncate_messages

    def hard_truncate_messages(messages, *args, **kwargs):
        result = original(messages, *args, **kwargs)
        first_user = next((m for m in messages if m.get("role") == "user"), None)
        dropped = first_user is not None and not any(m is first_user for m in result)
        if dropped:
            text = [p for p in first_user.get("content", []) if isinstance(p, dict) and p.get("type") == "text"]
            at = 2 if kwargs.get("summary") else 1
            result.insert(at, {"role": "user", "content": text})
        if _current_result_dir:
            row = {"t": round(time.time(), 3), "n_in": len(messages), "n_out": len(result), "instruction_restored": dropped}
            with contextlib.suppress(OSError), open(os.path.join(_current_result_dir, "truncation.jsonl"), "a") as f:
                f.write(json.dumps(row) + "\n")
        return result

    qwen_main.hard_truncate_messages = hard_truncate_messages


def _allow_agentenv_choice() -> None:
    import argparse

    original = argparse.ArgumentParser.add_argument

    def add_argument(self, *args, **kwargs):
        if "--provider_name" in args and "choices" in kwargs:
            kwargs["choices"] = [*kwargs["choices"], "agentenv"]
        return original(self, *args, **kwargs)

    argparse.ArgumentParser.add_argument = add_argument


def _assert_tree(osworld: Path) -> None:
    """Fail loudly if the harness came from anywhere but this arm's checkout.

    `pip install -e .` of one arm puts that arm on the path for both, and the two arms differ by two lines of
    `mm_agents/qwen/prompts.py` — a silent swap would void the comparison without failing anything.
    """
    import desktop_env
    import mm_agents.qwen.prompts as prompts

    for module in (desktop_env, prompts):
        path = Path(module.__file__).resolve()
        if osworld not in path.parents:
            raise RuntimeError(f"{module.__name__} loaded from {path}, not from {osworld}")
    logging.getLogger("desktopenv.agentenv").info("harness tree: %s", osworld)


def main() -> None:
    import runpy

    osworld = Path(os.environ.get("OSWORLD_DIR", os.getcwd())).resolve()
    runner = osworld / "scripts/python/run_multienv_qwen.py"
    os.chdir(osworld)
    sys.path.insert(0, str(osworld))
    # The runner forks one process per env; the patches below must be inherited, which spawn would not do.
    multiprocessing.set_start_method("fork", force=True)

    import lib_run_single

    from .provider import install

    _assert_tree(osworld)
    install()
    _pin_thinking()
    _keep_instruction_on_truncation()
    record_usage(lib_run_single)
    _allow_agentenv_choice()
    sys.argv = [str(runner), *sys.argv[1:]]
    runpy.run_path(str(runner), run_name="__main__")


if __name__ == "__main__":
    main()
