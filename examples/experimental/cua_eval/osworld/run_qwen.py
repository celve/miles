"""Run upstream OSWorld's Qwen runner (``scripts/python/run_multienv_qwen.py``) with five runtime additions.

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
5. Each turn executes the agent's commands in order, batching typed lines and recording only the final observation.
6. Non-ASCII ``type`` actions paste via the guest clipboard instead of being silently dropped by ``pyautogui.typewrite``.

For diagnostics only, pass ``--visible-only-parser`` to parse actions from visible content while preserving
logged responses and replay history. Independently, ``--structured-termination-prompt`` aligns the system
prompt with ``rl_agent``'s structured-termination training contract, and ``--tighten-terminal-parser`` avoids
false FAILs from "no longer" summaries and treats credential requests via call_user as FAIL. By default
upstream uses its original prompt and parses the full merged reply with its original heuristics.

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
import re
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


def _batch_typing(actions: list[str], pause: float):
    """Keep Qwen's escaped Python literals, Enter presses and PyAutoGUI pauses intact."""
    separator = f"\ntime.sleep({pause!r})\n" if pause else "\n"
    pending = []
    size = 0
    # Reserve headroom under /execute's 120 s deadline (PyAutoGUI pauses 0.1 s per call) and Linux's 128 KiB argv limit.
    for action in actions:
        typing = action.startswith("pyautogui.typewrite(") or action == 'pyautogui.press("enter")'
        length = len(action.encode()) + len(separator)
        if pending and (not typing or size + length > 65536 or (len(pending) + 1) * (0.1 + pause) > 60):
            yield separator.join(pending)
            pending = []
            size = 0
        if typing:
            pending.append(action)
            size += length
        else:
            yield action
            if action in ("DONE", "FAIL"):
                return
    if pending:
        yield separator.join(pending)


def _finish_turn(env, actions: list[str], pause: float) -> list[str]:
    """Only the last action needs DesktopEnv.step's observation and trajectory entry."""
    commands = list(_batch_typing(actions, pause))
    for command in commands[:-1]:
        if command == "WAIT":
            time.sleep(pause)  # DesktopEnv waits twice for WAIT.
        else:
            env.controller.execute_python_command(command)
        time.sleep(pause)
    return commands[-1:]


def batch_turns(run_single_example):
    """Adapt just this episode, since an evaluation worker reuses its Qwen agent across tasks."""

    def run(agent, env, example, max_steps, instruction, args, example_result_dir, scores):
        class TurnAgent:
            def reset(self, *args, **kwargs):
                return agent.reset(*args, **kwargs)

            def predict(self, instruction, obs):
                response, actions = agent.predict(instruction, obs)
                return response, _finish_turn(env, actions, args.sleep_after_execution)

        return run_single_example(TurnAgent(), env, example, max_steps, instruction, args, example_result_dir, scores)

    return run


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


def _install_visible_only_parser() -> None:
    from mm_agents.qwen import client
    from mm_agents.qwen import main as qwen_main

    original = qwen_main.parse_internal_response

    def parse_internal_response(response, **kwargs):
        if isinstance(response, _Reply):
            response = client.extract_content_text(response.content)
        return original(response, **kwargs)

    qwen_main.parse_internal_response = parse_internal_response


def _non_ascii_typewrite_text(action: str) -> str | None:
    if not (action.startswith("pyautogui.typewrite(") and action.endswith(")")):
        return None
    try:
        value = json.loads(action[len("pyautogui.typewrite(") : -1])
    except json.JSONDecodeError:
        return None
    if not isinstance(value, str) or value.isascii():
        return None
    return value


def _clipboard_paste_command(text: str) -> str:
    literal = json.dumps(text, ensure_ascii=False)
    # The OSWorld guest ships PyGObject GTK 3.0 without xclip/xsel; draining GTK events serves X11 SelectionRequest.
    return (
        f"_text = {literal}\n"
        "try:\n"
        "    import gi\n"
        '    gi.require_version("Gdk", "3.0")\n'
        '    gi.require_version("Gtk", "3.0")\n'
        "    from gi.repository import Gdk, Gtk\n"
        "except (ImportError, ValueError):\n"
        "    import shutil, subprocess\n"
        '    _cmd = ["xclip", "-selection", "clipboard"] if shutil.which("xclip") else ["xsel", "--clipboard", "--input"]\n'
        '    subprocess.run(_cmd, input=_text.encode("utf-8"), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)\n'
        '    pyautogui.hotkey("ctrl", "v")\n'
        "else:\n"
        "    _cb = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)\n"
        "    _cb.set_text(_text, -1)\n"
        "    _cb.store()\n"
        "    while Gtk.events_pending():\n"
        "        Gtk.main_iteration_do(False)\n"
        '    pyautogui.hotkey("ctrl", "v")\n'
        "    _end = time.monotonic() + 0.3\n"
        "    while time.monotonic() < _end:\n"
        "        while Gtk.events_pending():\n"
        "            Gtk.main_iteration_do(False)\n"
        "        time.sleep(0.01)"
    )


def support_non_ascii_typing() -> None:
    from mm_agents.qwen import main as qwen_main

    if getattr(qwen_main.parse_internal_response, "_handles_non_ascii", False):
        return
    original = qwen_main.parse_internal_response

    def parse_internal_response(response, **kwargs):
        instruction, actions = original(response, **kwargs)
        rewritten = [
            _clipboard_paste_command(text) if (text := _non_ascii_typewrite_text(action)) is not None else action
            for action in actions
        ]
        return instruction, rewritten

    parse_internal_response._handles_non_ascii = True
    qwen_main.parse_internal_response = parse_internal_response


def use_structured_termination_prompt() -> None:
    from mm_agents.qwen import main as qwen_main

    if getattr(qwen_main.build_internal_system_prompt, "_structured_termination", False):
        return
    original = qwen_main.build_internal_system_prompt

    def build_internal_system_prompt(tools_def, collapse_text):
        prompt = original(tools_def, collapse_text)
        prompt = re.sub(
            r"For terminal steps,.*?(?=Rules:)",
            "For terminal steps, use a single <tool_call> with computer_use action terminate. "
            "Set status to success when complete or failure when infeasible.\n\n",
            prompt,
            flags=re.DOTALL,
        )
        return prompt.replace(
            "Use call_user when you need user information or confirmation.",
            "If missing credentials prevent completion, terminate with failure instead of using call_user.",
        )

    build_internal_system_prompt._structured_termination = True
    qwen_main.build_internal_system_prompt = build_internal_system_prompt


def tighten_terminal_parser() -> None:
    from mm_agents.qwen import actions, parser

    credential = r"\b(?:password|credentials?)\b"
    future = r"(?:\s+will|['’]ll)?"
    requirement = rf"you{future}\s+(?:must|(?:need|have)\s+to)"
    # Match requests addressed to the user separately from offers to manage a saved password.
    target = r"(?:(?!\b(?:save|remember|reset|update|change)\b)[^.?!]){0,100}?" + credential
    credential_request = re.compile(
        rf"\bwhat(?: is| are|['’]s)\s+{target}(?=\s*(?:[?!.]|$|for\b|to\b))"
        rf"|(?:^|[.,?!:;]|\b(?:please|(?:can|could|would|will) you|{requirement})\b)\s*"
        r"(?:provide|type|enter|input|share|send|give|tell me|sign in|log in|need|require)\b"
        rf"{target}"
        rf"|\b(?:(?:I|we){future}\s+need|needs|requires|don't have|do not have)\b{target}"
        rf"|{credential}\s+(?:is|are)\s+(?:required|needed|missing)\b",
        re.IGNORECASE,
    )

    def looks_infeasible_response(response):
        # Only edit the text inspected by the heuristic, never the actions, logs or replay.
        summary = re.sub(r"\bno longer\b", "", response, flags=re.IGNORECASE)
        if parser.looks_infeasible_response(summary):
            return True
        return any(
            params.get("action") == "call_user" and credential_request.search(str(params.get("text", "")))
            for params in parser.iter_tool_call_params(response)
        )

    actions.looks_infeasible_response = looks_infeasible_response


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
    support_non_ascii_typing()
    lib_run_single.run_single_example = batch_turns(lib_run_single.run_single_example)
    record_usage(lib_run_single)
    allow_agentenv_choice()
    sys.argv = [str(runner), *sys.argv[1:]]
    if "--visible-only-parser" in sys.argv:
        sys.argv.remove("--visible-only-parser")
        _install_visible_only_parser()
    if "--structured-termination-prompt" in sys.argv:
        sys.argv.remove("--structured-termination-prompt")
        use_structured_termination_prompt()
    if "--tighten-terminal-parser" in sys.argv:
        sys.argv.remove("--tighten-terminal-parser")
        tighten_terminal_parser()
    runpy.run_path(str(runner), run_name="__main__")


if __name__ == "__main__":
    main()
