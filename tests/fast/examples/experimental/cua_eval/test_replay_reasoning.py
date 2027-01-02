"""Upstream QwenAgent's history, rendered by Qwen3.8's template, must be the tokens the model generated.

Runs where upstream OSWorld is importable: ``OSWORLD_DIR`` names the checkout (the pin is in the README).
"""

import argparse
import asyncio
import io
import json
import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
if os.environ.get("OSWORLD_DIR"):
    sys.path.insert(0, os.environ["OSWORLD_DIR"])

jinja2 = pytest.importorskip("jinja2")
PIL_Image = pytest.importorskip("PIL.Image")
qwen_client = pytest.importorskip("mm_agents.qwen.client")
qwen_main = pytest.importorskip("mm_agents.qwen.main")

from examples.experimental.cua_eval.osworld import run_qwen  # noqa: E402
from miles.utils.chat_template_utils.message_matcher_hub import strict_message_matches  # noqa: E402

_TEMPLATE = (
    Path(__file__).resolve().parents[5]
    / "miles/utils/chat_template_utils/templates/qwen3.8_small_and_flash_next_fixed.jinja"
)
# What the model writes after the generation prompt's ``<think>\n``.
_OUTPUTS = [
    'The OK button is at the bottom right.\n</think>\n\n<tool_call>\n{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [900, 950]}}\n</tool_call>',
    'Now type the name.\n</think>\n\n<tool_call>\n{"name": "computer_use", "arguments": {"action": "type", "text": "report"}}\n</tool_call>',
    'Done.\n</think>\n\n<tool_call>\n{"name": "computer_use", "arguments": {"action": "terminate", "status": "success"}}\n</tool_call>',
]
_NOTHINK_OUTPUTS = [
    '<tool_call>\n{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [900, 950]}}\n</tool_call>',
    '<tool_call>\n{"name": "computer_use", "arguments": {"action": "type", "text": "report"}}\n</tool_call>',
    '<tool_call>\n{"name": "computer_use", "arguments": {"action": "terminate", "status": "success"}}\n</tool_call>',
]


def _parsed(output: str) -> tuple[str, str]:
    """SGLang's reasoning parser: everything before ``</think>`` is reasoning, unstripped."""
    reasoning, content = output.split("</think>", 1)
    return reasoning, content


def _render(messages, *, add_generation_prompt, enable_thinking=True):
    def fail(message):
        raise ValueError(message)

    env = jinja2.Environment()
    env.globals["raise_exception"] = fail
    return env.from_string(_TEMPLATE.read_text()).render(
        messages=messages,
        add_generation_prompt=add_generation_prompt,
        preserve_thinking=True,
        enable_thinking=enable_thinking,
    )


def _screenshot() -> bytes:
    out = io.BytesIO()
    PIL_Image.new("RGB", (1920, 1080), "white").save(out, format="PNG")
    return out.getvalue()


class _FakeServer:
    """SGLang with a reasoning parser: the reasoning and the reply come back as separate fields."""

    def __init__(self):
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def __call__(self, **_):
        return self

    def _create(self, **kwargs):
        reasoning, content = _parsed(_OUTPUTS[len(self.requests)])
        self.requests.append(kwargs["messages"])
        message = SimpleNamespace(content=content, reasoning_content=reasoning)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])


def _run_episode(monkeypatch, tmp_path, *, patched: bool):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(qwen_main, "build_messages", qwen_main.build_messages)
    monkeypatch.setattr(qwen_client, "merge_reasoning_content", qwen_client.merge_reasoning_content)
    server = _FakeServer()
    monkeypatch.setattr(qwen_client.openai, "OpenAI", server)
    if patched:
        run_qwen.replay_reasoning_separately()
    agent = qwen_main.QwenAgent(model="qwen3.8-27b", base_url="http://fake/v1", api_key="EMPTY")
    agent.reset()
    for _ in _OUTPUTS:
        agent.predict("Save the file as report.", {"screenshot": _screenshot()})
    return server.requests


def _history_is_append_only(requests) -> bool:
    for turn, output in enumerate(_OUTPUTS[:-1]):
        generated = _render(requests[turn], add_generation_prompt=True) + output + "<|im_end|>\n"
        if not _render(requests[turn + 1], add_generation_prompt=True).startswith(generated):
            return False
    return True


def test_replayed_turns_render_as_the_tokens_the_model_generated(monkeypatch, tmp_path):
    assert _history_is_append_only(_run_episode(monkeypatch, tmp_path, patched=True))


def test_upstream_replay_double_wraps_the_reasoning(monkeypatch, tmp_path):
    """Why the patch exists: every turn re-renders the previous one, so each is its own training root."""
    requests = _run_episode(monkeypatch, tmp_path, patched=False)
    assert not _history_is_append_only(requests)
    assert "<think>\n\n</think>\n\n<think>\n" in _render(requests[1], add_generation_prompt=True)


def test_the_session_server_matches_the_replayed_turn_to_the_one_it_stored(monkeypatch, tmp_path):
    requests = _run_episode(monkeypatch, tmp_path, patched=True)
    replayed = [m for m in requests[-1] if m["role"] == "assistant"]
    stored = [{"role": "assistant", "content": c, "reasoning_content": r} for r, c in map(_parsed, _OUTPUTS[:-1])]
    assert len(replayed) == len(stored)
    assert all(strict_message_matches(s, r) for s, r in zip(stored, replayed, strict=True))


def test_installing_twice_wraps_once(monkeypatch, tmp_path):
    monkeypatch.setattr(qwen_main, "build_messages", qwen_main.build_messages)
    monkeypatch.setattr(qwen_client, "merge_reasoning_content", qwen_client.merge_reasoning_content)
    run_qwen.replay_reasoning_separately()
    first = qwen_main.build_messages
    run_qwen.replay_reasoning_separately()
    assert qwen_main.build_messages is first


def test_a_reply_keeps_upstreams_merged_text():
    """Upstream parses the action out of, and logs, the merged text: the patch must not change it."""
    reply = run_qwen._Reply("<think>\nR\n</think>\n\nC")
    assert reply == "<think>\nR\n</think>\n\nC"


class _FakeNoThinkServer:
    def __init__(self):
        self.requests = []
        self.extra_bodies = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def __call__(self, **_):
        return self

    def _create(self, **kwargs):
        content = _NOTHINK_OUTPUTS[len(self.requests)]
        self.requests.append(kwargs["messages"])
        self.extra_bodies.append(kwargs.get("extra_body"))
        message = SimpleNamespace(content=content, reasoning_content=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])


def _run_nothink_episode(monkeypatch, tmp_path, *, patched: bool):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(qwen_main, "build_messages", qwen_main.build_messages)
    monkeypatch.setattr(qwen_client, "merge_reasoning_content", qwen_client.merge_reasoning_content)
    monkeypatch.setattr(qwen_main.QwenAgent, "_build_payload", qwen_main.QwenAgent._build_payload)
    server = _FakeNoThinkServer()
    monkeypatch.setattr(qwen_client.openai, "OpenAI", server)
    run_qwen.pin_thinking()
    if patched:
        run_qwen.replay_reasoning_separately()
    agent = qwen_main.QwenAgent(model="qwen3.8-27b", base_url="http://fake/v1", api_key="EMPTY", enable_thinking=False)
    agent.reset()
    for _ in _NOTHINK_OUTPUTS:
        agent.predict("Save the file as report.", {"screenshot": _screenshot()})
    return server


def test_thinking_off_replayed_turns_stay_append_only_and_pin_flag(monkeypatch, tmp_path):
    server = _run_nothink_episode(monkeypatch, tmp_path, patched=True)
    assert all(body["chat_template_kwargs"]["enable_thinking"] is False for body in server.extra_bodies)
    first_prompt = _render(server.requests[0], add_generation_prompt=True, enable_thinking=False)
    assert "Reasoning effort is set to" not in first_prompt
    assert first_prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    for turn, output in enumerate(_NOTHINK_OUTPUTS[:-1]):
        generated = (
            _render(server.requests[turn], add_generation_prompt=True, enable_thinking=False) + output + "<|im_end|>\n"
        )
        assert _render(server.requests[turn + 1], add_generation_prompt=True, enable_thinking=False).startswith(
            generated
        )
    replayed = [m for m in server.requests[-1] if m["role"] == "assistant"]
    stored = [{"role": "assistant", "content": c, "reasoning_content": None} for c in _NOTHINK_OUTPUTS[:-1]]
    assert all("reasoning_content" not in m for m in replayed)
    assert all(strict_message_matches(s, r) for s, r in zip(stored, replayed, strict=True))


def test_thinking_off_upstream_without_patch_double_wraps_empty_think(monkeypatch, tmp_path):
    server = _run_nothink_episode(monkeypatch, tmp_path, patched=False)
    rendered = _render(server.requests[1], add_generation_prompt=True, enable_thinking=False)
    assert "<think>\n\n</think>\n\n<think>\n\n</think>\n\n" in rendered


def test_pin_thinking_installing_twice_wraps_once(monkeypatch):
    monkeypatch.setattr(qwen_main.QwenAgent, "_build_payload", qwen_main.QwenAgent._build_payload)
    run_qwen.pin_thinking()
    first = qwen_main.QwenAgent._build_payload
    run_qwen.pin_thinking()
    assert qwen_main.QwenAgent._build_payload is first


def _call(**arguments):
    return "<tool_call>" + json.dumps({"name": "computer_use", "arguments": arguments}) + "</tool_call>"


_SUCCESS = _call(action="terminate", status="success")
_FAILURE = "<tool_call><function=computer_use><parameter=action>terminate</parameter><parameter=status>failure</parameter></function></tool_call>"
_CREDENTIALS = _call(action="call_user", text="I need your Google account email and password")


@pytest.mark.parametrize(
    "flags, content, reasoning, expected",
    [
        ([], "Let me check.", "Is this infeasible?", "FAIL"),
        (["--visible-only-parser"], "Let me check.", "Is this infeasible?", "WAIT"),
        (["--visible-only-parser"], None, "Is this infeasible?", None),
        (["--visible-only-parser"], "[infeasible]", "Is this infeasible?", "FAIL"),
        (["--visible-only-parser"], _NOTHINK_OUTPUTS[-1], "Is this infeasible?", "DONE"),
        ([], "vim is no longer in the favorites list", "Done", "FAIL"),
        (["--tighten-terminal-parser"], "vim is no longer in the favorites list", "Done", "WAIT"),
        (["--visible-only-parser", "--tighten-terminal-parser"], "no longer in the list", "Impossible", "WAIT"),
        ([], _CREDENTIALS, "Checking", "DONE"),
        (["--tighten-terminal-parser"], _CREDENTIALS, "Checking", "FAIL"),
        ([], _call(action="call_user", text="What is the password?"), "Checking", "DONE"),
        (["--tighten-terminal-parser"], _call(action="call_user", text="What is the password?"), "Checking", "FAIL"),
    ],
)
def test_parser_diagnostics_preserve_reply_and_replay(monkeypatch, tmp_path, flags, content, reasoning, expected):
    import runpy

    from mm_agents.qwen import actions as qwen_actions

    from examples.experimental.cua_eval.osworld import provider, rl_pools

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OSWORLD_DIR", str(tmp_path))
    monkeypatch.setenv("OSWORLD_RECORDING_UPDATE", "off")
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", ["run_qwen", *flags, "--model", "qwen"])
    monkeypatch.setitem(sys.modules, "lib_run_single", SimpleNamespace(run_single_example=None))
    monkeypatch.setattr(run_qwen.multiprocessing, "set_start_method", lambda *a, **kw: None)
    for module in (provider, rl_pools):
        monkeypatch.setattr(module, "install", lambda: None)
    for name in ("record_usage", "pin_thinking", "allow_agentenv_choice"):
        monkeypatch.setattr(run_qwen, name, lambda *a: None)
    monkeypatch.setattr(runpy, "run_path", lambda *a, **kw: None)
    monkeypatch.setattr(qwen_main, "build_messages", qwen_main.build_messages)
    monkeypatch.setattr(qwen_main, "parse_internal_response", qwen_main.parse_internal_response)
    monkeypatch.setattr(qwen_client, "merge_reasoning_content", qwen_client.merge_reasoning_content)
    monkeypatch.setattr(qwen_actions, "looks_infeasible_response", qwen_actions.looks_infeasible_response)
    merged = qwen_client.merge_reasoning_content(content, reasoning)
    server = _FakeServer()

    def create(**kwargs):
        server.requests.append(kwargs["messages"])
        message = SimpleNamespace(content=content, reasoning_content=reasoning)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])

    server.chat.completions.create = create
    monkeypatch.setattr(qwen_client.openai, "OpenAI", server)
    run_qwen.main()
    agent = qwen_main.QwenAgent(model="qwen3.8-27b", base_url="http://fake/v1", api_key="EMPTY")
    agent.reset()
    obs = {"screenshot": _screenshot()}
    reply, actions = agent.predict("Save the file.", obs)
    assert reply == merged
    assert actions == ([] if expected is None else [expected])
    assert sys.argv[1:] == ["--model", "qwen"]
    agent.predict("Save the file.", obs)
    assert next(m for m in server.requests[1] if m["role"] == "assistant") == {
        "role": "assistant",
        "content": content,
        "reasoning_content": reasoning,
    }


@pytest.mark.parametrize(
    "reply, action, grade, reward",
    [
        ("vim is no longer in the favorites list", "WAIT", 1, 0),
        ("Ctrl + F is no longer showing in the list", "WAIT", 1, 0),
        ("No French in the languages list", "FAIL", 1, 0),
        ("It is no longer in the list, but the task is impossible", "FAIL", 1, 0),
        ("Still working", "WAIT", 1, 0),
        ("[infeasible]", "FAIL", 1, 0),
        (_CREDENTIALS, "FAIL", 1, 0),
        (_call(action="call_user", text="What is the password?"), "FAIL", 1, 0),
        (_call(action="call_user", text="What's the password for this account?"), "FAIL", 1, 0),
        (_call(action="call_user", text="What are your login credentials?"), "FAIL", 1, 0),
        (_call(action="call_user", text="Could you type your password?"), "FAIL", 1, 0),
        (_call(action="call_user", text="Can you input your password?"), "FAIL", 1, 0),
        (_call(action="call_user", text="Could you tell me your credentials?"), "FAIL", 1, 0),
        (_call(action="call_user", text="Could you enter your password?"), "FAIL", 1, 0),
        (_call(action="call_user", text="Please log in with your credentials."), "FAIL", 1, 0),
        (_call(action="call_user", text="I'll need you to enter your password."), "FAIL", 1, 0),
        (_call(action="call_user", text="You will need to enter your password to continue."), "FAIL", 1, 0),
        (_call(action="call_user", text="You'll need to enter your password."), "FAIL", 1, 0),
        (_call(action="call_user", text="I need you to type your password."), "FAIL", 1, 0),
        (_call(action="call_user", text="You have to enter your credentials to continue."), "FAIL", 1, 0),
        (_call(action="call_user", text="To proceed, please enter your password."), "FAIL", 1, 0),
        (_call(action="call_user", text="You need to enter your password to continue."), "FAIL", 1, 0),
        (_call(action="call_user", text="To continue you must provide your password."), "FAIL", 1, 0),
        (_call(action="call_user", text="We’ll need you to provide your login credentials."), "FAIL", 1, 0),
        (_call(action="call_user", text="You'll have to sign in with your password."), "FAIL", 1, 0),
        (_call(action="call_user", text="I will need your password."), "FAIL", 1, 0),
        (_call(action="call_user", text="Your password is required"), "FAIL", 1, 0),
        (_call(action="call_user", text="I don't have your password"), "FAIL", 1, 0),
        (_call(action="call_user", text="Please sign in with your password"), "FAIL", 1, 0),
        (_call(action="call_user", text="Provide your login credential"), "FAIL", 1, 0),
        (_call(action="call_user", text="Should I save the password?"), "DONE", 1, 0),
        (_call(action="call_user", text="Do you want me to save this password?"), "DONE", 0, 0),
        (_call(action="call_user", text="Should I update this password?"), "DONE", 0, 0),
        (_call(action="call_user", text="Should I remember this password?"), "DONE", 0, 0),
        (_call(action="call_user", text="Should I reset this password?"), "DONE", 0, 0),
        (_call(action="call_user", text="You need to reset your password."), "DONE", 0, 0),
        (_call(action="call_user", text="You must update your password."), "DONE", 0, 0),
        (_call(action="call_user", text="Should I change this password?"), "DONE", 0, 0),
        (_call(action="call_user", text="I'll need you to remember this password."), "DONE", 0, 0),
        (_call(action="call_user", text="You will need to save this password."), "DONE", 0, 0),
        (_call(action="call_user", text="You don't need to enter your password."), "DONE", 0, 0),
        (_call(action="call_user", text="You must not share your password."), "DONE", 0, 0),
        (_call(action="call_user", text="Do you need me to save this password?"), "DONE", 0, 0),
        (_call(action="call_user", text="I need to update this password."), "DONE", 0, 0),
        (_call(action="call_user", text="Could you tell me how to reset this password?"), "DONE", 0, 0),
        (_call(action="call_user", text="You can enter your password later."), "DONE", 0, 0),
        (_call(action="call_user", text="What is the password policy?"), "DONE", 0, 0),
        (_call(action="call_user", text="Which file?"), "DONE", 1, 0),
        ("Action: Finish\n" + _SUCCESS, "DONE", 1, 1),
        (_FAILURE, "FAIL", 1, 1),
        (_FAILURE, "FAIL", 0, 0),
        (_SUCCESS, "DONE", 0.75, 0.75),
        (_SUCCESS.removeprefix("<tool_call>"), "DONE", 1, 0),
        (_SUCCESS.removesuffix("</tool_call>"), "DONE", 1, 0),
        (_call(action="terminate"), "DONE", 1, 0),
        (_FAILURE.replace("</function>", ""), "FAIL", 1, 0),
        (_FAILURE.replace("</tool_call>", "<function=other></function></tool_call>"), "FAIL", 1, 0),
        ("<think>The task is impossible " + _FAILURE, "FAIL", 1, 0),
        ("<think>reasoning</think>" + _FAILURE, "FAIL", 1, 1),
        ("<tool_call>Example: " + _SUCCESS.split(">", 1)[1], "DONE", 1, 0),
        ("<think>" + _FAILURE + "</think>Impossible", "FAIL", 1, 0),
        (_call(action="call_user", text="Which file?") + _SUCCESS, "DONE", 1, 0),
    ],
)
def test_training_terminal_reward(monkeypatch, tmp_path, reply, action, grade, reward):
    _check_episode(monkeypatch, tmp_path, reply, action, grade, reward, structured=True)


def test_training_opt_out_keeps_original_prompt_parser_and_reward(monkeypatch, tmp_path):
    _check_episode(monkeypatch, tmp_path, _CREDENTIALS, "DONE", 1, 1, structured=False)


def _check_episode(monkeypatch, tmp_path, reply, action, grade, reward, *, structured):
    from mm_agents.qwen import actions

    from examples.experimental.cua_eval.osworld import cua_synth_pools, provider, rl_agent, rl_pools
    from examples.experimental.cua_eval.osworld import run_cua_rl_qwen3_8_27b as launcher

    seen = []
    requests = []

    class Env:
        vm_ip = "guest"

        def __init__(self, **kwargs):
            pass

        def reset(self, task_config):
            return {"screenshot": _screenshot()}

        def step(self, action, pause):
            seen.append(action)
            return {"screenshot": _screenshot()}, 0, action in ("DONE", "FAIL"), {}

        def evaluate(self):
            return grade

        def close(self):
            pass

    monkeypatch.chdir(tmp_path)
    (tmp_path / "scripts").symlink_to(
        Path(qwen_main.__file__).resolve().parents[2] / "scripts", target_is_directory=True
    )
    config = launcher.ScriptArgs(
        osworld_dir=str(tmp_path),
        max_steps=2,
        enable_thinking=False,
        structured_termination=structured,
        eval_settle_seconds=0,
    )
    for key, value in launcher._extra_env_vars(config).items():
        if key in rl_agent.WORKER_ENV:
            monkeypatch.setenv(key, value)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(logging.root, "handlers", [])
    monkeypatch.setattr(logging.root, "level", logging.root.level)
    monkeypatch.setattr(argparse.ArgumentParser, "add_argument", argparse.ArgumentParser.add_argument)
    monkeypatch.setitem(sys.modules, "desktop_env.desktop_env", SimpleNamespace(DesktopEnv=Env))
    for module in (provider, rl_pools, cua_synth_pools):
        monkeypatch.setattr(module, "install", lambda: None)
    monkeypatch.setattr(actions, "looks_infeasible_response", actions.looks_infeasible_response)
    monkeypatch.setattr(qwen_main, "build_internal_system_prompt", qwen_main.build_internal_system_prompt)
    monkeypatch.setattr(qwen_main, "parse_internal_response", qwen_main.parse_internal_response)

    def call_llm(self, payload, model):
        requests.append(payload)
        return reply

    monkeypatch.setattr(qwen_main.QwenAgent, "call_llm", call_llm)
    for name in ("pin_thinking", "replay_reasoning_separately"):
        monkeypatch.setattr(run_qwen, name, lambda: None)
    result = asyncio.run(rl_agent.run("http://session", metadata={"example": {"id": "t", "instruction": "test"}}))
    assert seen == [action] * (2 if action == "WAIT" else 1)
    assert result[rl_agent.REWARD_KEY] == reward
    assert result["cua_raw_score"] == grade
    assert (requests[0]["max_tokens"], requests[0]["top_p"]) == (2048, 1.0)
    prompt = requests[0]["messages"][0]["content"][0]["text"]
    assert ("final natural-language response" not in prompt) == structured
    assert "terminate" in prompt


def test_training_harness_payload(monkeypatch):
    from examples.experimental.cua_eval.osworld import rl_agent
    from examples.experimental.cua_eval.osworld import run_cua_rl_qwen3_8_27b as launcher

    config = launcher.ScriptArgs(enable_thinking=False)
    env = launcher._extra_env_vars(config)
    for key, value in env.items():
        if key in rl_agent.WORKER_ENV:
            monkeypatch.setenv(key, value)
    argv = rl_agent._harness_argv()
    assert argv[argv.index("--max_steps") + 1] == "100"
    assert argv[argv.index("--max_tokens") + 1] == "2048"
    assert argv[argv.index("--top_p") + 1] == "1.0"


def test_eval_structured_termination_prompt_opt_in_matches_training(monkeypatch, tmp_path):
    import runpy

    from mm_agents.qwen import actions as qwen_actions
    from mm_agents.qwen.prompts import build_internal_system_prompt as upstream_prompt

    from examples.experimental.cua_eval.osworld import cua_synth_pools, provider, rl_agent, rl_pools

    tools_def = {"type": "function", "function": {"name": "computer_use"}}

    def run_eval_with_flags(flags):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("OSWORLD_DIR", str(tmp_path))
        monkeypatch.setenv("OSWORLD_RECORDING_UPDATE", "off")
        monkeypatch.setattr(sys, "path", sys.path.copy())
        monkeypatch.setattr(sys, "argv", ["run_qwen", *flags, "--model", "qwen"])
        monkeypatch.setitem(sys.modules, "lib_run_single", SimpleNamespace(run_single_example=None))
        monkeypatch.setattr(run_qwen.multiprocessing, "set_start_method", lambda *a, **kw: None)
        for module in (provider, rl_pools):
            monkeypatch.setattr(module, "install", lambda: None)
        for name in ("record_usage", "pin_thinking", "allow_agentenv_choice"):
            monkeypatch.setattr(run_qwen, name, lambda *a: None)
        monkeypatch.setattr(runpy, "run_path", lambda *a, **kw: None)
        monkeypatch.setattr(qwen_main, "build_internal_system_prompt", upstream_prompt)
        monkeypatch.setattr(qwen_main, "parse_internal_response", qwen_main.parse_internal_response)
        monkeypatch.setattr(qwen_actions, "looks_infeasible_response", qwen_actions.looks_infeasible_response)
        run_qwen.main()
        agent = qwen_main.QwenAgent(model="qwen3.8-27b", base_url="http://fake/v1", api_key="EMPTY")
        return agent._build_system_prompt(tools_def), list(sys.argv[1:])

    default_prompt, default_argv = run_eval_with_flags([])
    assert default_prompt == upstream_prompt(tools_def, qwen_main.QwenAgent.COLLAPSED_SCREENSHOT_TEXT)
    assert default_argv == ["--model", "qwen"]

    aligned_prompt, aligned_argv = run_eval_with_flags(["--structured-termination-prompt", "--tighten-terminal-parser"])
    assert aligned_argv == ["--model", "qwen"]
    assert "final natural-language response" not in aligned_prompt
    assert "terminate with failure instead of using call_user" in aligned_prompt

    # Calling the shared installer twice must not double-wrap.
    wrapped = qwen_main.build_internal_system_prompt
    run_qwen.use_structured_termination_prompt()
    assert qwen_main.build_internal_system_prompt is wrapped

    # Verify byte-for-byte parity with training's _prepare_process prompt.
    (tmp_path / "scripts/python").mkdir(parents=True, exist_ok=True)
    (tmp_path / "scripts/python/run_multienv_qwen.py").touch()
    monkeypatch.setenv("OSWORLD_DIR", str(tmp_path))
    monkeypatch.setenv("CUA_RL_STRUCTURED_TERMINATION", "1")
    monkeypatch.setattr(qwen_main, "build_internal_system_prompt", upstream_prompt)
    for module in (provider, rl_pools, cua_synth_pools):
        monkeypatch.setattr(module, "install", lambda: None)
    rl_agent._prepare_process()
    train_prompt = qwen_main.QwenAgent(model="qwen3.8-27b", base_url="http://fake/v1", api_key="EMPTY")._build_system_prompt(
        tools_def
    )
    assert aligned_prompt == train_prompt


def test_non_ascii_typewrite_uses_clipboard_paste_and_keeps_ascii_unchanged(monkeypatch, tmp_path):
    import ast
    import runpy

    from desktop_env.controllers.python import PYAUTOGUI_PKGS_PREFIX

    from examples.experimental.cua_eval.osworld import provider, rl_pools

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OSWORLD_DIR", str(tmp_path))
    monkeypatch.setenv("OSWORLD_RECORDING_UPDATE", "off")
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", ["run_qwen", "--model", "qwen"])
    monkeypatch.setitem(sys.modules, "lib_run_single", SimpleNamespace(run_single_example=None))
    monkeypatch.setattr(run_qwen.multiprocessing, "set_start_method", lambda *a, **kw: None)
    for module in (provider, rl_pools):
        monkeypatch.setattr(module, "install", lambda: None)
    for name in ("record_usage", "pin_thinking", "allow_agentenv_choice"):
        monkeypatch.setattr(run_qwen, name, lambda *a: None)
    monkeypatch.setattr(runpy, "run_path", lambda *a, **kw: None)
    monkeypatch.setattr(qwen_main, "parse_internal_response", qwen_main.parse_internal_response)
    run_qwen.main()

    wrapped = qwen_main.parse_internal_response
    run_qwen.support_non_ascii_typing()
    assert qwen_main.parse_internal_response is wrapped

    agent = qwen_main.QwenAgent(model="qwen3.8-27b", base_url="http://fake/v1", api_key="EMPTY")

    _, ascii_actions = agent.parse_response(_call(action="type", text="Let's start"))
    assert ascii_actions == ['pyautogui.typewrite("Let\'s start")']

    instruction, curly_actions = agent.parse_response(_call(action="type", text="Let\u2019s start"))
    assert instruction == "Performing typewrite action"
    assert len(curly_actions) == 1
    paste_cmd = curly_actions[0]
    assert not paste_cmd.startswith("pyautogui.typewrite(")
    ast.parse(PYAUTOGUI_PKGS_PREFIX.format(command=paste_cmd))

    _, multiline_actions = agent.parse_response(_call(action="type", text="Title\nLet\u2019s start\nEnd"))
    assert multiline_actions[0] == 'pyautogui.typewrite("Title")'
    assert multiline_actions[1] == 'pyautogui.press("enter")'
    assert multiline_actions[2] == paste_cmd
    assert multiline_actions[3] == 'pyautogui.press("enter")'
    assert multiline_actions[4] == 'pyautogui.typewrite("End")'
    batched = list(run_qwen._batch_typing(multiline_actions, 0.25))
    assert len(batched) == 3 and batched[1] == paste_cmd

    # Execute generated snippet against fake GTK 3.0 to verify clipboard set/store/paste/pump.
    events = []
    clock = iter([0.0, 0.1, 0.5])

    class FakeClipboard:
        def set_text(self, text, length):
            events.append(("set_text", text, length))

        def store(self):
            events.append(("store",))

    pending = iter([True, False, True, False])

    class FakeGtk:
        @staticmethod
        def Clipboard_get(selection):
            events.append(("get", selection))
            return FakeClipboard()

        Clipboard = SimpleNamespace(get=Clipboard_get)

        @staticmethod
        def events_pending():
            return next(pending, False)

        @staticmethod
        def main_iteration_do(blocking):
            events.append(("iter", blocking))

    fake_gi = SimpleNamespace(
        require_version=lambda ns, ver: events.append(("require", ns, ver)),
    )
    fake_repo = SimpleNamespace(Gdk=SimpleNamespace(SELECTION_CLIPBOARD="CLIP"), Gtk=FakeGtk)
    monkeypatch.setitem(sys.modules, "gi", fake_gi)
    monkeypatch.setitem(sys.modules, "gi.repository", fake_repo)
    fake_pyautogui = SimpleNamespace(hotkey=lambda *keys: events.append(("hotkey", keys)))
    fake_time = SimpleNamespace(monotonic=lambda: next(clock, 1.0), sleep=lambda s: events.append(("sleep", s)))
    exec(paste_cmd, {"pyautogui": fake_pyautogui, "time": fake_time})
    assert ("require", "Gdk", "3.0") in events
    assert ("require", "Gtk", "3.0") in events
    assert ("set_text", "Let\u2019s start", -1) in events
    assert ("store",) in events
    assert ("hotkey", ("ctrl", "v")) in events
    assert ("iter", False) in events

    for tool, expected_cmd in (
        ("xclip", ["xclip", "-selection", "clipboard"]),
        ("xsel", ["xsel", "--clipboard", "--input"]),
    ):
        fallback_events = []
        import shutil
        import subprocess

        monkeypatch.setitem(sys.modules, "gi", None)
        monkeypatch.setattr(shutil, "which", lambda name, t=tool: f"/usr/bin/{name}" if name == t else None)
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda cmd, ev=fallback_events, **kw: ev.append(
                ("run", cmd, kw["input"], kw["stdout"], kw["stderr"], kw["check"])
            ),
        )
        fake_pg = SimpleNamespace(hotkey=lambda *keys, ev=fallback_events: ev.append(("hotkey", keys)))
        exec(paste_cmd, {"pyautogui": fake_pg, "time": fake_time})
        assert fallback_events == [
            ("run", expected_cmd, "Let\u2019s start".encode("utf-8"), subprocess.DEVNULL, subprocess.DEVNULL, True),
            ("hotkey", ("ctrl", "v")),
        ]

    from mm_agents.qwen.actions import parse_internal_response as upstream_parse

    from examples.experimental.cua_eval.osworld import cua_synth_pools, rl_agent

    (tmp_path / "scripts/python").mkdir(parents=True, exist_ok=True)
    (tmp_path / "scripts/python/run_multienv_qwen.py").touch()
    monkeypatch.setenv("OSWORLD_DIR", str(tmp_path))
    monkeypatch.setenv("CUA_RL_STRUCTURED_TERMINATION", "0")
    monkeypatch.setattr(qwen_main, "parse_internal_response", upstream_parse)
    monkeypatch.setattr(cua_synth_pools, "install", lambda: None)
    rl_agent._prepare_process()
    _, train_actions = agent.parse_response(_call(action="type", text="Let\u2019s start"))
    assert train_actions == [paste_cmd]
