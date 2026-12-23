"""Claude Code's rewritten tool input must continue its own branch on the Messages route."""

from __future__ import annotations

import pytest
import requests
from tests.fast.router.test_session_anthropic import (
    _TOOLS,
    _V2_ARGS,
    _anthropic_env,
    _create_session,
    _payload,
    _post_messages,
)

from miles.rollout.session.samples.codec import COMPUTED_FIELDS_V2, decode_samples_and_merge_input_sample
from miles.utils.types import Sample


@pytest.mark.parametrize("matcher,samples", [("strict", 2), ("session_matcher.claude_code_message_matches", 1)])
def test_a_rewritten_tool_input_continues_its_own_branch(matcher: str, samples: int):
    with _anthropic_env(_V2_ARGS | {"session_message_matcher": matcher}) as env:
        session_id = _create_session(env.url)
        messages = [{"role": "user", "content": "use the weather tool"}]
        first = _post_messages(env.url, session_id, _payload(messages, tools=_TOOLS)).json()
        (call,) = [block for block in first["content"] if block["type"] == "tool_use"]
        rewritten = {**call, "input": {"city": call["input"]["city"]}}
        result = {"type": "tool_result", "tool_use_id": call["id"], "content": "sunny"}
        messages += [{"role": "assistant", "content": [rewritten]}, {"role": "user", "content": [result]}]
        assert _post_messages(env.url, session_id, _payload(messages, tools=_TOOLS)).status_code == 200

        collected = requests.post(f"{env.url}/sessions/{session_id}/samples", json={}, timeout=20.0)
        decoded = decode_samples_and_merge_input_sample(collected.content, Sample(), fields=COMPUTED_FIELDS_V2)
        assert len(decoded.samples) == samples


@pytest.mark.parametrize(
    "replayed,matches",
    [
        ({"content": "", "tool_calls": [("call_a", "Bash", "ls")]}, True),
        ({"content": "", "tool_calls": [("call_b", "Bash", "cd /workspace && ls")]}, False),
        ({"content": "", "tool_calls": [("call_a", "Read", "cd /workspace && ls")]}, False),
        ({"content": "other", "tool_calls": [("call_a", "Bash", "ls")]}, False),
        ({"content": "", "tool_calls": []}, False),
    ],
)
def test_only_the_same_calls_with_the_same_text_match(replayed: dict, matches: bool):
    from session_matcher import claude_code_message_matches

    def assistant(content: str, calls: list) -> dict:
        tool_calls = [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": f'{{"command": "{command}"}}'}}
            for call_id, name, command in calls
        ]
        return {"role": "assistant", "content": content, "tool_calls": tool_calls}

    stored = assistant("", [("call_a", "Bash", "cd /workspace && ls")])
    assert claude_code_message_matches(stored, assistant(replayed["content"], replayed["tool_calls"])) is matches
