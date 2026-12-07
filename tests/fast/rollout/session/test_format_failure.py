import json

import pytest
from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.parser.reasoning_parser import ReasoningParser
from tests.fast.rollout.session.test_samples import _make_record

from miles.rollout.session.samples.format_failure import is_format_failure
from miles.utils.processing_utils import load_tokenizer
from miles.utils.test_utils.mock_tools import SAMPLE_TOOLS


@pytest.fixture(scope="module")
def tokenizer():
    return load_tokenizer("Qwen/Qwen3-0.6B", trust_remote_code=True)


def _record(tokenizer, text, *, tools=SAMPLE_TOOLS, finish_reason="stop", max_tokens=None, thinking=False):
    """A turn as the session server records it, its message parsed by SGLang's own parsers (qwen3 reasoning, qwen25)."""
    output_ids = tokenizer.encode(text, add_special_tokens=False)
    record = _make_record(prompt_token_ids=[1, 2], output_token_ids=output_ids)
    # SGLang parses the detokenized text, special tokens skipped
    text = tokenizer.decode(output_ids, skip_special_tokens=True)
    reasoning = None
    if thinking:
        reasoning, text = ReasoningParser(model_type="qwen3", stream_reasoning=False).parse_non_stream(text)
    if tools:
        record.request["tools"] = tools
        parser = FunctionCallParser(tools=[Tool.model_validate(tool) for tool in tools], tool_call_parser="qwen25")
        try:
            content, calls = parser.parse_non_stream(text)
        except Exception:
            # SGLang's serving_chat answers a parser exception with the raw text and no calls
            content, calls = text, []
        tool_calls = [{"type": "function", "function": {"name": c.name, "arguments": c.parameters}} for c in calls]
    else:
        content, tool_calls = text, []
    if max_tokens is not None:
        record.request["max_tokens"] = max_tokens
    choice = record.response["choices"][0]
    choice["finish_reason"] = finish_reason
    choice["message"] = {"role": "assistant", "content": content, "tool_calls": tool_calls or None}
    if reasoning:
        choice["message"]["reasoning_content"] = reasoning
    return record


def _block(payload) -> str:
    return f"<tool_call>\n{payload if isinstance(payload, str) else json.dumps(payload)}\n</tool_call>"


_YEAR = {"name": "get_year", "arguments": {}}
_MARS = {"name": "get_temperature", "arguments": {"location": "Mars"}}


@pytest.mark.parametrize(
    "text,expected",
    [
        pytest.param(_block(_YEAR), False, id="call"),
        pytest.param(_block(_YEAR) + "\n" + _block(_MARS), False, id="two-calls"),
        pytest.param(_block([_YEAR, _MARS]), False, id="two-calls-in-one-block"),
        pytest.param(
            _block({"name": "get_temperature", "arguments": {"location": "<tool_call>"}}), False, id="opener-in-args"
        ),
        pytest.param("The year is 2026.", False, id="plain-answer"),
        pytest.param(_block('{"name": "get_year", "arguments": {}'), True, id="json-the-parser-dropped"),
        pytest.param("<tool_call>" + json.dumps(_YEAR) + "\n</tool_call>", True, id="opener-missing-newline"),
        pytest.param(_block(_YEAR) + "\n<tool_call>\n" + json.dumps(_MARS), True, id="unclosed-second-call"),
        pytest.param(_block({"name": ["get_year"], "arguments": {}}), True, id="name-not-a-string"),
        pytest.param("Let me look.\n<tool_call>\n<|im_end|>\n", True, id="opener-with-no-body"),
        pytest.param("Let me look.\n<tool_call>\nI will check the year.", True, id="opener-then-prose"),
        pytest.param("Use <tool_call>" + _block(_YEAR) + "[Done.]", False, id="tag-in-prose-against-a-call"),
        pytest.param(_block({"name": "get_weather", "arguments": {}}), True, id="undeclared-tool"),
        pytest.param(
            _block([_YEAR, _MARS]) + "\n" + _block({"name": "get_weather", "arguments": {}}),
            True,
            id="undeclared-after-an-array",
        ),
        pytest.param(_block({"name": "get_year", "arguments": []}), True, id="arguments-not-an-object"),
        pytest.param(_block([]), True, id="empty-block"),
        pytest.param("<|im_end|>", True, id="empty-reply"),
    ],
)
def test_classification(tokenizer, text, expected):
    assert is_format_failure(_record(tokenizer, text), tokenizer=tokenizer) is expected


@pytest.mark.parametrize("tools", [None, SAMPLE_TOOLS], ids=["no-tools", "tools"])
def test_a_literal_opener_in_prose_is_not_a_call(tokenizer, tools):
    record = _record(tokenizer, "Qwen wraps calls in <tool_call> tags.", tools=tools)
    assert not is_format_failure(record, tokenizer=tokenizer)


@pytest.mark.parametrize(
    "answer,expected",
    [(_block(_YEAR), False), (_block('{"name": "get_year"'), True)],
    ids=["valid-call", "dropped-call"],
)
def test_a_call_drafted_in_the_reasoning_is_not_read_as_one(tokenizer, answer, expected):
    record = _record(
        tokenizer, f"<think>\nMaybe <tool_call>\n{{ like this, unfinished.\n</think>\n\n{answer}", thinking=True
    )
    assert record.response["choices"][0]["message"]["reasoning_content"]
    assert is_format_failure(record, tokenizer=tokenizer) is expected


def test_a_reply_cut_at_the_turn_cap_fails_but_one_cut_by_the_context_does_not(tokenizer):
    text = "Let me think about this for a while"
    num_tokens = len(tokenizer.encode(text, add_special_tokens=False))

    at_cap = _record(tokenizer, text, finish_reason="length", max_tokens=num_tokens)
    out_of_context = _record(tokenizer, text, finish_reason="length", max_tokens=num_tokens + 100)
    uncapped = _record(tokenizer, text, finish_reason="length")

    assert is_format_failure(at_cap, tokenizer=tokenizer)
    assert not is_format_failure(out_of_context, tokenizer=tokenizer)
    assert not is_format_failure(uncapped, tokenizer=tokenizer)
