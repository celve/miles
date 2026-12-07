import pytest
from tests.fast.rollout.session.test_samples import _make_record

from miles.rollout.session.samples.format_failure import is_format_failure, tool_call_opener
from miles.utils.processing_utils import load_tokenizer
from miles.utils.test_utils.mock_tools import SAMPLE_TOOLS

OPENER = tool_call_opener("qwen25")


@pytest.fixture(scope="module")
def tokenizer():
    return load_tokenizer("Qwen/Qwen3-0.6B", trust_remote_code=True)


def _record(tokenizer, text, *, content=None, tool_calls=None, finish_reason="stop", max_tokens=None):
    record = _make_record(prompt_token_ids=[1, 2], output_token_ids=tokenizer.encode(text, add_special_tokens=False))
    record.request["tools"] = SAMPLE_TOOLS
    if max_tokens is not None:
        record.request["max_tokens"] = max_tokens
    choice = record.response["choices"][0]
    choice["finish_reason"] = finish_reason
    choice["message"] = {
        "role": "assistant",
        "content": text if content is None else content,
        "tool_calls": tool_calls,
    }
    return record


def _call(name="get_year", arguments="{}"):
    return {"id": "call0", "type": "function", "function": {"name": name, "arguments": arguments}}


_CALL_TEXT = '<tool_call>\n{"name": "get_year", "arguments": {}}\n</tool_call>'


@pytest.mark.parametrize(
    "text,content,tool_calls,expected",
    [
        pytest.param(_CALL_TEXT, "", [_call()], False, id="parsed-call"),
        pytest.param("The year is 2026.", None, None, False, id="plain-answer"),
        pytest.param(_CALL_TEXT.replace("{}}", "{}"), "", None, True, id="call-the-parser-dropped"),
        pytest.param(
            _CALL_TEXT.replace("<tool_call>\n", "<tool_call>"), None, None, True, id="opener-missing-newline"
        ),
        pytest.param(_CALL_TEXT * 2, "", [_call()], True, id="one-of-two-dropped"),
        pytest.param(_CALL_TEXT, "", [_call(name="get_weather")], True, id="undeclared-tool"),
        pytest.param(_CALL_TEXT, "", [_call(arguments="[]")], True, id="arguments-not-an-object"),
        pytest.param(_CALL_TEXT, "", [_call(arguments="{")], True, id="arguments-not-json"),
        pytest.param("<|im_end|>", "", None, True, id="empty-reply"),
    ],
)
def test_classification(tokenizer, text, content, tool_calls, expected):
    record = _record(tokenizer, text, content=content, tool_calls=tool_calls)
    assert is_format_failure(record, tokenizer=tokenizer, opener=OPENER) is expected


def test_a_reply_cut_at_the_turn_cap_fails_but_one_cut_by_the_context_does_not(tokenizer):
    text = "Let me think about this for a while"
    num_tokens = len(tokenizer.encode(text, add_special_tokens=False))

    at_cap = _record(tokenizer, text, finish_reason="length", max_tokens=num_tokens)
    out_of_context = _record(tokenizer, text, finish_reason="length", max_tokens=num_tokens + 100)
    uncapped = _record(tokenizer, text, finish_reason="length")

    assert is_format_failure(at_cap, tokenizer=tokenizer, opener=OPENER)
    assert not is_format_failure(out_of_context, tokenizer=tokenizer, opener=OPENER)
    assert not is_format_failure(uncapped, tokenizer=tokenizer, opener=OPENER)


def test_a_parser_without_a_fixed_opener_is_refused():
    with pytest.raises(ValueError, match="no fixed tool-call opener"):
        tool_call_opener("pythonic")
    with pytest.raises(ValueError, match="unknown SGLang tool-call parser"):
        tool_call_opener("nope")
