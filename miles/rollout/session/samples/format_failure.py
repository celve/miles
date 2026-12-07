"""Mark the turn whose output broke the tool-call format, for WildAWM's failing-turn loss.

WildAWM (arXiv 2610.26828, §3.3 and App. A.5) counts a reply as a format failure when a tool call cannot be
parsed or names an unknown tool, the reply is empty, or it is cut at the per-turn token cap; a reply cut because
the context ran out is not one. Only the session server can see the first two: SGLang's tool-call parser drops
such a call, so the agent receives plain text. The marks are read by ``miles.rollout.feedback_sampling``.
"""

import json
from typing import Any

from sglang.srt.function_call.function_call_parser import FunctionCallParser

from miles.rollout.feedback_sampling.group_outcome import FORMAT_FAILURE_KEY, FORMAT_FAILURE_SPAN_KEY
from miles.rollout.session.types import SessionRecord
from miles.utils.types import Sample


def tool_call_opener(tool_call_parser: str) -> str:
    """The text that starts a tool call for SGLang's ``--tool-call-parser``, without the whitespace the parser
    insists on, so a call it skipped for a missing newline still counts; raises on an unknown parser."""
    detector_class = FunctionCallParser.ToolCallParserEnum.get(tool_call_parser)
    if detector_class is None:
        raise ValueError(f"unknown SGLang tool-call parser {tool_call_parser!r}")
    try:
        detector = detector_class()
    except TypeError:
        detector = None  # a detector that needs the tokenizer to build declares no fixed opener
    opener = getattr(  # config-access-exempt: not every SGLang detector declares a bot_token
        detector, "bot_token", ""
    ).strip()
    if not opener:
        raise ValueError(f"SGLang tool-call parser {tool_call_parser!r} has no fixed tool-call opener to count")
    return opener


def is_format_failure(record: SessionRecord, *, tokenizer, opener: str) -> bool:
    choice = record.response["choices"][0]
    message = choice.get("message") or {}
    tool_calls = message.get("tool_calls") or []
    output_ids = [item[1] for item in choice["meta_info"]["output_token_logprobs"]]
    if choice.get("finish_reason") == "length":
        return _hit_turn_cap(record.request, len(output_ids))
    if not tool_calls and not (message.get("content") or "").strip() and not message.get("reasoning_content"):
        return True
    # the parser drops a call it cannot parse, or one naming an undeclared tool, so fewer calls than openers
    if tokenizer.decode(output_ids).count(opener) > len(tool_calls):
        return True
    declared = {tool["function"]["name"] for tool in record.request.get("tools") or [] if "function" in tool}
    return any(not _well_formed_call(call, declared) for call in tool_calls)


def mark_first_format_failure(
    merged: Sample, turns: list[Sample], records: list[SessionRecord], *, tokenizer, opener: str
) -> None:
    """Flag ``merged`` at its first failing turn, with that turn's span in response tokens.

    ``turns[i]`` is the per-turn sample built from ``records[i]``; turns past the merged prefix are not trained,
    so a failure there leaves the sample unmarked.
    """
    response_start = len(merged.tokens) - merged.response_length
    for turn, record in zip(turns, records, strict=False):
        if len(turn.tokens) > len(merged.tokens):
            return
        if is_format_failure(record, tokenizer=tokenizer, opener=opener):
            end = len(turn.tokens) - response_start
            merged.metadata = {
                **(merged.metadata or {}),
                FORMAT_FAILURE_KEY: True,
                FORMAT_FAILURE_SPAN_KEY: [end - turn.response_length, end],
            }
            return


def _hit_turn_cap(request: dict[str, Any], num_output_tokens: int) -> bool:
    cap = request.get("max_completion_tokens") or request.get("max_tokens")
    return cap is not None and num_output_tokens >= cap


def _well_formed_call(call: dict[str, Any], declared: set[str]) -> bool:
    function = call.get("function") or {}
    if declared and function.get("name") not in declared:
        return False
    try:
        arguments = json.loads(function.get("arguments") or "{}")
    except json.JSONDecodeError:
        return False
    return isinstance(arguments, dict)
