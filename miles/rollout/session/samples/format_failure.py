"""Mark the turn whose output broke the tool-call format, for WildAWM's failing-turn loss.

WildAWM (arXiv 2610.26828, §3.3 and App. A.5) counts a reply as a format failure when a tool call cannot be
parsed or names an unknown tool, the reply is empty, or it is cut at the per-turn token cap; a reply cut because
the context ran out is not one. Only the session server can see the first two: SGLang's tool-call parser drops
such a call, so the agent receives plain text. The marks are read by ``miles.rollout.feedback_sampling``.
"""

import json
import re
from typing import Any

from sglang.srt.function_call.qwen25_detector import Qwen25Detector

from miles.rollout.feedback_sampling.group_outcome import FORMAT_FAILURE_KEY, FORMAT_FAILURE_SPAN_KEY
from miles.rollout.session.types import SessionRecord
from miles.utils.types import Sample

# The SGLang tool-call parsers whose call wrapper this module re-reads, mirroring the parser's own split.
SUPPORTED_TOOL_CALL_PARSERS = ("qwen25",)
_QWEN25 = Qwen25Detector()
_QWEN25_CALL = re.compile(rf"{re.escape(_QWEN25.bot_token)}(.*?){re.escape(_QWEN25.eot_token)}", re.DOTALL)
# an opener the parser could not read: one that starts a call body but sits outside every block
_QWEN25_STRAY_CALL = re.compile(rf"{re.escape(_QWEN25.bot_token.strip())}\s*[{{\[]")


def is_format_failure(record: SessionRecord, *, tokenizer) -> bool:
    choice = record.response["choices"][0]
    message = choice.get("message") or {}
    output_ids = [item[1] for item in choice["meta_info"]["output_token_logprobs"]]
    if choice.get("finish_reason") == "length":
        return _hit_turn_cap(record.request, len(output_ids))
    if not (message.get("tool_calls") or (message.get("content") or "").strip() or message.get("reasoning_content")):
        return True
    declared = {tool["function"]["name"] for tool in record.request.get("tools") or [] if "function" in tool}
    return bool(declared) and _has_malformed_call(tokenizer.decode(output_ids), declared)


def mark_first_format_failure(merged: Sample, turns: list[Sample], records: list[SessionRecord], *, tokenizer) -> None:
    """Flag ``merged`` at its first failing turn, with that turn's span in response tokens.

    ``turns[i]`` is the per-turn sample built from ``records[i]``; turns past the merged prefix are not trained,
    so a failure there leaves the sample unmarked.
    """
    response_start = len(merged.tokens) - merged.response_length
    for turn, record in zip(turns, records, strict=False):
        if len(turn.tokens) > len(merged.tokens):
            return
        if is_format_failure(record, tokenizer=tokenizer):
            end = len(turn.tokens) - response_start
            merged.metadata = {
                **(merged.metadata or {}),
                FORMAT_FAILURE_KEY: True,
                FORMAT_FAILURE_SPAN_KEY: [end - turn.response_length, end],
            }
            return


def _has_malformed_call(text: str, declared: set[str]) -> bool:
    """A Qwen call block SGLang would drop, or a call body opened outside every block it reads."""
    if _QWEN25_STRAY_CALL.search(_QWEN25_CALL.sub("", text)):
        return True
    for block in _QWEN25_CALL.findall(text):
        try:
            parsed = json.loads(block.strip())
        except json.JSONDecodeError:
            return True
        entries = parsed if isinstance(parsed, list) else [parsed]
        if not entries or not all(_well_formed_call(entry, declared) for entry in entries):
            return True
    return False


def _well_formed_call(entry: Any, declared: set[str]) -> bool:
    if not isinstance(entry, dict) or not isinstance(entry.get("name"), str) or entry["name"] not in declared:
        return False
    # read as SGLang's BaseFormatDetector.parse_base_json reads them
    return isinstance(entry.get("parameters") or entry.get("arguments", {}), dict)


def _hit_turn_cap(request: dict[str, Any], num_output_tokens: int) -> bool:
    cap = request.get("max_completion_tokens") or request.get("max_tokens")
    return cap is not None and num_output_tokens >= cap
