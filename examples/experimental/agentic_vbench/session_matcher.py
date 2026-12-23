"""The session history matcher for Claude Code rows: ``--session-message-matcher
session_matcher.claude_code_message_matches``.

Claude Code rewrites a tool call's input before replaying it (it drops a leading ``cd <cwd> && ``, for one), so a
replayed turn is the recorded one when its text and its call ids and names match. The session keeps the recorded
tokens, so samples hold what the model generated.
"""

from typing import Any

from miles.utils.chat_template_utils.message_matcher_hub import strict_message_matches


def _calls(message: dict[str, Any]) -> list[tuple[str, str]]:
    return [(call.get("id"), call["function"]["name"]) for call in message.get("tool_calls") or []]


def claude_code_message_matches(stored: dict[str, Any], replayed: dict[str, Any]) -> bool:
    if strict_message_matches(stored, replayed):
        return True
    # Ids are minted per generated call, so equal ids mean this turn, not another that only looks like it.
    if not _calls(stored) or _calls(stored) != _calls(replayed):
        return False
    return strict_message_matches({**stored, "tool_calls": None}, {**replayed, "tool_calls": None})
