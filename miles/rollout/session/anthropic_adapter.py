"""Anthropic protocol helpers for the session HTTP adapter."""

import json

from pydantic import ValidationError
from starlette.responses import Response

try:
    from sglang.srt.entrypoints.anthropic import utils as anthropic_utils
    from sglang.srt.entrypoints.anthropic.protocol import AnthropicMessagesRequest, TextBlock, is_server_tool
except ImportError:
    anthropic_utils = None
    AnthropicMessagesRequest = None
    TextBlock = None
    is_server_tool = None

from miles.rollout.session.core import JSON_MEDIA_TYPE, _render_json
from miles.utils.http_utils import NO_RETRY_HEADER


def anthropic_adapter_available() -> bool:
    """Whether the optional SGLang Anthropic helpers this adapter needs exist."""
    return anthropic_utils is not None and AnthropicMessagesRequest is not None


# Preserve end-to-end error metadata; drop headers tied to the replaced body.
_ANTHROPIC_ERROR_HEADER_ALLOWLIST = ("www-authenticate", "retry-after", "x-request-id", NO_RETRY_HEADER)
_ANTHROPIC_ERROR_HEADER_PREFIXES = ("x-ratelimit-", "anthropic-ratelimit-")
# A request sending this as ``in-place`` keeps its later system messages where they are, for a template that would
# otherwise take them into the leading prompt. For harnesses that add such notes as the conversation goes.
LATE_SYSTEM_HEADER = "x-miles-late-system-messages"


def _anthropic_wire_json(model) -> bytes:
    return _render_json(model.model_dump(mode="json", exclude_none=True, by_alias=True))


def _anthropic_error_response(status_code: int, body: bytes, headers: dict | None = None) -> Response:
    envelope = anthropic_utils.to_anthropic_error(status_code, body)
    kept_headers = {
        k: v
        for k, v in (headers or {}).items()
        if k.lower() in _ANTHROPIC_ERROR_HEADER_ALLOWLIST or k.lower().startswith(_ANTHROPIC_ERROR_HEADER_PREFIXES)
    }
    return Response(
        content=_anthropic_wire_json(envelope),
        status_code=status_code,
        headers=kept_headers,
        media_type=JSON_MEDIA_TYPE,
    )


def _anthropic_sse_body(events) -> bytes:
    return b"".join(
        f"event: {event.type}\ndata: ".encode() + _anthropic_wire_json(event) + b"\n\n" for event in events
    )


def _parse_anthropic_request(body: bytes) -> AnthropicMessagesRequest:
    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"invalid JSON body: {exc}") from exc
    if isinstance(payload, dict):
        output_config = payload.get("output_config")
        if isinstance(output_config, dict) and output_config.get("format") is not None:
            raise ValueError("output_config.format is not enabled for this deployment")
        payload = {key: value for key, value in payload.items() if key not in ("thinking", "output_config")}
    try:
        return AnthropicMessagesRequest.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(str(exc)) from exc


def _validate_anthropic_content_block(block, *, allow_thinking: bool = False, allow_image: bool = False) -> None:
    if block.type == "thinking":
        if allow_thinking:
            return
        raise ValueError("thinking content blocks are only supported in assistant history")
    if block.type == "redacted_thinking":
        raise ValueError("redacted_thinking content blocks are not supported by this endpoint")
    if block.type == "image":
        if not allow_image:
            raise ValueError("image content blocks are only supported in user messages and their tool results")
        # The converter passes a url on for this server to read, and drops a source without data.
        source = block.source if isinstance(block.source, dict) else {}
        if source.get("type") != "base64" or not source.get("data"):
            raise ValueError("image content blocks must carry base64 data")
        return
    if block.type == "tool_reference":
        raise ValueError("tool_reference content blocks are not enabled for this deployment")
    if block.type == "search_result":
        raise ValueError("search_result content blocks are not enabled for this deployment")


def _validate_anthropic_features(request: AnthropicMessagesRequest) -> None:
    if request.betas:
        raise ValueError("betas is not enabled for this deployment")
    if request.tools:
        for tool in request.tools:
            if is_server_tool(tool):
                raise ValueError(f"server tool {tool.name!r} (type={tool.type!r}) is not enabled for this deployment")

    if request.system is not None and not isinstance(request.system, str):
        for block in request.system:
            _validate_anthropic_content_block(block)
    for message in request.messages:
        if isinstance(message.content, str):
            continue
        is_user = message.role == "user"
        for block in message.content:
            _validate_anthropic_content_block(block, allow_thinking=message.role == "assistant", allow_image=is_user)
            if block.type == "tool_result" and isinstance(block.content, list):
                for nested_block in block.content:
                    _validate_anthropic_content_block(nested_block, allow_image=is_user)


def _strip_anthropic_reasoning_history(
    anthropic_request: AnthropicMessagesRequest,
) -> tuple[AnthropicMessagesRequest, list[str | None]]:
    """Return a conversion copy plus canonical assistant reasoning history."""
    conversion_messages = []
    reasoning_history: list[str | None] = []
    for message in anthropic_request.messages:
        if message.role != "assistant":
            conversion_messages.append(message)
            continue
        if isinstance(message.content, str):
            conversion_messages.append(message)
            reasoning_history.append(None)
            continue
        thinking_blocks = [block for block in message.content if block.type == "thinking"]
        thinking_parts = [block.thinking for block in thinking_blocks if block.thinking]
        reasoning_history.append("\n".join(thinking_parts) or None)
        if thinking_blocks:
            message = message.model_copy(
                update={"content": [block for block in message.content if block.type != "thinking"]}
            )
        conversion_messages.append(message)
    return anthropic_request.model_copy(update={"messages": conversion_messages}), reasoning_history


def _with_note(message, note: str):
    """``message`` with ``note`` at its end, inside its last tool result, where Claude Code puts it itself."""
    if isinstance(message.content, str):
        return message.model_copy(update={"content": f"{message.content}\n\n{note}"})
    *head, last = message.content
    if last.type != "tool_result":
        return message.model_copy(update={"content": [*head, last, TextBlock(text=note)]})
    if isinstance(last.content, list):
        content = [*last.content, TextBlock(text=note)]
    else:
        content = f"{last.content}\n\n{note}" if last.content else note
    return message.model_copy(update={"content": [*head, last.model_copy(update={"content": content})]})


def _keep_inline_system_in_place(anthropic_request: AnthropicMessagesRequest) -> AnthropicMessagesRequest:
    """For a template with no inline system role: put each system message added after the first assistant turn
    into the user turn it follows. The converter would merge it into the leading prompt, rewriting the start of
    the history, and the session would branch."""
    messages, answered = [], False
    for message in anthropic_request.messages:
        if message.role == "system" and answered and messages[-1].role == "user":
            content = message.content
            if not isinstance(content, str):
                content = "\n".join(block.text for block in content if block.type == "text" and block.text)
            if content:
                messages[-1] = _with_note(messages[-1], f"<system-reminder>\n{content}\n</system-reminder>")
            continue
        answered = answered or message.role == "assistant"
        messages.append(message)
    return anthropic_request.model_copy(update={"messages": messages})


def _restore_anthropic_reasoning_history(openai_body: dict, reasoning_history: list[str | None]) -> None:
    """Map replayed assistant thinking blocks back to canonical reasoning content."""
    assistants = [message for message in openai_body["messages"] if message["role"] == "assistant"]
    if len(assistants) != len(reasoning_history):
        raise ValueError(
            f"assistant history count changed during Anthropic conversion: "
            f"{len(reasoning_history)} before, {len(assistants)} after"
        )
    for message, reasoning_content in zip(assistants, reasoning_history, strict=True):
        if reasoning_content is not None:
            message["reasoning_content"] = reasoning_content


def _unescape_anthropic_tool_arguments(openai_body: dict) -> None:
    for message in openai_body["messages"]:
        for tool_call in message.get("tool_calls") or []:
            function = tool_call["function"]
            function["arguments"] = json.dumps(json.loads(function["arguments"]), ensure_ascii=False)
