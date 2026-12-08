"""REEL's nine-tool memory policy as a Miles agent function (``--custom-agent-function-path
examples.experimental.reel.agent.run``), one single-shot episode per call.

Each shot is one fresh conversation, REEL's system prompt and the shot's request, as in REEL's online loop
(``REEL/verl_recipe/storymem_memory_policy_rl/online_agent_loop.py``). Every turn the policy answers with one Qwen3.5
XML tool call, which REEL's strict parser reads and REEL's ``MemoryPolicyRuntime`` executes; the observation comes back
as a ``tool`` message (``trusted_tool_observation`` JSON, then any media REEL attaches), followed by a ``user`` message
with the host's event (``trusted_runtime_observation``) whenever the runtime waits on the host for the clip or for its
final frames. The runtime keeps its state in a file in the shot's directory.

The reward reads ``metadata["reel_trajectory_path"]``, REEL's episode trajectory. Clips, frames and the trajectory live
in the run's media directory, which the run removes at exit; with ``REEL_RECORD_DIR`` set the trajectory is also kept
there. An infrastructure failure ends the shot and raises ``InfraAbort``, which drops the sample.
"""

import asyncio
import copy
import functools
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from examples.experimental.reel.host import H3Host, ZImageCreator, image_seed
from examples.experimental.reel.paths import RECORD_DIR_ENV_VAR
from examples.experimental.reel.reel_bridge import (
    SYSTEM_CONTENT,
    SYSTEM_PROMPT,
    TOOL_PROTOCOL_VERSION,
    TOOL_SCHEMA_SHA256,
    TRAJECTORY_SCHEMA_VERSION,
    ToolCallFormatError,
    canonical_json,
    create_runtime,
    decode_state_seed,
    default_state_seed,
    format_repair_contract,
    is_infrastructure_rejection,
    parse_tool_call,
    previous_evidence_from_final_bundle,
    safe_name,
    sha256_text,
    state_component_sha256,
)
from miles.rollout.agentic.errors import InfraAbort
from miles.rollout.agentic.session import openai_session_url
from miles.utils.media_refs import agent_shared_media_dir

from storymem_policy.runtime import MemoryPolicyRuntime  # isort: skip

IMAGE_MODEL, VIDEO_MODEL = "zimage", "h3"
# REEL renders 5 s: its H3 transport refuses 4 s, which "fails in the model".
CLIP_SECONDS = 5
# REEL's per-shot limits: its collector's turn cap and its online loop's rejection limits.
MAX_TURNS = 48
MAX_FORMAT_REJECTIONS = 3
MAX_RUNTIME_REJECTIONS = 6
HOST_PHASES = frozenset({"awaiting_generation", "awaiting_final_evidence"})
REPLY_KEYS = ("role", "content", "reasoning_content", "tool_calls")
CHAT_TIMEOUT_SECS = 1800


def h3_fields(target: Mapping[str, Any], seconds: int, reference_images: tuple[str, ...]) -> dict:
    """MiniMax-H3 reads the clip's length only from ``target``, whose rest is its model entry's."""
    return {"target": {**target, "duration_seconds": float(seconds)}}


class ChatRefused(Exception):
    """The session answered a turn with a 4xx, such as a conversation past the engine's context length."""


@dataclass
class ShotResult:
    record: dict
    carry: dict
    output_video_path: str | None


@dataclass
class _Shot:
    """One shot's conversation and REEL's per-shot bookkeeping (``AgentData`` and ``MemoryPolicyToolSession``)."""

    runtime: MemoryPolicyRuntime
    host: H3Host
    messages: list[dict]
    call_log: list[dict] = field(default_factory=list)
    format_rejections: list[dict] = field(default_factory=list)
    infrastructure_failures: list[dict] = field(default_factory=list)
    turns: list[dict] = field(default_factory=list)
    environment_turns: int = 0
    protocol_error: str | None = None
    tool_seconds: float = 0.0

    @property
    def assistant_turns(self) -> int:
        return len(self.turns)


async def run(base_url: str, prompt: Any, request_kwargs: dict, metadata: dict, models: dict, **kwargs) -> dict:
    session_id = base_url.rstrip("/").rsplit("/", 1)[-1]
    requirement = _request_text(prompt)
    reel = metadata.get("reel") or {}
    state_seed = decode_state_seed(reel) if reel.get("state_seed") else default_state_seed()
    media_dir = agent_shared_media_dir()
    if not media_dir:
        raise ValueError(
            "REEL's agent needs --shared-media-dir: its clips and frames must be readable by every engine"
        )
    story_id = str(reel.get("story_id") or metadata.get("story_id") or "story")
    episode_dir = Path(media_dir) / "reel" / safe_name(session_id, "session")
    shot_spec = {
        "shot_index": int(reel.get("shot_index") or metadata.get("shot_index") or 0),
        "episode_position": 0,
        "shot_requirement": requirement,
    }
    async with httpx.AsyncClient(base_url=openai_session_url(base_url), timeout=CHAT_TIMEOUT_SECS) as client:
        chat = functools.partial(_chat, client, {**request_kwargs, "model": "default"})
        shot = await run_shot(
            chat=chat,
            models=models,
            media_dir=media_dir,
            episode_dir=episode_dir,
            story_id=story_id,
            episode_id=session_id,
            shot_spec=shot_spec,
            state_seed=state_seed,
            max_seq_len=metadata.get("max_seq_len"),
        )
    trajectory_path = write_trajectory(
        episode_dir,
        rollout_id=session_id,
        source_episode_id=str(reel.get("episode_id") or session_id),
        story_id=story_id,
        shots=[shot],
    )
    if shot.record["infrastructure_failures"]:
        failure = shot.record["infrastructure_failures"][0]
        raise InfraAbort("ReelInfrastructure", f"{failure['tool']}: {failure['type']}; trajectory {trajectory_path}")
    record = shot.record
    return {
        "reel_trajectory_path": str(trajectory_path),
        "reel": {
            "story_id": story_id,
            "shot_index": record["shot_index"],
            "completed": record["completed"],
            "phase": record["phase"],
            "protocol_error": record["protocol_error"],
            "assistant_turns": record["assistant_turns"],
            "format_rejections": len(record["format_rejections"]),
            "rejected_calls": sum(row["result"].get("ok") is False for row in record["tool_calls"]),
            "output_video_path": record["output_video_path"],
        },
        "agent_metrics": {"total_tool_time": record["miles"]["tool_seconds"]},
    }


async def run_shot(
    *,
    chat,
    models: Mapping[str, Mapping[str, Any]],
    media_dir: str,
    episode_dir: Path,
    story_id: str,
    episode_id: str,
    shot_spec: Mapping[str, Any],
    state_seed: Mapping[str, Any],
    max_seq_len: int | None = None,
) -> ShotResult:
    """One shot from ``state_seed``; the result's ``carry`` seeds the next shot of a window (REEL's
    ``_inherit_online_state``). ``chat(messages)`` returns ``(assistant message, finish_reason, usage)``."""
    requirement = str(shot_spec["shot_requirement"])
    creator = ZImageCreator(models[IMAGE_MODEL], media_dir=media_dir, loop=asyncio.get_running_loop())
    runtime, shot_dir = create_runtime(
        episode_dir=episode_dir,
        story_id=story_id,
        episode_id=episode_id,
        shot_spec=shot_spec,
        state_seed=state_seed,
        creator=creator,
    )
    creator.start(image_seed(runtime.state.data["request_id"]))
    video = models[VIDEO_MODEL]
    host = H3Host(
        video,
        shot_dir=shot_dir,
        media_dir=media_dir,
        seconds=CLIP_SECONDS,
        request_fields=functools.partial(h3_fields, dict((video.get("request_defaults") or {}).get("target") or {})),
    )
    shot = _Shot(
        runtime=runtime,
        host=host,
        messages=[
            {"role": "system", "content": SYSTEM_CONTENT},
            {"role": "user", "content": requirement},
        ],
    )
    while runtime.phase != "complete" and shot.protocol_error is None and not shot.infrastructure_failures:
        if shot.assistant_turns >= MAX_TURNS:
            shot.protocol_error = f"turn budget of {MAX_TURNS} exhausted"
            break
        await _policy_turn(shot, chat, max_seq_len)
    return _shot_result(shot, shot_spec, state_seed)


async def _policy_turn(shot: _Shot, chat, max_seq_len: int | None) -> None:
    began = time.monotonic()
    try:
        reply, finish_reason, usage = await chat(shot.messages)
    except ChatRefused as refused:
        shot.protocol_error = f"the session refused the next turn: {refused}"
        return
    shot.messages.append(reply)
    text = reply.get("content") or ""
    shot.turns.append(
        {"finish_reason": finish_reason, "seconds": round(time.monotonic() - began, 3), **_usage_fields(usage)}
    )
    try:
        name, arguments = parse_tool_call(text)
    except ToolCallFormatError as error:
        _reject_format(shot, error, text)
        return
    if finish_reason == "length":
        shot.protocol_error = "valid tool call could not be processed before a rollout length/turn limit"
        return
    began = time.monotonic()
    batch = [await _execute(shot, name, arguments)]
    if not shot.infrastructure_failures and shot.runtime.phase in HOST_PHASES:
        if (event := await _drive_host(shot)) is not None:
            batch.append(event)
    shot.tool_seconds += time.monotonic() - began
    shot.messages.extend(batch)
    shot.environment_turns += 1
    if sum(row["result"].get("ok") is False for row in shot.call_log) > MAX_RUNTIME_REJECTIONS:
        shot.protocol_error = "runtime rejection budget exhausted"
    elif max_seq_len and shot.turns[-1].get("total_tokens") and shot.turns[-1]["total_tokens"] >= max_seq_len:
        shot.protocol_error = f"the conversation reached max_seq_len {max_seq_len}"


async def _execute(shot: _Shot, name: str, arguments: dict) -> dict:
    """``CanonicalMemoryPolicyTool.execute``: one call through REEL's runtime, as the ``tool`` message answering it."""
    runtime = shot.runtime
    phase_before = runtime.phase
    try:
        observation = copy.deepcopy(await asyncio.to_thread(runtime.execute, name, copy.deepcopy(arguments)))
        media = _media_parts(observation.pop("_media_attachments", []))
        if is_infrastructure_rejection(observation):
            error = str(observation.get("error") or "runtime_rejection")
            observation = _infrastructure_failure(shot, name, "RuntimeInfrastructureRejection", runtime_error=error)
            media = []
    except Exception as exc:
        observation = _infrastructure_failure(shot, name, type(exc).__name__, detail=str(exc)[:4096])
        media = []
    shot.call_log.append(
        {
            "name": name,
            "arguments": copy.deepcopy(arguments),
            "result": copy.deepcopy(observation),
            "phase_before": phase_before,
            "phase_after": runtime.phase,
        }
    )
    envelope = {"trusted_tool_observation": {"name": name, "result": observation}}
    return {"role": "tool", "content": [{"type": "text", "text": canonical_json(envelope)}, *media]}


def _media_parts(attachments: list) -> list[dict]:
    parts = []
    for attachment in attachments:
        kind, path = attachment.get("type"), attachment.get("path")
        if kind not in ("image", "video") or not path or not os.path.isfile(path):
            # Qwen3.5 takes no audio; REEL's runtime sends audio as metadata text when audio is not perceivable.
            raise ValueError(f"the runtime attached unusable media: {attachment!r}")
        parts.append({"type": f"{kind}_url", f"{kind}_url": {"url": str(path)}})
    return parts


def _infrastructure_failure(shot: _Shot, tool: str, failure_type: str, **details) -> dict:
    """REEL's ``_record_infrastructure_failure``: kept privately; the policy sees a neutral observation."""
    message = "external tool infrastructure failed; retry this rollout"
    shot.infrastructure_failures.append({"tool": tool, "type": failure_type, "message": message, **details})
    return {"ok": False, "error": "infrastructure_failure", "message": message}


async def _drive_host(shot: _Shot) -> dict | None:
    """``_drive_host_phase``: the host's step, then exactly one new runtime event as the policy's next ``user`` turn."""
    runtime = shot.runtime
    events = runtime.state.data.get("host_events") or []
    before, phase = len(events), runtime.phase
    try:
        if phase == "awaiting_generation":
            await shot.host.generation_step(runtime)
        else:
            await shot.host.final_evidence_step(runtime)
    except Exception as exc:
        shot.infrastructure_failures.append(
            {"tool": "host_runtime", "phase": phase, "type": type(exc).__name__, "message": str(exc)[:4096]}
        )
        return None
    events = runtime.state.data.get("host_events") or []
    if len(events) != before + 1:
        raise RuntimeError("a host step did not append exactly one runtime event")
    envelope = {"trusted_runtime_observation": {"name": str(events[-1]["name"]), "result": events[-1]["observation"]}}
    return {"role": "user", "content": [{"type": "text", "text": canonical_json(envelope)}]}


def _reject_format(shot: _Shot, error: ValueError, generated: str) -> None:
    """``_reject_malformed_tool_call``: no tool runs; a retry is a host event, while the budget and a turn remain."""
    index = len(shot.format_rejections) + 1
    message = (" ".join(str(error).split()) or "invalid tool call")[:512]
    within_budget = index <= MAX_FORMAT_REJECTIONS
    retry_allowed = within_budget and shot.assistant_turns < MAX_TURNS
    record = {
        "rejection_index": index,
        "assistant_turn": shot.assistant_turns,
        "error_type": type(error).__name__,
        "message": message,
        "generated_wire_sha256": sha256_text(generated),
        "generated_wire_excerpt": generated[:2048],
        "retry_allowed": retry_allowed,
        "remaining_retries": max(0, MAX_FORMAT_REJECTIONS - index),
    }
    shot.format_rejections.append(record)
    if not retry_allowed:
        reason = "format rejection budget exhausted" if not within_budget else "no turn left for a format retry"
        shot.protocol_error = f"{reason}: {message}"
        return
    result = {
        "ok": False,
        "error": "invalid_tool_call_format",
        "error_type": record["error_type"],
        "message": message,
        "assistant_turn": record["assistant_turn"],
        "retry_allowed": True,
        "remaining_retries": record["remaining_retries"],
        "repair_contract": format_repair_contract(error),
    }
    envelope = {"trusted_runtime_observation": {"name": "tool_call_format_rejection", "result": result}}
    shot.messages.append({"role": "user", "content": [{"type": "text", "text": canonical_json(envelope)}]})
    shot.environment_turns += 1


def _shot_result(shot: _Shot, shot_spec: Mapping[str, Any], seed: Mapping[str, Any]) -> ShotResult:
    """REEL's shot record (``_run_one_shot``), plus this harness's per-turn token counts under ``miles``."""
    data = shot.runtime.state.data
    selected = data.get("selected_generation") or {}
    generation = shot.host.record["generations"].get(str(selected.get("generation_id") or ""))
    output = generation["output_path"] if generation and Path(generation["output_path"]).is_file() else None
    carry = {
        "registry_items": copy.deepcopy(data["registry"]["items"]),
        "memory_bank": copy.deepcopy(data["memory_bank"]),
        "previous_evidence": previous_evidence_from_final_bundle(shot.host.record),
    }
    requirement = str(shot_spec["shot_requirement"])
    reel_context = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": requirement}]
    record = {
        "shot_index": int(shot_spec["shot_index"]),
        "episode_position": int(shot_spec["episode_position"]),
        "shot_requirement": requirement,
        "shot_requirement_sha256": sha256_text(requirement),
        "fresh_conversation": True,
        "initial_context_sha256": sha256_text(canonical_json(reel_context)),
        "initial_state_sha256": state_component_sha256(seed),
        "final_state_sha256": state_component_sha256(carry),
        "source_reference_output_path": "",
        "source_reference_output_sha256": "",
        "source_trajectory_path": "",
        "source_trajectory_sha256": "",
        "source_request_id": "",
        "phase": shot.runtime.phase,
        "completed": shot.runtime.phase == "complete",
        "protocol_error": shot.protocol_error,
        "format_rejections": copy.deepcopy(shot.format_rejections),
        "assistant_turns": shot.assistant_turns,
        "environment_turns": shot.environment_turns,
        "tool_calls": copy.deepcopy(shot.call_log),
        "host_events": copy.deepcopy(data.get("host_events") or []),
        "infrastructure_failures": copy.deepcopy(shot.infrastructure_failures),
        "selected_generation_id": str(selected.get("generation_id") or "") or None,
        "output_video_path": output,
        "output_video_sha256": generation["output_sha256"] if output else None,
        "policy_state_path": str(shot.runtime.state.path),
        "initial_memory_ids": sorted(str(key) for key in seed["memory_bank"]),
        "final_memory_ids": sorted(str(key) for key in data.get("memory_bank", {})),
        "accepted_evidence_plan": copy.deepcopy(data.get("accepted_evidence_plan")),
        "condition_review": copy.deepcopy(data.get("condition_review")),
        "selected_generation": copy.deepcopy(data.get("selected_generation")),
        "final_memory_bank": copy.deepcopy(data.get("memory_bank") or {}),
        "miles": {
            "turns": copy.deepcopy(shot.turns),
            "tool_seconds": round(shot.tool_seconds, 3),
            "images_created": copy.deepcopy(shot.runtime.visual_evidence_creator.created),
            "host": copy.deepcopy(shot.host.record),
        },
    }
    return ShotResult(record=record, carry=carry, output_video_path=output)


def write_trajectory(
    episode_dir: Path, *, rollout_id: str, source_episode_id: str, story_id: str, shots: list[ShotResult]
) -> Path:
    """REEL's ``storymem.memory-policy.rl-rollout.v2`` episode trajectory, as its online loop writes it."""
    records = [shot.record for shot in shots]
    episode = {
        "schema_version": TRAJECTORY_SCHEMA_VERSION,
        "rollout_id": rollout_id,
        "source_episode_id": source_episode_id,
        "story_id": story_id,
        "mode": "single" if len(records) == 1 else "multi",
        "expected_shots": len(records),
        "completed_shots": sum(bool(row["completed"]) for row in records),
        "fresh_conversation_per_shot": True,
        "system_prompt_sha256": sha256_text(SYSTEM_PROMPT),
        "tool_protocol_version": TOOL_PROTOCOL_VERSION,
        "tool_schema_sha256": TOOL_SCHEMA_SHA256,
        "shots": records,
        "shot_video_paths": [
            row["output_video_path"] for row in records if row["completed"] and row["output_video_path"]
        ],
        "infrastructure_failures": [failure for row in records for failure in row["infrastructure_failures"]],
        "infrastructure_attempt": 1,
        "max_infrastructure_attempts": 1,
        "created_at_unix": time.time(),
    }
    path = _write_json(episode_dir / "trajectory.json", episode)
    if record_dir := os.environ.get(RECORD_DIR_ENV_VAR):
        path = _write_json(Path(record_dir) / f"{safe_name(rollout_id, 'rollout')}.json", episode)
    return path


def _write_json(path: Path, value: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(canonical_json(value) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    return path


async def _chat(client: httpx.AsyncClient, body: dict, messages: list[dict]) -> tuple[dict, str | None, dict]:
    try:
        response = await client.post("/chat/completions", json={**body, "messages": messages})
    except httpx.TransportError as exc:
        raise InfraAbort("ModelUnreachable", repr(exc)) from exc
    if response.status_code >= 500:
        raise InfraAbort("ModelServerError", f"{response.status_code} {response.text[:2000]}")
    if response.status_code >= 400:
        raise ChatRefused(f"{response.status_code} {response.text[:2000]}")
    payload = response.json()
    choice = payload["choices"][0]
    reply = {key: choice["message"][key] for key in REPLY_KEYS if choice["message"].get(key) is not None}
    return reply | {"role": "assistant"}, choice.get("finish_reason"), payload.get("usage") or {}


def _usage_fields(usage: Mapping[str, Any]) -> dict:
    keys = ("prompt_tokens", "completion_tokens", "total_tokens")
    return {key: usage[key] for key in keys if isinstance(usage.get(key), int)}


def _request_text(prompt: Any) -> str:
    if isinstance(prompt, str):
        return prompt
    users = [m["content"] for m in prompt if m.get("role") == "user"]
    if len(users) != 1 or not isinstance(users[0], str):
        raise ValueError("a REEL shot's prompt is one text user message")
    return users[0]
