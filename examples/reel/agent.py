"""REEL's nine-tool memory policy as a Miles agent function (``--custom-agent-function-path
examples.reel.agent.run``), one episode per call: a single shot, or a window of a story's consecutive shots.

Each shot is one fresh conversation, REEL's system prompt and the shot's request, as in REEL's online loop
(``REEL/verl_recipe/storymem_memory_policy_rl/online_agent_loop.py``). Every turn the policy answers with one Qwen3.5
XML tool call, which REEL's strict parser reads and REEL's ``MemoryPolicyRuntime`` executes; the observation comes back
as a ``tool`` message (``trusted_tool_observation`` JSON, then any media REEL attaches), followed by a ``user`` message
with the host's event (``trusted_runtime_observation``) whenever the runtime waits on the host for the clip or for its
final frames. The runtime keeps its state in a file in the shot's directory. A window's shots share only REEL's carry:
each later shot starts from the previous one's registry, committed memory and accepted tail frame.

The reward reads ``metadata["reel_trajectory_path"]``, REEL's episode trajectory. Clips, frames and the trajectory live
in the run's media directory, which the run removes at exit; with ``REEL_RECORD_DIR`` set the trajectory is also kept
there. An infrastructure failure ends the episode and raises ``InfraAbort``, which drops the sample; a policy failure
ends only its shot, as REEL's loop never shortens a window for one.
"""

import asyncio
import copy
import functools
import os
import shutil
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from examples.reel.host import H3Host, ZImageCreator, image_seed, make_collector
from examples.reel.paths import RECORD_DIR_ENV_VAR
from examples.reel.reel_bridge import (
    SYSTEM_CONTENT,
    SYSTEM_PROMPT,
    TOOL_PROTOCOL_VERSION,
    TOOL_SCHEMA_SHA256,
    TRAJECTORY_SCHEMA_VERSION,
    CanonicalMemoryPolicyTool,
    MemoryPolicyToolSession,
    ToolCallFormatError,
    canonical_json,
    create_runtime,
    decode_state_seed,
    inherit_online_state,
    parse_tool_call,
    previous_evidence_from_final_bundle,
    record_infrastructure_failure,
    reject_malformed_tool_call,
    safe_name,
    sha256_text,
    state_component_sha256,
    state_seed,
)
from miles.rollout.agentic.errors import InfraAbort
from miles.rollout.agentic.session import openai_session_url
from miles.utils.media_refs import agent_shared_media_dir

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


class _Shot:
    """One shot's conversation, with the attributes REEL's tools and format rejection read from veRL's ``AgentData``."""

    def __init__(self, runtime, host: H3Host, messages: list[dict]) -> None:
        self.runtime, self.host, self.messages = runtime, host, messages
        self._memory_policy_session = MemoryPolicyToolSession(runtime=runtime)
        self._format_rejections: list[dict] = []
        self._protocol_error: str | None = None
        self.tool_calls: list = []
        self.turns: list[dict] = []
        self.response_ids: list[str] = []
        self.user_turns = 0
        self.tool_seconds = 0.0

    @property
    def assistant_turns(self) -> int:
        return len(self.turns)

    @property
    def call_log(self) -> list[dict]:
        return self._memory_policy_session.call_log

    @property
    def infrastructure_failures(self) -> list[dict]:
        return self._memory_policy_session.infrastructure_failures

    @property
    def ended(self) -> bool:
        return (
            self.runtime.phase == "complete" or self._protocol_error is not None or bool(self.infrastructure_failures)
        )


async def run(base_url: str, prompt: Any, request_kwargs: dict, metadata: dict, models: dict, **kwargs) -> dict:
    """One episode: the row's window (``metadata["reel"]["shot_specs"]``, REEL's ``episode_windows`` rows), or the
    prompt's one request as a single shot."""
    session_id = base_url.rstrip("/").rsplit("/", 1)[-1]
    reel = metadata.get("reel") or {}
    specs = episode_shots(reel, prompt, metadata)
    media_dir = agent_shared_media_dir()
    if not media_dir:
        raise ValueError(
            "REEL's agent needs --shared-media-dir: its clips and frames must be readable by every engine"
        )
    story_id = str(reel.get("story_id") or metadata.get("story_id") or "story")
    episode_dir = Path(media_dir) / "reel" / safe_name(session_id, "session")
    async with httpx.AsyncClient(base_url=openai_session_url(base_url), timeout=CHAT_TIMEOUT_SECS) as client:
        chat = functools.partial(_chat, client, {**request_kwargs, "model": "default"})
        shots = await play_window(
            specs,
            chat=chat,
            models=models,
            media_dir=media_dir,
            episode_dir=episode_dir,
            story_id=story_id,
            episode_id=session_id,
            max_seq_len=metadata.get("max_seq_len"),
        )
    trajectory_path = write_trajectory(
        episode_dir,
        rollout_id=session_id,
        source_episode_id=str(reel.get("episode_id") or session_id),
        story_id=story_id,
        shots=shots,
        expected_shots=len(specs),
    )
    if failures := [failure for shot in shots for failure in shot.record["infrastructure_failures"]]:
        raise InfraAbort(
            "ReelInfrastructure", f"{failures[0]['tool']}: {failures[0]['type']}; trajectory {trajectory_path}"
        )
    summaries = [_shot_summary(shot.record) for shot in shots]
    return {
        "reel_trajectory_path": str(trajectory_path),
        "reel": (
            {"story_id": story_id, **summaries[0]} if len(specs) == 1 else {"story_id": story_id, "shots": summaries}
        ),
        "agent_metrics": {"total_tool_time": round(sum(shot.record["miles"]["tool_seconds"] for shot in shots), 3)},
    }


def episode_shots(reel: Mapping[str, Any], prompt: Any, metadata: Mapping[str, Any]) -> list[tuple[dict, dict]]:
    """Each shot's spec and REEL state seed, in window order; a row without ``shot_specs`` is the prompt's one shot."""
    if "shot_specs" not in reel:
        seed = decode_state_seed(reel) if reel.get("state_seed") else state_seed()
        index = int(reel.get("shot_index") or metadata.get("shot_index") or 0)
        return [({"shot_index": index, "episode_position": 0, "shot_requirement": _request_text(prompt)}, seed)]
    return [
        (
            {
                "shot_index": int(spec["shot_index"]),
                "episode_position": position,
                "shot_requirement": spec["shot_requirement"],
            },
            decode_state_seed(spec),
        )
        for position, spec in enumerate(reel["shot_specs"])
    ]


async def play_window(specs: list[tuple[dict, dict]], **shot_kwargs) -> list["ShotResult"]:
    """REEL's ``_execute_episode_shots``: every shot in order, each later one seeded from the previous shot's carry by
    REEL's ``_inherit_online_state`` and opening on its accepted tail frame; only an infrastructure failure stops the
    window."""
    shots: list[ShotResult] = []
    for shot_spec, seed in specs:
        opening_frame = None
        if shots:
            seed = inherit_online_state(seed, shots[-1].carry)
            opening_frame = tail_frame(shots[-1].carry)
        shots.append(await run_shot(shot_spec=shot_spec, state_seed=seed, opening_frame=opening_frame, **shot_kwargs))
        if shots[-1].record["infrastructure_failures"]:
            break
    return shots


def tail_frame(carry: Mapping[str, Any]) -> str | None:
    """The image of the accepted tail frame a shot carries on, which only a shot that finished with a clip has."""
    for record in carry["previous_evidence"].values():
        return str(record["representations"][record["default_representation_id"]]["path"])
    return None


def _shot_summary(record: Mapping[str, Any]) -> dict:
    return {
        "shot_index": record["shot_index"],
        "completed": record["completed"],
        "phase": record["phase"],
        "protocol_error": record["protocol_error"],
        "assistant_turns": record["assistant_turns"],
        "format_rejections": len(record["format_rejections"]),
        "rejected_calls": sum(row["result"].get("ok") is False for row in record["tool_calls"]),
        "output_video_path": record["output_video_path"],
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
    opening_frame: str | None = None,
) -> ShotResult:
    """One shot from ``state_seed``; the result's ``carry`` seeds the next shot of a window (REEL's
    ``_inherit_online_state``). ``chat(messages)`` returns ``(assistant message, finish_reason, usage, response id)``;
    ``opening_frame`` is the image H3 opens each clip on, the previous shot's tail frame in a window."""
    requirement = str(shot_spec["shot_requirement"])
    loop = asyncio.get_running_loop()
    video = models[VIDEO_MODEL]
    target = dict((video.get("request_defaults") or {}).get("target") or {})
    creator = ZImageCreator(models[IMAGE_MODEL], media_dir=media_dir, loop=loop)
    collector = make_collector(
        image_creator=creator,
        video_model=video,
        media_dir=media_dir,
        seconds=CLIP_SECONDS,
        request_fields=functools.partial(h3_fields, target),
        artifact_root=episode_dir / "h3",
        loop=loop,
        opening_frame=opening_frame,
    )
    runtime, record, shot_dir = create_runtime(
        episode_dir=episode_dir,
        story_id=story_id,
        episode_id=episode_id,
        shot_spec=shot_spec,
        state_seed=state_seed,
        collector=collector,
    )
    creator.start(image_seed(runtime.state.data["request_id"]))
    host = H3Host(collector, record=record, shot_dir=shot_dir, story_id=story_id, shot_spec=shot_spec)
    shot = _Shot(
        runtime, host, [{"role": "system", "content": SYSTEM_CONTENT}, {"role": "user", "content": requirement}]
    )
    while not shot.ended:
        await _policy_turn(shot, chat, max_seq_len)
    return _shot_result(shot, shot_spec, state_seed)


async def _policy_turn(shot: _Shot, chat, max_seq_len: int | None) -> None:
    began = time.monotonic()
    try:
        reply, finish_reason, usage, response_id = await chat(shot.messages)
    except ChatRefused as refused:
        shot._protocol_error = f"the session refused the next turn: {refused}"
        return
    shot.messages.append(reply)
    shot.response_ids.append(response_id)
    text = reply.get("content") or ""
    shot.turns.append(
        {"finish_reason": finish_reason, "seconds": round(time.monotonic() - began, 3), **_usage_fields(usage)}
    )
    try:
        name, arguments = parse_tool_call(text)
    except ToolCallFormatError as error:
        await reject_malformed_tool_call(
            shot,
            error,
            generated_wire=text,
            max_format_rejections=MAX_FORMAT_REJECTIONS,
            max_assistant_turns=MAX_TURNS,
            append_environment_messages=_append_environment_messages,
        )
        return
    # veRL stops a turn that reaches its length or the turn cap before running its call, as REEL's loop relies on.
    if finish_reason == "length" or shot.assistant_turns >= MAX_TURNS:
        shot._protocol_error = (
            f"turn {shot.assistant_turns} ended by {finish_reason or 'the turn cap'} before its call ran"
        )
        return
    began = time.monotonic()
    batch = [await _execute(shot, name, arguments)]
    if not shot.infrastructure_failures and shot.runtime.phase in HOST_PHASES:
        if (event := await _drive_host(shot)) is not None:
            batch.append(event)
    shot.tool_seconds += time.monotonic() - began
    await _append_environment_messages(shot, messages_and_attachments=[(message, ()) for message in batch])
    rejected = sum(row["result"].get("ok") is False for row in shot.call_log)
    if rejected > MAX_RUNTIME_REJECTIONS:
        shot._protocol_error = f"{rejected} rejected tool calls, past the limit of {MAX_RUNTIME_REJECTIONS}"
    elif max_seq_len and shot.turns[-1].get("total_tokens", 0) >= max_seq_len:
        shot._protocol_error = f"the conversation reached max_seq_len {max_seq_len}"


async def _append_environment_messages(shot: _Shot, *, messages_and_attachments, require_preceding_tool_call=True):
    """The environment's turn: messages that already carry their media, as one more user turn."""
    shot.messages.extend(message for message, _ in messages_and_attachments)
    shot.user_turns += 1
    return True


async def _execute(shot: _Shot, name: str, arguments: dict) -> dict:
    """One call through REEL's ``CanonicalMemoryPolicyTool``, as the ``tool`` message answering it."""
    response, _, private = await CanonicalMemoryPolicyTool({"tool_name": name}).execute(
        None, arguments, agent_data=shot
    )
    try:
        media = _media_parts(private["_media_attachments"])
    except ValueError as exc:
        record_infrastructure_failure(
            shot._memory_policy_session, tool_name=name, failure_type="UnusableMedia", runtime_error=str(exc)[:500]
        )
        media = []
    return {"role": "tool", "content": [{"type": "text", "text": response.text}, *media]}


def _media_parts(attachments: list) -> list[dict]:
    parts = []
    for attachment in attachments:
        kind, path = attachment.get("type"), attachment.get("path")
        if kind not in ("image", "video") or not path or not os.path.isfile(path):
            # Qwen3.5 takes no audio; REEL's runtime sends audio as metadata text when audio is not perceivable.
            raise ValueError(f"the runtime attached unusable media: {attachment!r}")
        parts.append({"type": f"{kind}_url", f"{kind}_url": {"url": str(path)}})
    return parts


async def _drive_host(shot: _Shot) -> dict | None:
    """The host's step, then exactly one new runtime event as the policy's next ``user`` turn."""
    runtime = shot.runtime
    before, phase = len(runtime.state.data.get("host_events") or []), runtime.phase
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


def _shot_result(shot: _Shot, shot_spec: Mapping[str, Any], seed: Mapping[str, Any]) -> ShotResult:
    """The shot's entry in REEL's ``rl-rollout.v2`` trajectory, the record REEL's reward reads, and the carry a next
    shot inherits; ``miles`` adds per-turn token counts and timings, each turn's chat-completion id (the session's
    ``response_id``, which finds a training sample's shot), the images made and the host checkpoint."""
    data = shot.runtime.state.data
    carry = {
        "registry_items": copy.deepcopy(data["registry"]["items"]),
        "memory_bank": copy.deepcopy(data["memory_bank"]),
        "previous_evidence": previous_evidence_from_final_bundle(shot.host.record),
    }
    record = {
        **_request_fields(shot_spec),
        **_conversation_fields(shot),
        **_state_fields(shot, seed, carry),
        "miles": {
            "turns": copy.deepcopy(shot.turns),
            "response_ids": list(shot.response_ids),
            "tool_seconds": round(shot.tool_seconds, 3),
            "images_created": copy.deepcopy(shot.runtime.visual_evidence_creator.created),
            "host": copy.deepcopy(shot.host.record),
        },
    }
    return ShotResult(record=record, carry=carry, output_video_path=record["output_video_path"])


def _request_fields(shot_spec: Mapping[str, Any]) -> dict:
    requirement = str(shot_spec["shot_requirement"])
    opening = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": requirement}]
    # These rows are not drawn from a REEL collector trajectory, so the trajectory's source fields stay empty.
    sources = (
        "reference_output_path",
        "reference_output_sha256",
        "trajectory_path",
        "trajectory_sha256",
        "request_id",
    )
    return {
        "shot_index": int(shot_spec["shot_index"]),
        "episode_position": int(shot_spec["episode_position"]),
        "shot_requirement": requirement,
        "shot_requirement_sha256": sha256_text(requirement),
        "fresh_conversation": True,
        "initial_context_sha256": sha256_text(canonical_json(opening)),
        **{f"source_{name}": "" for name in sources},
    }


def _conversation_fields(shot: _Shot) -> dict:
    return {
        "protocol_error": shot._protocol_error,
        "format_rejections": copy.deepcopy(shot._format_rejections),
        "assistant_turns": shot.assistant_turns,
        "environment_turns": shot.user_turns,
        "tool_calls": copy.deepcopy(shot.call_log),
        "host_events": copy.deepcopy(shot.runtime.state.data.get("host_events") or []),
        "infrastructure_failures": copy.deepcopy(shot.infrastructure_failures),
    }


def _state_fields(shot: _Shot, seed: Mapping[str, Any], carry: Mapping[str, Any]) -> dict:
    data, state_path = shot.runtime.state.data, Path(shot.runtime.state.path)
    selected_id = str((data.get("selected_generation") or {}).get("generation_id") or "") or None
    clip = (shot.host.record.get("generations") or {}).get(selected_id or "") or {}
    clip_path = Path(str(clip.get("output_path") or ""))
    has_clip = clip_path.is_file()
    initial = state_path.with_name("initial_policy_state.json")
    snapshot = {
        key: copy.deepcopy(data.get(key))
        for key in ("accepted_evidence_plan", "condition_review", "selected_generation")
    }
    return {
        "phase": shot.runtime.phase,
        "completed": shot.runtime.phase == "complete",
        "selected_generation_id": selected_id,
        "output_video_path": str(clip_path.resolve()) if has_clip else None,
        "output_video_sha256": str(clip.get("output_sha256") or "") if has_clip else None,
        "policy_state_path": str(state_path),
        "initial_policy_state_path": str(initial),
        "initial_policy_state_sha256": sha256_text(initial.read_text(encoding="utf-8")),
        "initial_state_sha256": state_component_sha256(seed),
        "final_state_sha256": state_component_sha256(carry),
        "initial_memory_ids": sorted(map(str, seed["memory_bank"])),
        "final_memory_ids": sorted(map(str, data.get("memory_bank") or {})),
        "final_memory_bank": copy.deepcopy(data.get("memory_bank") or {}),
        **snapshot,
    }


def write_trajectory(
    episode_dir: Path,
    *,
    rollout_id: str,
    source_episode_id: str,
    story_id: str,
    shots: list[ShotResult],
    expected_shots: int,
) -> Path:
    """The episode as REEL's ``storymem.memory-policy.rl-rollout.v2`` trajectory: one attempt, the records of the shots
    it played, fewer than ``expected_shots`` only after an infrastructure failure."""
    records = [shot.record for shot in shots]
    finished = [row for row in records if row["completed"]]
    # One attempt: an infrastructure failure drops the sample rather than retrying it, as REEL's loop does.
    episode = {
        "schema_version": TRAJECTORY_SCHEMA_VERSION,
        "created_at_unix": time.time(),
        "rollout_id": rollout_id,
        "source_episode_id": source_episode_id,
        "story_id": story_id,
        "mode": "single" if expected_shots == 1 else "multi",
        "system_prompt_sha256": sha256_text(SYSTEM_PROMPT),
        "tool_schema_sha256": TOOL_SCHEMA_SHA256,
        "tool_protocol_version": TOOL_PROTOCOL_VERSION,
        "fresh_conversation_per_shot": True,
        "shots": records,
        "expected_shots": expected_shots,
        "completed_shots": len(finished),
        "shot_video_paths": [row["output_video_path"] for row in finished if row["output_video_path"]],
        "infrastructure_failures": [failure for row in records for failure in row["infrastructure_failures"]],
        "infrastructure_attempt": 1,
        "max_infrastructure_attempts": 1,
    }
    path = _write_json(episode_dir / "trajectory.json", episode)
    if record_dir := os.environ.get(RECORD_DIR_ENV_VAR):
        path = _keep(Path(record_dir), safe_name(rollout_id, "rollout"), episode)
    return path


def _keep(record_dir: Path, name: str, episode: Mapping[str, Any]) -> Path:
    """The trajectory in the run's record directory, its finished clips copied beside it and its paths moved to them,
    since Miles removes the media directory at exit."""
    kept = copy.deepcopy(episode)
    for shot in kept["shots"]:
        if source := shot["output_video_path"]:
            target = record_dir / name / f"shot_{shot['shot_index']}{Path(source).suffix}"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            shot["output_video_path"] = str(target)
    kept["shot_video_paths"] = [row["output_video_path"] for row in kept["shots"] if row["completed"]]
    return _write_json(record_dir / f"{name}.json", kept)


def _write_json(path: Path, value: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(canonical_json(value) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    return path


async def _chat(client: httpx.AsyncClient, body: dict, messages: list[dict]) -> tuple[dict, str | None, dict, str]:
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
    return (
        reply | {"role": "assistant"},
        choice.get("finish_reason"),
        payload.get("usage") or {},
        payload.get("id") or "",
    )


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
