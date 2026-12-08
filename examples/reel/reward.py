"""REEL's v1 single-shot GRPO reward (arXiv 2610.16632, Eq. 2), with a VLM this run serves as the judge.

The reward is a weighted sum of a protocol score computed here and the trajectory and video quality the judge gives
one finished shot. Its settings (the judge prompt, the weights, the tool names, the protocol penalties, the payload
limits) are REEL's own, read at import from a pinned checkout of REEL's release by ``reel_source``; Miles holds none of
REEL's text. ``REEL_DIR`` must name that checkout wherever this module is imported, rollout workers included.

The harness's agent function leaves ``metadata["reel_trajectory_path"]``, REEL's single-shot trajectory file. A
trajectory REEL's reward would refuse as an infrastructure fault, or a judge that fails every attempt, gives None,
which drops the group; REEL retries such a rollout instead.
"""

import asyncio
import hashlib
import json
import logging
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from examples.reel.reel_source import ReelSpec, load_spec
from miles.rollout.rm_hub.scorers import ClipMedia
from miles.rollout.rm_hub.vlm_judge import JudgeRubric, ScoreField
from miles.utils.types import Sample

logger = logging.getLogger(__name__)

TRAJECTORY_KEY = "reel_trajectory_path"
REVIEW_FILE = "reward_review.json"
SPEC: ReelSpec = load_spec()

# Judged fields are 0-10 and weighted by REEL's weight / 10; the position and memory utility must be 0 in one shot.
CLIP_RUBRIC = JudgeRubric(
    instructions=SPEC.judge_instructions,
    fields={
        "episode_position": ScoreField(0, 0, weight=0.0),
        "trajectory_quality": ScoreField(0, 10, weight=SPEC.single_weights["trajectory_quality"] / 10),
        "video_quality": ScoreField(0, 10, weight=SPEC.single_weights["video_quality"] / 10),
        "memory_utility": ScoreField(0, 0, weight=0.0),
    },
    sampling={"temperature": 0.0, "max_tokens": 4096, "chat_template_kwargs": {"enable_thinking": False}},
)

_REGISTRY, _PLAN, _FINISH = "view_material_registry", "submit_evidence_plan", "finish_memory_session"
assert {_REGISTRY, _PLAN, _FINISH} <= set(SPEC.tool_names)


class TrajectoryError(ValueError):
    """The episode cannot be scored for a reason outside the policy's quality."""


async def reward(args, sample: Sample | list[Sample], *, judge, **kwargs) -> float | None | list[float | None]:
    """One episode's reward, or each episode's under ``--group-rm``."""
    if isinstance(sample, list):
        return list(await asyncio.gather(*(episode_reward(one, judge=judge) for one in sample)))
    return await episode_reward(sample, judge=judge)


async def episode_reward(sample: Sample, *, judge) -> float | None:
    path = (sample.metadata or {}).get(TRAJECTORY_KEY)
    if not isinstance(path, str) or not path:
        raise ValueError(f"sample {sample.index} has no {TRAJECTORY_KEY!r} in its metadata: is the REEL harness on?")
    try:
        trajectory = read_trajectory(Path(path))
        shot = checked_shot(trajectory)
        protocol = protocol_score(shot)
        clip = finished_clip(shot)
    except TrajectoryError as e:
        logger.warning(f"REEL reward: {path} cannot be scored: {e}")
        return None
    record = {"weights": SPEC.single_weights, "protocol": protocol, "trajectory_path": path}
    if clip is None or not protocol["valid"]:
        _write_record(Path(path), record | {"reward": 0.0, "judge_called": False})
        return 0.0
    (judged,) = await judge.score([ClipMedia(path=str(clip))], [judge_text(trajectory, shot, protocol)])
    total = (
        None if judged is None else min(1.0, max(0.0, SPEC.single_weights["protocol"] * protocol["score"] + judged))
    )
    _write_record(
        Path(path), record | {"reward": total, "judge_reward": judged, "judge_called": True, "clip": str(clip)}
    )
    return total


def read_trajectory(path: Path) -> Mapping[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise TrajectoryError(f"unreadable: {e}") from e

    def no_repeats(pairs):
        if len({key for key, _ in pairs}) < len(pairs):
            raise ValueError("a key repeats")
        return dict(pairs)

    def no_constants(name):
        raise ValueError(f"{name} is not JSON")

    try:
        value = json.loads(text, object_pairs_hook=no_repeats, parse_constant=no_constants)
    except ValueError as e:
        raise TrajectoryError(f"not strict JSON: {e}") from e
    return _object(value, "trajectory")


def checked_shot(trajectory: Mapping[str, Any]) -> Mapping[str, Any]:
    """The episode's one shot, once the episode has the shape REEL's reward accepts for a single shot."""
    _require(trajectory.get("schema_version") == SPEC.trajectory_schema, "schema_version is not REEL's")
    _require(not {"combined_video_path", "concat_error"} & set(trajectory), "it has removed concat fields")
    _require(trajectory.get("mode") == "single", "mode is not 'single'")
    _require(trajectory.get("fresh_conversation_per_shot") is True, "shots do not start fresh conversations")
    _require(_count(trajectory.get("expected_shots"), "expected_shots", least=1) == 1, "expected_shots is not 1")
    shots = trajectory.get("shots")
    _require(isinstance(shots, list) and len(shots) == 1, "shots does not hold exactly one record")
    shot = _object(shots[0], "the shot")
    _check_shot(shot)
    _require(
        _count(trajectory.get("completed_shots"), "completed_shots") == int(shot["completed"]),
        "completed_shots disagrees with the shot",
    )
    _require(
        _empty_list(trajectory.get("infrastructure_failures", [])), "the episode records an infrastructure failure"
    )
    finished = [str(shot["output_video_path"])] if shot["completed"] and shot.get("output_video_path") else []
    paths = trajectory.get("shot_video_paths")
    _require(isinstance(paths, list) and all(isinstance(p, str) and p for p in paths), "shot_video_paths is not paths")
    _require(paths == finished, "shot_video_paths disagrees with the shot")
    return shot


def _check_shot(shot: Mapping[str, Any]) -> None:
    _require(shot.get("episode_position") == 0, "the shot is not at position 0")
    _count(shot.get("shot_index"), "shot_index")
    requirement = shot.get("shot_requirement")
    _require(isinstance(requirement, str) and requirement.strip(), "shot_requirement is empty")
    _require(shot.get("fresh_conversation") is True, "the shot did not start a fresh conversation")
    _require(isinstance(shot.get("completed"), bool), "completed is not a boolean")
    _require(isinstance(shot.get("phase"), str) and shot["phase"], "phase is not a string")
    _require(shot.get("protocol_error") is None or isinstance(shot["protocol_error"], str), "protocol_error is odd")
    rejections = shot.get("format_rejections", [])
    _require(isinstance(rejections, list), "format_rejections is not a list")
    for number, rejection in enumerate(rejections, start=1):
        _check_rejection(_object(rejection, "a format rejection"), number)
    calls = shot.get("tool_calls")
    _require(isinstance(calls, list), "tool_calls is not a list")
    for call in calls:
        _check_call(_object(call, "a tool call"))
    for key in ("initial_memory_ids", "final_memory_ids"):
        ids = shot.get(key)
        _require(isinstance(ids, list) and all(isinstance(i, str) and i for i in ids), f"{key} is not ids")
        _require(len(set(ids)) == len(ids), f"{key} repeats an id")
    _require(_empty_list(shot.get("infrastructure_failures", [])), "the shot records an infrastructure failure")


def _check_rejection(rejection: Mapping[str, Any], number: int) -> None:
    _require(rejection.get("rejection_index") == number, "format rejections are not numbered 1, 2, ...")
    _count(rejection.get("assistant_turn"), "assistant_turn", least=1)
    kind, note = rejection.get("error_type"), rejection.get("message")
    _require(isinstance(kind, str) and 0 < len(kind) <= 128, "a format rejection's error_type is bad")
    _require(
        isinstance(note, str) and 0 < len(note) <= 512 and not {"\r", "\n"} & set(note),
        "a format rejection's message is bad",
    )
    digest = rejection.get("generated_wire_sha256")
    _require(
        isinstance(digest, str)
        and len(digest) == 71
        and digest.startswith("sha256:")
        and set(digest[7:]) <= set("0123456789abcdef"),
        "a format rejection's digest is not sha256:<hex>",
    )
    excerpt = rejection.get("generated_wire_excerpt")
    _require(isinstance(excerpt, str) and len(excerpt) <= 2048, "a format rejection's excerpt is bad")
    _require(isinstance(rejection.get("retry_allowed"), bool), "retry_allowed is not a boolean")
    _count(rejection.get("remaining_retries"), "remaining_retries")


def _check_call(call: Mapping[str, Any]) -> None:
    _require(isinstance(call.get("name"), str) and call["name"], "a tool call has no name")
    _object(call.get("arguments"), "a tool call's arguments")
    result = _object(call.get("result"), "a tool call's result")
    _require(isinstance(result.get("ok"), bool), "a tool result's ok is not a boolean")
    _require(result.get("error") != "infrastructure_failure", "a tool call hit an infrastructure failure")
    for key in ("phase_before", "phase_after"):
        _require(isinstance(call.get(key), str) and call[key], f"a tool call's {key} is empty")


def protocol_score(shot: Mapping[str, Any]) -> dict[str, Any]:
    """REEL's protocol check: a complete shot that opens on the registry, has a plan accepted and ends on an accepted
    finish scores 1 minus its rejection penalties; any other scores 0."""
    calls, rejections = list(shot["tool_calls"]), list(shot.get("format_rejections") or [])
    names = [str(call["name"]) for call in calls]
    accepted = [call["result"].get("ok") is True for call in calls]
    last = calls[-1] if calls else None
    passed = {
        "shot_not_complete": shot.get("completed") is True and shot.get("phase") == "complete",
        "protocol_error": not shot.get("protocol_error"),
        "unknown_tool": set(names) <= set(SPEC.tool_names),
        "registry_not_first": names[:1] == [_REGISTRY],
        "no_successful_evidence_plan": any(n == _PLAN and ok for n, ok in zip(names, accepted, strict=True)),
        "no_successful_terminal_finish": last is not None
        and last["name"] == _FINISH
        and accepted[-1]
        and last.get("phase_after") == "complete",
    }
    reasons = [reason for reason, ok in passed.items() if not ok]
    rejected = accepted.count(False)
    runtime = min(SPEC.failed_call_penalty.cap, SPEC.failed_call_penalty.per_item * rejected)
    formatting = min(SPEC.format_rejection_penalty.cap, SPEC.format_rejection_penalty.per_item * len(rejections))
    total = min(SPEC.total_penalty_cap, runtime + formatting)
    return {
        "score": 1.0 - total if not reasons else 0.0,
        "valid": not reasons,
        "failure_reasons": reasons,
        "tool_call_count": len(calls),
        "failed_tool_call_count": rejected,
        "format_rejection_count": len(rejections),
        "runtime_rejection_penalty": runtime,
        "format_rejection_penalty": formatting,
        "total_protocol_penalty": total,
        "format_rejection_error_types": [str(r.get("error_type") or "") for r in rejections],
        "unknown_tools": sorted(set(names) - set(SPEC.tool_names)),
    }


def finished_clip(shot: Mapping[str, Any]) -> Path | None:
    """The clip of a shot that says it finished, once it is a non-empty video file; None for an unfinished shot."""
    if shot.get("completed") is not True:
        return None
    raw = shot.get("output_video_path")
    _require(isinstance(raw, str) and raw, "a finished shot has no clip path")
    clip = Path(raw).expanduser()
    _require(clip.is_file() and clip.stat().st_size > 0, f"the clip {clip} is missing or empty")
    _require(_looks_like_video(clip), f"{clip} is not a video")
    return clip.resolve()


def judge_text(trajectory: Mapping[str, Any], shot: Mapping[str, Any], protocol: Mapping[str, Any]) -> str:
    payload = {
        "schema_version": SPEC.reward_input_schema,
        "mode": trajectory["mode"],
        "expected_shots": trajectory["expected_shots"],
        "video_layout": SPEC.video_layout,
        "shots": [_shot_evidence(shot, protocol)],
    }
    return SPEC.user_text_prefix + json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _shot_evidence(shot: Mapping[str, Any], protocol: Mapping[str, Any]) -> dict[str, Any]:
    """What REEL shows its judge of one shot, less the teacher source trajectory and reference hash we do not have."""
    steps = [
        {
            "step": step,
            "name": call["name"],
            "ok": call["result"]["ok"],
            "error": call["result"].get("error"),
            "phase_before": call["phase_before"],
            "phase_after": call["phase_after"],
            "arguments": shorten(call["arguments"]),
            "result": shorten(call["result"]),
        }
        for step, call in enumerate(shot["tool_calls"])
    ]
    before, after = list(shot["initial_memory_ids"]), list(shot["final_memory_ids"])
    evidence = {
        "episode_position": shot["episode_position"],
        "shot_index": shot["shot_index"],
        "shot_requirement": shot["shot_requirement"],
        "protocol": dict(protocol),
        "tool_calls": steps,
        "initial_memory_ids": before,
        "final_memory_ids": after,
        "added_memory_ids": sorted(set(after) - set(before)),
    }
    for key in ("accepted_evidence_plan", "condition_review", "selected_generation", "final_memory_bank"):
        evidence[key] = shorten(shot.get(key))
    return evidence


def shorten(value: Any, depth: int = 0) -> Any:
    """``value`` within REEL's payload limits: a long string or inline media becomes a hashed preview, and a long
    list, a wide object or a deep value is cut, saying how much was left out."""
    limits = SPEC.compaction
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, str):
        if value.startswith("data:"):
            return {"omitted_inline_media": True, "chars": len(value), "sha256": _sha256(value)}
        if len(value) > limits["max_string"]:
            return {"preview": value[: limits["max_string"]], "chars": len(value), "sha256": _sha256(value)}
        return value
    if depth >= limits["max_depth"]:
        encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
        return {"omitted_nested_value": True, "sha256": _sha256(encoded)}
    keep = limits["max_items"]
    if isinstance(value, Mapping):
        ordered = sorted(value.items(), key=lambda item: str(item[0]))
        short = {str(k): shorten(v, depth + 1) for k, v in ordered[:keep]}
        if len(ordered) > keep:
            short["__omitted_key_count__"] = len(ordered) - keep
        return short
    if isinstance(value, Sequence) and not isinstance(value, bytes | bytearray):
        items = [shorten(v, depth + 1) for v in list(value)[:keep]]
        return items + ([{"omitted_item_count": len(value) - keep}] if len(value) > keep else [])
    return str(value)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _looks_like_video(path: Path) -> bool:
    """An MP4 (not audio-only) or WebM by its first bytes; a file no signature claims goes by its suffix."""
    with path.open("rb") as stream:
        head = stream.read(16)
    if head[4:8] == b"ftyp":
        return head[8:12] not in (b"M4A ", b"M4B ", b"M4P ")
    if head.startswith(b"\x1a\x45\xdf\xa3"):
        return True
    other = (b"\xff\xd8\xff", b"\x89PNG", b"GIF87a", b"GIF89a", b"RIFF", b"fLaC", b"OggS", b"ID3", b"%PDF-")
    if head.startswith(other) or (len(head) > 1 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0):
        return False
    return path.suffix.lower() in (".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi")


def _require(condition: Any, problem: str) -> None:
    if not condition:
        raise TrajectoryError(problem)


def _object(value: Any, label: str) -> Mapping[str, Any]:
    _require(isinstance(value, Mapping), f"{label} is not an object")
    return value


def _count(value: Any, label: str, *, least: int = 0) -> int:
    _require(
        isinstance(value, int) and not isinstance(value, bool) and value >= least, f"{label} is not an int >= {least}"
    )
    return value


def _empty_list(value: Any) -> bool:
    _require(isinstance(value, list), "infrastructure_failures is not a list")
    return not value


def review_path(trajectory_path: Path) -> Path:
    """Beside the trajectory and named after it, since the harness keeps a run's trajectories in one directory."""
    return trajectory_path.with_name(f"{trajectory_path.stem}.{REVIEW_FILE}")


def _write_record(trajectory_path: Path, record: dict) -> None:
    target = review_path(trajectory_path)
    with tempfile.NamedTemporaryFile("w", dir=target.parent, prefix=f".{target.name}.", delete=False) as out:
        json.dump(record, out, sort_keys=True, indent=2, allow_nan=False)
    os.replace(out.name, target)
