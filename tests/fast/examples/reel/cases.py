"""Single-shot REEL trajectories for the reward's tests: every protocol outcome REEL scores, and the shapes REEL's
reward refuses as infrastructure faults. ``@CLIP@`` and ``@PNG@`` stand for files a test writes."""

import hashlib

CLIP = "@CLIP@"
# An MP4's ftyp box: all REEL and the reward read of a clip.
MP4_BYTES = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + b"\x00" * 64

OK = {"ok": True}
STEPS = [
    (
        "view_material_registry",
        {"page": 1},
        {"ok": True, "items": [{"item_id": "M1", "kind": "image"}]},
        "need_registry",
        "planning",
    ),
    (
        "search_memory_bank",
        {"query": "the courier's red scarf"},
        {"ok": True, "matches": ["M1"]},
        "planning",
        "planning",
    ),
    ("view_memories", {"memory_ids": ["M1"]}, {"ok": True, "viewed": ["M1"]}, "planning", "planning"),
    (
        "submit_evidence_plan",
        {"plan": {"bindings": [{"subject": "courier", "evidence_id": "M1"}]}},
        {"ok": True, "plan_id": "P1"},
        "planning",
        "awaiting_generation",
    ),
    (
        "inspect_candidate",
        {"candidate_id": "C1"},
        {"ok": True, "frames": 12},
        "generation_review",
        "generation_review",
    ),
    (
        "submit_candidate_assessment",
        {"candidate_id": "C1", "accept": True},
        OK,
        "generation_review",
        "awaiting_final_evidence",
    ),
    ("update_memory_bank", {"writes": [{"subject": "courier", "source": "C1"}]}, OK, "writeback", "writeback"),
    ("finish_memory_session", {}, {"ok": True, "done": True}, "writeback", "complete"),
]
# Past REEL's compaction limits: 64 items, depth 6, 1,200 characters, inline media.
BULKY = {
    "queries": [f"q{i}" for i in range(70)],
    "deep": {"a": {"b": {"c": {"d": {"e": {"f": {"g": 1}}}}}}},
    "image": "data:image/png;base64,AAAA",
    "note": "n" * 1300,
    "ratio": 0.5,
    **{f"k{i}": i for i in range(70)},
}
REJECTED = {"ok": False, "error": "unauthorized_reference", "message": "view the memory before binding it"}


def call(name, arguments, result, before, after):
    return {"name": name, "arguments": arguments, "result": result, "phase_before": before, "phase_after": after}


def calls(*, failed_before_plan=0, drop=(), replace=None, append=()):
    """The happy path, with failed calls inserted before the plan, steps dropped or replaced, and calls appended."""
    rows = [call(*step) for index, step in enumerate(STEPS) if index not in drop]
    plan = next(i for i, row in enumerate(rows) if row["name"] == "submit_evidence_plan") if failed_before_plan else 0
    for _ in range(failed_before_plan):
        rows.insert(plan, call("view_memories", {"memory_ids": ["M9"]}, REJECTED, "planning", "planning"))
    for index, row in (replace or {}).items():
        rows[index] = row
    return rows + list(append)


def rejection(index):
    return {
        "rejection_index": index,
        "assistant_turn": index + 1,
        "error_type": "no_tool_call",
        "message": "The reply held no tool call.",
        "generated_wire_sha256": "sha256:" + hashlib.sha256(str(index).encode()).hexdigest(),
        "generated_wire_excerpt": "I will now view the registry.",
        "retry_allowed": True,
        "remaining_retries": max(0, 3 - index),
    }


def shot(**overrides):
    record = {
        "shot_index": 3,
        "episode_position": 0,
        "shot_requirement": "A courier in a red scarf runs across a rainy market at dusk; the camera tracks left.",
        "fresh_conversation": True,
        "phase": "complete",
        "completed": True,
        "protocol_error": None,
        "format_rejections": [],
        "assistant_turns": 8,
        "environment_turns": 8,
        "tool_calls": calls(),
        "host_events": [],
        "infrastructure_failures": [],
        "selected_generation_id": "G1",
        "output_video_path": CLIP,
        "output_video_sha256": None,
        "initial_memory_ids": ["M1"],
        "final_memory_ids": ["M1", "M2"],
        "accepted_evidence_plan": {"plan_id": "P1", "bindings": [{"subject": "courier", "evidence_id": "M1"}]},
        "condition_review": {"candidate_id": "C1", "verdict": "accept", "notes": "x" * 1500},
        "selected_generation": {"generation_id": "G1", "candidate_id": "C1"},
        "final_memory_bank": {"M1": {"subject": "courier"}, "M2": {"subject": "courier", "source": "C1"}},
    }
    return record | overrides


def trajectory(shot_record, **overrides):
    complete = shot_record["completed"]
    return {
        "schema_version": "storymem.memory-policy.rl-rollout.v2",
        "rollout_id": "rollout-1",
        "story_id": "story-1",
        "mode": "single",
        "expected_shots": 1,
        "completed_shots": int(complete),
        "fresh_conversation_per_shot": True,
        "shots": [shot_record],
        "shot_video_paths": [CLIP] if complete and shot_record.get("output_video_path") else [],
        "infrastructure_failures": [],
    } | overrides


def cases():
    incomplete = shot(completed=False, phase="writeback", output_video_path=None, tool_calls=calls(drop=(7,)))
    return {
        "clean": (trajectory(shot()), (7, 8)),
        "clean_full_marks": (trajectory(shot()), (10, 10)),
        "clean_zero_marks": (trajectory(shot()), (0, 0)),
        "clean_fractional_marks": (trajectory(shot()), (6.5, 7.25)),
        "one_failed_call": (trajectory(shot(tool_calls=calls(failed_before_plan=1))), (6, 7)),
        "failed_calls_and_format_rejections": (
            trajectory(shot(tool_calls=calls(failed_before_plan=3), format_rejections=[rejection(1), rejection(2)])),
            (5, 6),
        ),
        "combined_penalty_capped": (
            trajectory(
                shot(
                    tool_calls=calls(failed_before_plan=6),
                    format_rejections=[rejection(1), rejection(2), rejection(3)],
                )
            ),
            (4, 9),
        ),
        "runtime_penalty_capped": (trajectory(shot(tool_calls=calls(failed_before_plan=11))), (3, 3)),
        "format_penalty_capped": (trajectory(shot(format_rejections=[rejection(i) for i in range(1, 6)])), (8, 2)),
        "long_trajectory_compacted": (
            trajectory(
                shot(
                    tool_calls=calls(
                        replace={1: call("search_memory_bank", BULKY, {"ok": True, **BULKY}, "planning", "planning")}
                    )
                )
            ),
            (2, 5),
        ),
        "registry_not_first": (trajectory(shot(tool_calls=calls(drop=(0,)))), None),
        "unknown_tool": (
            trajectory(shot(tool_calls=calls(replace={1: call("web_search", {}, OK, "planning", "planning")}))),
            None,
        ),
        "evidence_plan_rejected": (
            trajectory(
                shot(tool_calls=calls(replace={3: call("submit_evidence_plan", {}, REJECTED, "planning", "planning")}))
            ),
            None,
        ),
        "no_evidence_plan": (trajectory(shot(tool_calls=calls(drop=(3,)))), None),
        "finish_not_last": (
            trajectory(shot(tool_calls=calls(append=[call("view_memories", {}, OK, "complete", "complete")]))),
            None,
        ),
        "finish_rejected": (
            trajectory(
                shot(
                    tool_calls=calls(
                        replace={7: call("finish_memory_session", {}, REJECTED, "writeback", "writeback")}
                    )
                )
            ),
            None,
        ),
        "finish_not_complete": (
            trajectory(
                shot(tool_calls=calls(replace={7: call("finish_memory_session", {}, OK, "writeback", "writeback")}))
            ),
            None,
        ),
        "protocol_error": (trajectory(shot(protocol_error="assistant turn limit reached")), None),
        "no_tool_calls": (trajectory(shot(tool_calls=[])), None),
        "shot_incomplete": (trajectory(incomplete), None),
        "phase_not_complete": (trajectory(shot(phase="writeback")), None),
        # REEL raises RewardInfrastructureError on each of these.
        "infra_tool_failure": (
            trajectory(
                shot(
                    tool_calls=calls(
                        replace={
                            2: call(
                                "view_memories",
                                {},
                                {"ok": False, "error": "infrastructure_failure"},
                                "planning",
                                "planning",
                            )
                        }
                    )
                )
            ),
            (7, 7),
        ),
        "infra_shot_failure": (trajectory(shot(infrastructure_failures=[{"tool": "x", "type": "Timeout"}])), (7, 7)),
        "infra_episode_failure": (trajectory(shot(), infrastructure_failures=[{"type": "Timeout"}]), (7, 7)),
        "infra_missing_clip": (
            trajectory(shot(output_video_path="/nonexistent/clip.mp4"), shot_video_paths=["/nonexistent/clip.mp4"]),
            (7, 7),
        ),
        "infra_schema_version": (trajectory(shot(), schema_version="storymem.memory-policy.rl-rollout.v1"), (7, 7)),
        "infra_multi_mode": (trajectory(shot(), mode="multi"), (7, 7)),
        "infra_duplicate_memory_ids": (trajectory(shot(final_memory_ids=["M1", "M1"])), (7, 7)),
        "infra_rejection_index": (trajectory(shot(format_rejections=[rejection(2)])), (7, 7)),
        "infra_completed_shots": (trajectory(shot(), completed_shots=0), (7, 7)),
        "infra_video_paths": (trajectory(shot(), shot_video_paths=[]), (7, 7)),
        "infra_bool_shot_index": (trajectory(shot(shot_index=True)), (7, 7)),
        "infra_not_a_video": (trajectory(shot(output_video_path="@PNG@"), shot_video_paths=["@PNG@"]), (7, 7)),
    }


def window_shot(position, *, memory_before, memory_after, **overrides):
    """Shot ``position`` of a window; ``miles.response_ids`` are its turns' chat ids, which samples are matched by."""
    ids = {"initial_memory_ids": memory_before, "final_memory_ids": memory_after}
    miles = {"response_ids": [f"chatcmpl-{position}-{turn}" for turn in range(3)]}
    return shot(episode_position=position, shot_index=3 + position, miles=miles, **ids) | overrides


def window(*overrides_by_shot, **trajectory_overrides):
    """A window of ``len(overrides_by_shot)`` shots that carries memory from each shot to the next."""
    shots = []
    for position, overrides in enumerate(overrides_by_shot):
        memory = [f"M{i}" for i in range(1, position + 2)]
        shots.append(
            window_shot(position, memory_before=memory, memory_after=memory + [f"M{position + 2}"]) | overrides
        )
    return {
        "schema_version": "storymem.memory-policy.rl-rollout.v2",
        "rollout_id": "window-1",
        "story_id": "story-1",
        "mode": "multi",
        "expected_shots": len(shots),
        "completed_shots": sum(row["completed"] for row in shots),
        "fresh_conversation_per_shot": True,
        "shots": shots,
        "shot_video_paths": [
            row["output_video_path"] for row in shots if row["completed"] and row["output_video_path"]
        ],
        "infrastructure_failures": [],
    } | trajectory_overrides


def window_cases():
    """Each case: a window and the judge's (trajectory, video, memory utility) for each of its shots, or None."""
    incomplete = {"completed": False, "phase": "writeback", "output_video_path": None, "tool_calls": calls(drop=(7,))}
    penalized = {"tool_calls": calls(failed_before_plan=2), "format_rejections": [rejection(1)]}
    broken_carry = window({}, {})
    broken_carry["shots"][1]["initial_memory_ids"] = ["M1"]
    gap = window({}, {})
    gap["shots"][1]["episode_position"] = 2
    return {
        "window_clean": (window({}, {}), [(7, 8, 6), (9, 5, 4)]),
        "window_four_shots_penalized": (
            window({}, penalized, {}, {"format_rejections": [rejection(1), rejection(2)]}),
            [(7, 8, 6), (6, 7, 5), (8, 9, 7), (5, 6.5, 3)],
        ),
        "window_full_marks": (window({}, {}, {}), [(10, 10, 10)] * 3),
        "window_zero_marks": (window({}, {}), [(0, 0, 0)] * 2),
        "window_shot_invalid": (window({}, {"tool_calls": calls(drop=(0,))}), None),
        "window_shot_incomplete": (window({}, incomplete, {}), None),
        "window_protocol_error": (window({"protocol_error": "assistant turn limit reached"}, {}), None),
        # REEL raises RewardInfrastructureError on each of these.
        "infra_window_carry_broken": (broken_carry, [(7, 7, 7)] * 2),
        "infra_window_position_gap": (gap, [(7, 7, 7)] * 2),
        "infra_window_one_shot": (window({}), [(7, 7, 7)]),
        "infra_window_short": (window({}, {}, expected_shots=3), [(7, 7, 7)] * 2),
        "infra_window_missing_clip": (
            window(
                {}, {"output_video_path": "/nonexistent/clip.mp4"}, shot_video_paths=[CLIP, "/nonexistent/clip.mp4"]
            ),
            [(7, 7, 7)] * 2,
        ),
        "infra_window_shot_failure": (
            window({}, {"infrastructure_failures": [{"tool": "x", "type": "Timeout"}]}),
            [(7, 7, 7)] * 2,
        ),
        "infra_window_video_paths": (window({}, {}, shot_video_paths=[CLIP]), [(7, 7, 7)] * 2),
    }
