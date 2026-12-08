"""Write ``fixtures.json``: single-shot trajectories with what REEL's own reward makes of them.

Runs REEL's ``gemini_reward.evaluate_episode`` (github.com/xuhang07/REEL at e9778ec114af) on each case, with Gemini
replaced by a stub that answers fixed scores, and records the protocol detail, the reward, the judge's user text, or
the infrastructure error REEL raises. Needs REEL's ``requirements.txt`` (jsonschema is enough for this):

    python tests/fast/examples/reel/make_fixtures.py --reel-dir /path/to/REEL
"""

import argparse
import copy
import hashlib
import json
import sys
import tempfile
import threading
from pathlib import Path

REEL_COMMIT = "e9778ec114af"
CLIP = "@CLIP@"
OUT = Path(__file__).with_name("fixtures.json")
# The bytes of an MP4's ftyp box are all REEL and the port read of a clip.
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


class StubGemini:
    """Answers REEL's judge request with fixed scores and keeps the user text it was sent."""

    def __init__(self, scores):
        self.scores, self.texts = scores, []

    def call_json(self, system_prompt, user_content, **kwargs):
        self.texts.append(user_content[0])
        trajectory_quality, video_quality = self.scores
        return {
            "episode_position": 0,
            "scores": {"trajectory_quality": trajectory_quality, "video_quality": video_quality, "memory_utility": 0},
            "failure_tags": [],
            "rationale": "stub",
        }


def with_sources(case, work, g, reel):
    """REEL's reward demands a hash-checked teacher trajectory and reference clip per shot; the port reads neither."""
    from tools.storymem_policy.contract import TOOL_PROTOCOL_VERSION
    from tools.storymem_policy.runtime import RUNTIME_VERSION
    from tools.storymem_policy.trajectory import TRAJECTORY_SCHEMA_VERSION
    from verl_recipe.storymem_memory_policy_rl.policy_profile import tool_schema_hash

    record = case["shots"][0]
    request = record["shot_requirement"]
    source = {
        "schema_version": TRAJECTORY_SCHEMA_VERSION,
        "runtime_version": RUNTIME_VERSION,
        "tool_protocol_version": TOOL_PROTOCOL_VERSION,
        "tool_schema_sha256": tool_schema_hash(),
        "final_phase": "complete",
        "raw_user_request": request,
        "request_id": "request-1",
        "raw_request_sha256": "sha256:" + hashlib.sha256(request.encode()).hexdigest(),
    }
    (work / "source.json").write_text(json.dumps(source))
    (work / "reference.mp4").write_bytes(MP4_BYTES + b"reference")
    record.update(
        source_trajectory_path=str(work / "source.json"),
        source_trajectory_sha256=g._canonical_json_sha256(source),
        source_reference_output_path=str(work / "reference.mp4"),
        source_reference_output_sha256=g._file_sha256(work / "reference.mp4"),
        source_request_id="request-1",
    )
    return case


def substitute(value, paths):
    text = json.dumps(value)
    for token, path in paths.items():
        text = text.replace(token, path)
    return json.loads(text)


def run_reel(name, case, scores, g):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "clip.mp4").write_bytes(MP4_BYTES)
        (work / "still.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
        paths = {CLIP: str(work / "clip.mp4"), "@PNG@": str(work / "still.png")}
        real = with_sources(substitute(case, paths), work, g, None)
        (work / "trajectory.json").write_text(json.dumps(real))
        stub = StubGemini(scores or (0, 0))
        limiter = type("Limiter", (), {"acquire": lambda self: 0.0})()
        g._get_client_state = lambda config: g._ClientState(
            client=stub, semaphore=threading.BoundedSemaphore(1), rate_limiter=limiter
        )
        g._load_config = lambda: g.RewardConfig(
            url="stub",
            model="stub",
            api_style="gemini",
            api_key="stub",
            max_attempts=1,
            review_repeats=1,
            timeout_seconds=1.0,
            max_output_tokens=4096,
            concurrency=1,
            qps=1.0,
            cooldown_seconds=0.0,
            rate_limit_state_path=work / "rate",
            max_inline_video_bytes=12 * 1024 * 1024,
        )
        try:
            result = g.evaluate_episode(work / "trajectory.json", mode="single")
        except g.RewardInfrastructureError as e:
            return {"reel_raises": str(e).replace(tmp, "@TMP@")}
        protocol = (
            result["components"]["protocol"] if result["policy_failure"] else result["components"]["protocol_detail"]
        )
        text = stub.texts[0] if stub.texts else None
        if text is not None:
            text = text.replace(paths[CLIP], CLIP)
        return {
            "reward": result["reward"],
            "judge_called": result["judge_called"],
            "protocol": protocol["shots"][0],
            "judge_user_text": text,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reel-dir", type=Path, required=True)
    reel = parser.parse_args().reel_dir.resolve()
    sys.path[:0] = [str(reel), str(reel / "tools")]
    from verl_recipe.storymem_memory_policy_rl import gemini_reward as g

    fixtures = []
    for name, (case, scores) in cases().items():
        expected = run_reel(name, copy.deepcopy(case), scores, g)
        fixtures.append({"name": name, "trajectory": case, "judge_scores": scores, "reel": expected})
    OUT.write_text(json.dumps({"reel_commit": REEL_COMMIT, "fixtures": fixtures}, indent=1, sort_keys=True) + "\n")
    print(f"wrote {len(fixtures)} fixtures to {OUT}")


if __name__ == "__main__":
    main()
