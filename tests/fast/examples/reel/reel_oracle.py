"""What REEL's own v1 reward makes of each case in ``cases.py``, single-shot and window, run in its own process from a REEL checkout, and REEL's
own check of a trajectory the harness wrote.

    python reel_oracle.py <REEL checkout> <out.json> [<trajectory.json> <single|multi>]

REEL's ``gemini_reward.evaluate_episode`` runs on each case with Gemini replaced by a stub that answers the case's
judge scores; it needs REEL's requirements (jsonschema is enough). REEL puts its own ``tools`` first on ``sys.path``,
which is why it runs here and not in the test process, where it would shadow Miles' ``tools``.
"""

import copy
import hashlib
import json
import re
import sys
import tempfile
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import cases  # noqa: E402


class _StubJudge:
    """Answers a single shot's (trajectory, video) pair, or each window position's (trajectory, video, memory)."""

    def __init__(self, scores):
        self.scores, self.texts = scores, []

    def call_json(self, system_prompt, user_content, **kwargs):
        self.texts.append(user_content[0])
        position = int(re.match(r"target_episode_position=(\d+)", user_content[0]).group(1))
        terms = self.scores[position] if isinstance(self.scores, list) else (*self.scores, 0)
        scores = dict(zip(("trajectory_quality", "video_quality", "memory_utility"), terms, strict=True))
        return {"episode_position": position, "scores": scores, "failure_tags": [], "rationale": "stub"}


def _with_teacher_source(trajectory, work, g):
    """REEL's reward insists on a hash-checked teacher trajectory and reference clip per shot; ours reads neither."""
    from tools.storymem_policy.contract import TOOL_PROTOCOL_VERSION
    from tools.storymem_policy.runtime import RUNTIME_VERSION
    from tools.storymem_policy.trajectory import TRAJECTORY_SCHEMA_VERSION
    from verl_recipe.storymem_memory_policy_rl.policy_profile import tool_schema_hash

    (work / "reference.mp4").write_bytes(cases.MP4_BYTES + b"reference")
    for position, shot in enumerate(trajectory["shots"], start=1):
        request = shot["shot_requirement"]
        source = {
            "schema_version": TRAJECTORY_SCHEMA_VERSION,
            "runtime_version": RUNTIME_VERSION,
            "tool_protocol_version": TOOL_PROTOCOL_VERSION,
            "tool_schema_sha256": tool_schema_hash(),
            "final_phase": "complete",
            "raw_user_request": request,
            "request_id": f"request-{position}",
            "raw_request_sha256": "sha256:" + hashlib.sha256(request.encode()).hexdigest(),
        }
        source_path = work / ("source.json" if position == 1 else f"source-{position}.json")
        source_path.write_text(json.dumps(source))
        shot.update(
            source_trajectory_path=str(source_path),
            source_trajectory_sha256=g._canonical_json_sha256(source),
            source_reference_output_path=str(work / "reference.mp4"),
            source_reference_output_sha256=g._file_sha256(work / "reference.mp4"),
            source_request_id=f"request-{position}",
        )
    return trajectory


def _run(case, scores, g):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "clip.mp4").write_bytes(cases.MP4_BYTES)
        (work / "still.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
        text = json.dumps(case).replace(cases.CLIP, str(work / "clip.mp4")).replace("@PNG@", str(work / "still.png"))
        (work / "trajectory.json").write_text(json.dumps(_with_teacher_source(json.loads(text), work, g)))
        stub = _StubJudge(scores or (0, 0))
        limiter = type("Limiter", (), {"acquire": lambda self: 0.0})()
        g._get_client_state = lambda config: g._ClientState(stub, threading.BoundedSemaphore(1), limiter)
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
            result = g.evaluate_episode(work / "trajectory.json", mode=case["mode"])
        except g.RewardInfrastructureError as e:
            return {"raises": str(e)}
        components = result["components"]
        protocol = components["protocol"] if result["policy_failure"] else components["protocol_detail"]
        texts = [text.replace(str(work / "clip.mp4"), cases.CLIP) for text in stub.texts]
        return {
            "reward": result["reward"],
            "local_shot_rewards": result["local_shot_rewards"],
            "judge_called": result["judge_called"],
            "protocol": protocol["shots"][0],
            "protocols": protocol["shots"],
            "judge_text": texts[0] if texts else None,
            "judge_texts": texts,
        }


def _check(trajectory_path, mode, g):
    """REEL's own trajectory check, the multi-shot memory carry included (``gemini_reward._validate_trajectory``)."""
    with tempfile.TemporaryDirectory() as tmp:
        trajectory = _with_teacher_source(json.loads(Path(trajectory_path).read_text()), Path(tmp), g)
        try:
            checked_mode, shots, _ = g._validate_trajectory(trajectory, requested_mode=mode)
        except g.RewardInfrastructureError as e:
            return {"raises": str(e)}
        return {"mode": checked_mode, "shots": len(shots)}


def main():
    """``reel_oracle.py <REEL> <out.json>`` scores every case; ``... <out.json> <trajectory.json> <mode>`` checks one
    trajectory."""
    reel, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    sys.path[:0] = [str(reel), str(reel / "tools")]
    from verl_recipe.storymem_memory_policy_rl import gemini_reward as g

    if len(sys.argv) == 5:
        out.write_text(json.dumps(_check(sys.argv[3], sys.argv[4], g)))
        return
    every = cases.cases() | cases.window_cases()
    results = {name: _run(copy.deepcopy(case), scores, g) for name, (case, scores) in every.items()}
    out.write_text(json.dumps(results))


if __name__ == "__main__":
    main()
