"""Record fixed evaluation slots separately from aborted Harbor attempts, with resume and lost-grader protection."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import replace
from pathlib import Path

from agent_function import _INFRA_EXCEPTIONS

_RETRYABLE = _INFRA_EXCEPTIONS | {
    "AgentSetupFailed",
    "CollectFailed",
    "KimiJudgeInfraError",
    "ModelCallFailed",
    "SandboxUnavailable",
    "ServerUnreachable",
    "TrialCreateFailed",
    "TrialOuterTimeout",
    "TrialRunError",
    "VerifierMissing",
    "LostGrader:judge_crash",
    "LostGrader:judge_missing_reward",
    "LostGrader:premature_judge_timeout",
}
_LOST_GRADER_POLICY_FAILURES = frozenset({"judge_crash", "judge_missing_reward"})
_JUDGE_BUDGET_S = 1800


def is_lost_grader_grade(grade: dict | None) -> str | None:
    """Return a LostGrader:* reason if isolated_grade.json indicates an infrastructure grader failure."""
    if grade is None:
        return None
    pf = grade.get("policy_failure")
    if pf in _LOST_GRADER_POLICY_FAILURES:
        return f"LostGrader:{pf}"
    if pf == "judge_timeout" and float(grade.get("verifier_sec") or 0.0) < _JUDGE_BUDGET_S:
        return "LostGrader:premature_judge_timeout"
    return None


def _read_grade(trial_dir: str | None) -> dict | None:
    if not trial_dir:
        return None
    grade_file = Path(trial_dir) / "verifier" / "isolated_grade.json"
    if not grade_file.is_file():
        return None
    try:
        return json.loads(grade_file.read_text(encoding="utf-8"))
    except Exception:
        return None


def _lost_grader_reason(trial_dir: str | None) -> str | None:
    return is_lost_grader_grade(_read_grade(trial_dir))


def _has_bridge_infra_errors(trial_dir: str | None) -> bool:
    """True when session_bridge.json recorded infra errors (e.g. Whisper 502 timeouts before AgentTimeoutError)."""
    if not trial_dir:
        return False
    report_file = Path(trial_dir) / "agent" / "session_bridge.json"
    if not report_file.is_file():
        return False
    try:
        report = json.loads(report_file.read_text(encoding="utf-8"))
    except Exception:
        return False
    return bool((report.get("session_bridge") or {}).get("infra_errors"))


def _is_verified_slot_row(row: dict) -> bool:
    if row.get("aborted"):
        return False
    trial_dir = row.get("trial_dir")
    if trial_dir and (_lost_grader_reason(trial_dir) is not None or _has_bridge_infra_errors(trial_dir)):
        return False
    return row.get("reward") is not None


def _existing_attempts(directory: Path, task: str, seed: int) -> list[tuple[int, dict]]:
    found: list[tuple[int, dict]] = []
    prefix = f"{task}-{seed}-"
    for path in directory.glob(f"{prefix}*.json"):
        suffix = path.stem[len(prefix) :]
        if suffix.isdigit():
            try:
                found.append((int(suffix), json.loads(path.read_text(encoding="utf-8"))))
            except Exception:
                continue
    found.sort(key=lambda item: item[0])
    return found


def _save_verified_sample(path: Path, sample) -> None:
    import torch

    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".slot_", suffix=".pt")
    try:
        with os.fdopen(fd, "wb") as fh:
            torch.save(sample, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _load_verified_sample(path: Path):
    if not path.is_file():
        return None
    import torch

    return torch.load(path, weights_only=False)


async def generate(input):
    # Load the GPU-dependent generator only on rollout workers.
    from miles.rollout.generate_hub.agentic_tool_call import generate as generate_episode
    from miles.utils.types import Sample

    return await run_slot(input, generate_episode, Sample.Status.ABORTED)


async def run_slot(request, generate_episode, aborted_status):
    from miles.rollout.base_types import GenerateFnOutput

    task = request.sample.metadata["instance_id"]
    seed = request.sampling_params["sampling_seed"]
    directory = Path(request.args.dump_details) / "slots"
    directory.mkdir(parents=True, exist_ok=True)

    existing = _existing_attempts(directory, task, seed)
    cache_path = directory / f"{task}-{seed}-verified.pt"
    if existing and _is_verified_slot_row(existing[-1][1]):
        cached = _load_verified_sample(cache_path)
        if cached is None:
            raise RuntimeError(
                f"Verified slot exists for {task} seed {seed} (attempt {existing[-1][0]}) "
                f"but verified sample cache {cache_path} is missing; refusing to reroll"
            )
        return GenerateFnOutput(samples=[cached])

    start_attempt = (existing[-1][0] + 1) if existing else 0
    status = "Unknown"
    for attempt in range(start_attempt, start_attempt + 3):
        result = await generate_episode(request)
        # A rewritten history splits an episode into samples that share its verdict; the longest holds its end.
        sample = max(result.samples, key=lambda part: len(part.tokens))
        metadata = sample.metadata
        aborted = sample.status == aborted_status
        status = metadata["exit_status"]
        trial_dir = metadata.get("trial_dir")
        if not aborted and (lost := _lost_grader_reason(trial_dir)) is not None:
            aborted = True
            status = lost
        if not aborted and _has_bridge_infra_errors(trial_dir):
            aborted = True
            status = "ModelServiceError"
        row = {
            "task": task,
            "seed": seed,
            "attempt": attempt,
            "exit_status": status,
            "aborted": aborted,
            "reward": None if aborted else metadata["reward"],
            "trial_dir": trial_dir,
            "session_id": metadata.get("session_id"),
            "samples": len(result.samples),
        }
        with (directory / f"{task}-{seed}-{attempt}.json").open("x") as out:
            json.dump(row, out, allow_nan=False)
        if not aborted:
            _save_verified_sample(cache_path, sample)
            return replace(result, samples=[sample])
        if status not in _RETRYABLE:
            raise RuntimeError(f"Non-infrastructure abort for {task} seed {seed}: {status}")
    raise RuntimeError(f"Retries exhausted for {task} seed {seed}: {status}")


def _add_arguments(parser):
    from miles.rollout.generate_hub.agentic_tool_call import generate as generate_episode

    generate_episode.add_arguments(parser)


generate.add_arguments = _add_arguments
generate.reads_sample_agent_fields = True
