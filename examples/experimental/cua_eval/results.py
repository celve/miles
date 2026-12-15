"""One per-attempt row for every upstream eval harness, converters into it, and a report over the rows.

    python results.py harbor JOB_DIR --benchmark terminal-bench --release 2.0 --mode terminal --thinking off > rows.jsonl
    python results.py osworld RESULT_DIR --benchmark osworld-verified --release <commit> --mode gui \
        --task-list evaluation_examples/test_nogdrive.json --model qwen3.8-27b --thinking off > rows.jsonl
    python results.py report rows.jsonl [more.jsonl ...]

A row is scored when the suite produced a verdict it counts itself: an agent timeout or a model-side length or
format error then flags a scored attempt, while an infra, setup or grader failure, or an attempt with no output, is
excluded and named. Only the final attempt each harness keeps on disk is read; retries it archived are not.
Another suite adds a converter that yields `Attempt`s; the report does not change.
"""

import argparse
import dataclasses
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

FAILURES = ("infra", "setup", "grader", "format", "length", "timeout", "missing")
EXCLUDING = {"infra", "setup", "grader", "missing"}


@dataclasses.dataclass
class Attempt:
    task_id: str
    benchmark: str
    release: str
    mode: str
    model: str
    thinking: str
    attempt: str
    success: bool | None
    score: float | None
    steps: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    wall_seconds: float | None = None
    failure: str | None = None
    failure_detail: str | None = None
    source: str | None = None

    def __post_init__(self):
        if self.failure is not None and self.failure not in FAILURES:
            raise ValueError(f"unknown failure {self.failure!r}")
        if (self.failure in EXCLUDING) != (self.success is None):
            raise ValueError(f"{self.task_id}: an attempt has a verdict exactly when it is not excluded")

    @property
    def excluded(self) -> bool:
        return self.failure in EXCLUDING


# ---- Harbor ----

# Model-side causes Harbor still grades (its error policy keeps their reward valid).
_HARBOR_SCORED_FLAGS = {
    "AgentTimeoutError": "timeout",
    "ContextLengthExceededError": "length",
    "ContextWindowExceededError": "length",
    "OutputLengthExceededError": "length",
    "OutputTokenExceededError": "length",
    "MaxSeqLenExceededError": "length",
    "SingleTurnMaxSeqLenExceededError": "length",
}
_HARBOR_SETUP_FAILURES = {"AgentSetupTimeoutError"}
_HARBOR_GRADER_FAILURES = {
    "VerifierTimeoutError",
    "VerifierOutputParseError",
    "RewardFileNotFoundError",
    "RewardFileEmptyError",
    "AddTestsDirError",
    "DownloadVerifierDirError",
}


def _seconds(start: str | None, end: str | None) -> float | None:
    if not start or not end:
        return None
    return round((datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds(), 1)


def harbor_attempt(
    trial: dict, *, model: str, benchmark: str, release: str, mode: str, thinking: str, source: str
) -> Attempt:
    rewards = (trial.get("verifier_result") or {}).get("rewards") or {}
    reward = rewards.get("reward")
    exception = trial.get("exception_info") or {}
    exception_type = exception.get("exception_type")
    detail = f"{exception_type}: {exception.get('exception_message', '')[:300]}" if exception_type else None

    # Harbor's own `reward_valid` decides whether a reward counts, as its job stats do.
    if reward is not None and trial.get("reward_valid", True):
        failure = _HARBOR_SCORED_FLAGS.get(exception_type)
    else:
        reward = None
        if exception_type in _HARBOR_SETUP_FAILURES:
            failure = "setup"
        elif exception_type in _HARBOR_GRADER_FAILURES or not exception_type:
            failure, detail = "grader", detail or "no valid reward"
        else:
            failure = "infra"

    agent = trial.get("agent_result") or {}
    metadata = agent.get("metadata") or {}
    return Attempt(
        task_id=trial["task_name"],
        benchmark=benchmark,
        release=release,
        mode=mode,
        model=model,
        thinking=thinking,
        attempt=trial["trial_name"],
        success=None if reward is None else float(reward) >= 1.0,
        score=None if reward is None else float(reward),
        steps=agent.get("n_steps") or metadata.get("n_episodes"),
        input_tokens=agent.get("n_input_tokens"),
        output_tokens=agent.get("n_output_tokens"),
        wall_seconds=_seconds(trial.get("started_at"), trial.get("finished_at")),
        failure=failure,
        failure_detail=detail,
        source=source,
    )


def convert_harbor(job_dir: Path, **labels) -> list[Attempt]:
    job_result = job_dir / "result.json"
    if not job_result.exists():
        raise SystemExit(f"{job_result} is missing; not a Harbor job directory")
    n_total = json.loads(job_result.read_text())["n_total_trials"]
    (agent,) = json.loads((job_dir / "config.json").read_text())["agents"]
    model = agent["model_name"].split("/", 1)[-1]
    # A trial dir holds its result.json once finished and its config.json from the start; a regrade's .sources/ has neither.
    trial_dirs = sorted(p for p in job_dir.iterdir() if (p / "result.json").is_file() or (p / "config.json").is_file())
    if len(trial_dirs) > n_total:
        raise SystemExit(f"{job_dir} holds {len(trial_dirs)} trials but declares {n_total}")
    attempts = []
    for trial_dir in trial_dirs:
        result = trial_dir / "result.json"
        if result.exists():
            trial = json.loads(result.read_text())
            attempts.append(harbor_attempt(trial, model=model, source=str(trial_dir), **labels))
        else:
            task = trial_dir.name.split("__")[0]
            attempts.append(_missing(task, trial_dir.name, "trial left no result.json", model, labels))
    # A job interrupted before every trial started keeps no directory for the rest; its declared total still counts.
    attempts += [
        _missing("<not started>", f"not-started-{i}", f"job declared {n_total} trials", model, labels)
        for i in range(n_total - len(attempts))
    ]
    return attempts


def _missing(task_id: str, attempt: str, detail: str, model: str, labels: dict) -> Attempt:
    return Attempt(
        task_id=task_id,
        model=model,
        attempt=attempt,
        success=None,
        score=None,
        failure="missing",
        failure_detail=detail,
        **labels,
    )


# ---- OSWorld ----


def _osworld_time(stamp: str) -> datetime:
    # lib_run_single.py writes seconds in some runners and microseconds in others; %S%f would misread the former.
    return datetime.strptime(stamp, "%Y%m%d@%H%M%S%f" if len(stamp) > len("YYYYmmdd@HHMMSS") else "%Y%m%d@%H%M%S")


def _osworld_traj(traj: Path) -> tuple[int | None, float | None, str | None]:
    """Steps, first-to-last action seconds, and the last `Error` entry a runner appended."""
    if not traj.exists():
        return None, None, None
    steps, stamps, error = set(), [], None
    for line in traj.read_text().splitlines():
        record = json.loads(line)
        if "step_num" in record:
            steps.add(record["step_num"])
            stamps.append(_osworld_time(record["action_timestamp"]))
        if "Error" in record:
            error = record["Error"]
    # The trajectory records action times only, so this spans first to last action, not reset or grading.
    span = round((max(stamps) - min(stamps)).total_seconds(), 1) if stamps else None
    return len(steps), span, error


def osworld_attempt(task_dir: Path, task_id: str, *, model: str, **labels) -> Attempt:
    result, error = task_dir / "result.txt", task_dir / "error.json"
    steps, wall, traj_error = _osworld_traj(task_dir / "traj.jsonl")
    common = dict(task_id=task_id, model=model, attempt=task_id, steps=steps, wall_seconds=wall, source=str(task_dir))
    if result.exists():
        score = float(result.read_text().strip())
        return Attempt(success=score >= 1.0, score=score, **common, **labels)
    # lib_run_errors.py writes error.json; run_multienv_qwen.py only appends an Error entry to traj.jsonl.
    if error.exists() or traj_error:
        detail = json.loads(error.read_text()).get("error") if error.exists() else traj_error
        return Attempt(success=None, score=None, failure="infra", failure_detail=detail, **common, **labels)
    return Attempt(
        success=None, score=None, failure="missing", failure_detail="no result.txt or error.json", **common, **labels
    )


def convert_osworld(result_dir: Path, *, task_list: Path | None, model: str, **labels) -> list[Attempt]:
    """`result_dir` is `<result_dir>/<action_space>/<observation_type>/<model>` as OSWorld's runners write it."""
    if task_list is not None:
        tasks = [(d, i) for d, ids in json.loads(task_list.read_text()).items() for i in ids]
        extra = {(p.parent.name, p.name) for p in result_dir.glob("*/*") if p.is_dir()} - set(tasks)
        if extra:
            print(f"ignored {len(extra)} result dirs outside {task_list}: {sorted(extra)}", file=sys.stderr)
    else:
        tasks = sorted((p.parent.name, p.name) for p in result_dir.glob("*/*") if p.is_dir())
    if not tasks:
        raise SystemExit(f"no <domain>/<example_id> under {result_dir}")
    return [osworld_attempt(result_dir / d / i, f"{d}/{i}", model=model, **labels) for d, i in tasks]


# ---- Report ----


def report(rows: list[dict]) -> str:
    groups = defaultdict(list)
    for row in rows:
        attempt = Attempt(**row)
        groups[(attempt.benchmark, attempt.release, attempt.mode, attempt.model, attempt.thinking)].append(attempt)

    lines = [
        "| benchmark | release | mode | model | thinking | denominator | scored | excluded | success / scored"
        " | success / denominator | mean score | timeouts | length | format |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    exclusions = []
    for key, attempts in sorted(groups.items()):
        scored = [a for a in attempts if not a.excluded]
        wins = sum(a.success for a in scored)
        # Partial credit is optional per suite, so the mean covers the scored rows that carry a native score.
        scores = [a.score for a in scored if a.score is not None]
        cells = [
            *key,
            len(attempts),
            len(scored),
            len(attempts) - len(scored),
            f"{wins}/{len(scored)} = {wins / len(scored):.3f}" if scored else "-",
            f"{wins / len(attempts):.3f}",
            f"{sum(scores) / len(scores):.3f} ({len(scores)})" if scores else "-",
            *(sum(a.failure == flag for a in scored) for flag in ("timeout", "length", "format")),
        ]
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
        exclusions += [
            f"- {' / '.join(key)}: `{a.task_id}` ({a.attempt}): {a.failure}: {a.failure_detail}"
            for a in attempts
            if a.excluded
        ]
    lines += ["", "Excluded attempts:" if exclusions else "Excluded attempts: none", *exclusions]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("harbor", "osworld"):
        p = sub.add_parser(name)
        p.add_argument("path", type=Path)
        p.add_argument("--benchmark", required=True)
        p.add_argument("--release", required=True)
        p.add_argument("--mode", required=True, help="tools enabled, e.g. gui, gui+terminal, gui+mcp, terminal")
        p.add_argument("--thinking", choices=["off", "on"], required=True)
    sub.choices["osworld"].add_argument("--model", required=True)
    sub.choices["osworld"].add_argument(
        "--task-list", type=Path, help="test_*.json meta; tasks without output count as missing"
    )
    p = sub.add_parser("report")
    p.add_argument("rows", type=Path, nargs="+")
    args = parser.parse_args()

    if args.command == "report":
        rows = [json.loads(line) for path in args.rows for line in path.read_text().splitlines() if line.strip()]
        sys.stdout.write(report(rows))
        return
    labels = dict(benchmark=args.benchmark, release=args.release, mode=args.mode, thinking=args.thinking)
    if args.command == "harbor":
        attempts = convert_harbor(args.path, **labels)
    else:
        attempts = convert_osworld(args.path, task_list=args.task_list, model=args.model, **labels)
    for attempt in attempts:
        sys.stdout.write(json.dumps(dataclasses.asdict(attempt)) + "\n")


if __name__ == "__main__":
    main()
