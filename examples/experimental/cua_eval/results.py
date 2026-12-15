"""One per-attempt row for every upstream eval harness, converters into it, and a report over the rows.

    python results.py harbor JOB_DIR --benchmark terminal-bench --release 2.0 --mode terminal --thinking off > rows.jsonl
    python results.py osworld RESULT_DIR --benchmark osworld-verified --release <commit> --mode gui \
        --task-list evaluation_examples/test_nogdrive.json --model qwen3.8-27b --thinking off > rows.jsonl
    python results.py report rows.jsonl [more.jsonl ...]

A row is scored when the suite produced a verdict; an agent timeout or a model-side length or format error is
scored as a failure, while an infra, setup or grader failure, or an attempt with no output, is excluded and named.
Another suite adds a converter that yields `Attempt`s; the report does not change.
"""

import argparse
import dataclasses
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

FAILURES = ("infra", "setup", "grader", "format", "timeout", "missing")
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
        if self.failure in EXCLUDING and self.success is not None:
            raise ValueError(f"{self.task_id}: an excluded attempt has no verdict")

    @property
    def excluded(self) -> bool:
        return self.failure in EXCLUDING


# ---- Harbor ----

_HARBOR_SCORED_FAILURES = {
    "AgentTimeoutError": "timeout",
    "ContextLengthExceededError": "format",
    "OutputLengthExceededError": "format",
    "MaxSeqLenExceededError": "format",
    "SingleTurnMaxSeqLenExceededError": "format",
}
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


def harbor_attempt(trial: dict, *, benchmark: str, release: str, mode: str, thinking: str, source: str) -> Attempt:
    rewards = (trial.get("verifier_result") or {}).get("rewards") or {}
    reward = rewards.get("reward")
    exception = trial.get("exception_info") or {}
    exception_type = exception.get("exception_type")
    detail = f"{exception_type}: {exception.get('exception_message', '')[:300]}" if exception_type else None

    if reward is not None:
        # A verdict stands even when the agent raised first; Harbor grades after an agent timeout.
        failure = _HARBOR_SCORED_FAILURES.get(exception_type) if exception_type else None
    elif exception_type in _HARBOR_SCORED_FAILURES:
        failure, reward = _HARBOR_SCORED_FAILURES[exception_type], 0.0
    elif exception_type in _HARBOR_GRADER_FAILURES or not exception_type:
        failure, detail = "grader", detail or "no reward"
    elif exception_type == "AgentSetupTimeoutError":
        failure = "setup"
    else:
        failure = "infra"

    agent = trial.get("agent_result") or {}
    metadata = agent.get("metadata") or {}
    return Attempt(
        task_id=trial["task_name"],
        benchmark=benchmark,
        release=release,
        mode=mode,
        model=((trial.get("agent_info") or {}).get("model_info") or {}).get("name") or "",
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
    trials = sorted(p for p in job_dir.glob("*/result.json"))
    if not trials:
        raise SystemExit(f"no <trial>/result.json under {job_dir}")
    return [harbor_attempt(json.loads(p.read_text()), source=str(p.parent), **labels) for p in trials]


# ---- OSWorld ----


def _osworld_steps(traj: Path) -> tuple[int | None, float | None]:
    if not traj.exists():
        return None, None
    steps, stamps = set(), []
    for line in traj.read_text().splitlines():
        record = json.loads(line)
        if "step_num" in record:
            steps.add(record["step_num"])
            stamps.append(datetime.strptime(record["action_timestamp"], "%Y%m%d@%H%M%S%f"))
    # The trajectory records action times only, so this spans first to last action, not reset or grading.
    span = round((max(stamps) - min(stamps)).total_seconds(), 1) if stamps else None
    return len(steps), span


def osworld_attempt(task_dir: Path, task_id: str, *, model: str, **labels) -> Attempt:
    result, error = task_dir / "result.txt", task_dir / "error.json"
    steps, wall = _osworld_steps(task_dir / "traj.jsonl")
    common = dict(task_id=task_id, model=model, attempt=task_id, steps=steps, wall_seconds=wall, source=str(task_dir))
    if result.exists():
        score = float(result.read_text().strip())
        return Attempt(success=score >= 1.0, score=score, **common, **labels)
    if error.exists():
        detail = json.loads(error.read_text()).get("error")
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
        "| benchmark | release | mode | model | thinking | denominator | scored | excluded | success / scored | success / denominator | mean score | timeouts | format |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    exclusions = []
    for key, attempts in sorted(groups.items()):
        scored = [a for a in attempts if not a.excluded]
        wins = sum(bool(a.success) for a in scored)
        cells = [
            *key,
            len(attempts),
            len(scored),
            len(attempts) - len(scored),
            f"{wins}/{len(scored)} = {wins / len(scored):.3f}" if scored else "-",
            f"{wins / len(attempts):.3f}",
            f"{sum(a.score for a in scored) / len(scored):.3f}" if scored else "-",
            sum(a.failure == "timeout" for a in scored),
            sum(a.failure == "format" for a in scored),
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
