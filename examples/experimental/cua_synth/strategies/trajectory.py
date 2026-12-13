"""One small trajectory format for failure-driven generation, and converters from the rollout records we have.

Convert (writes one `Trajectory` per line and prints counts):
    python -m examples.experimental.cua_synth.strategies.trajectory --format mobilegym-eval \
        --catalog adapters/browser_page_tasks.jsonl --out trajectories.jsonl train-i29.jsonl

Only rows whose task id the catalog (the adapter's train-task map) holds are converted, so benchmark held-out tasks
never become trajectories.
"""

import argparse
import json
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

_EPS = 1e-6
LEARNER_EXCEPTIONS = (None, "AgentTimeoutError", "NonZeroAgentExitCodeError")


class Step(BaseModel):
    action: str
    observation: str | None = None


class OutcomeCheck(BaseModel):
    """One sub-goal the task's own verifier checked, in the verifier's order."""

    name: str
    passed: bool
    expected: Any = None
    actual: Any = None


class Trajectory(BaseModel):
    """A learner's attempt at one task; `infra_error` set means it says nothing about the learner."""

    version: int = 1
    id: str
    source: str
    world_id: str
    task_id: str
    instruction: str | None = None
    app: str | None = None
    success: bool
    reward: float | None = None
    checks: list[OutcomeCheck] = Field(default_factory=list)
    steps: list[Step] = Field(default_factory=list)
    stop_reason: str | None = None
    infra_error: str | None = None


class CatalogEntry(BaseModel):
    """Maps a source's task id to the adapter's world id, and the task's instruction when the source omits it."""

    task_id: str
    world_id: str
    instruction: str | None = None
    app: str | None = None


def load_catalog(path: str | Path) -> dict[str, CatalogEntry]:
    """The adapter's train-task map; a source row whose task id it lacks is never converted."""
    rows = [CatalogEntry.model_validate_json(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return {r.task_id: r for r in rows}


def load_trajectories(paths: Iterable[str | Path]) -> list[Trajectory]:
    out = []
    for path in paths:
        out += [Trajectory.model_validate_json(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return out


def _place(entry: CatalogEntry, default_app: str | None = None) -> dict:
    return {"world_id": entry.world_id, "app": entry.app or default_app, "instruction": entry.instruction}


def from_mobilegym_eval(row: dict, *, line: int, source: str, entry: CatalogEntry) -> Trajectory:
    """A MobileGym evaluate.py result row (LIN-3739's eval JSONL)."""
    report = row.get("report") or {}
    checks = [
        OutcomeCheck(name=c["field"], passed=bool(c["passed"]), expected=c.get("expected"), actual=c.get("actual"))
        for c in report.get("goal_checks") or []
    ]
    infra = row.get("aborted") or report.get("error") or (None if report else "no_report")
    return Trajectory(
        id=f"{source}:{line}:{row['task_id']}",
        source=source,
        task_id=row["task_id"],
        success=bool(row.get("is_correct")),
        reward=row.get("reward"),
        checks=checks,
        stop_reason=row.get("stop_reason"),
        infra_error=infra,
        **_place(entry, row.get("suite")),
    )


def from_harbor_trial(row: dict, *, line: int, source: str, entry: CatalogEntry) -> Trajectory:
    """A Harbor trial: native `result.json` or LIN-3676's `trials.jsonl` projection.

    A trial with no rewards, or one stopped by anything but the agent itself, is infra; an agent timeout is a learner
    failure, as LIN-3676 counted them.
    """
    trial = _harbor_trial(row)
    task = _harbor_task(row)
    rewards = row.get("rewards") or (row.get("verifier_result") or {}).get("rewards") or {}
    exc = row.get("exception_type") or (row.get("exception_info") or {}).get("exception_type")
    total = rewards.get("reward")
    checks = [OutcomeCheck(name=k, passed=v >= 1 - _EPS, actual=v) for k, v in rewards.items() if k != "reward"]
    return Trajectory(
        id=f"{source}:{line}:{trial}",
        source=source,
        task_id=task,
        success=total is not None and total >= 1 - _EPS,
        reward=total,
        checks=checks,
        stop_reason=exc,
        infra_error=None if total is not None and exc in LEARNER_EXCEPTIONS else (exc or "no_rewards"),
        **_place(entry),
    )


def _harbor_trial(row: dict) -> str:
    return row.get("trial_name") or row["trial"]


def _harbor_task(row: dict) -> str:
    return row.get("task_name") or _harbor_trial(row).split("__")[0]


CONVERTERS: dict[str, tuple[Callable[[dict], str], Callable[..., Trajectory]]] = {
    "mobilegym-eval": (lambda row: row["task_id"], from_mobilegym_eval),
    "harbor-trials": (_harbor_task, from_harbor_trial),
}


def convert(fmt: str, paths: Iterable[str | Path], catalog: dict[str, CatalogEntry]) -> tuple[list[Trajectory], int]:
    """Trajectories for rows whose task the catalog holds, and how many rows it did not (never converted)."""
    task_of, converter = CONVERTERS[fmt]
    out, skipped = [], 0
    for path in map(Path, paths):
        if path.suffix == ".json":
            rows = [(0, json.loads(path.read_text()), f"{fmt}:{path.parent.parent.name}/{path.parent.name}")]
        else:
            lines = path.read_text().splitlines()
            rows = [
                (i, json.loads(t), f"{fmt}:{path.parent.name}/{path.stem}") for i, t in enumerate(lines) if t.strip()
            ]
        for line, row, source in rows:
            entry = catalog.get(task_of(row))
            if entry is None:
                skipped += 1
            else:
                out.append(converter(row, line=line, source=source, entry=entry))
    return out, skipped


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--format", required=True, choices=sorted(CONVERTERS))
    p.add_argument(
        "--catalog",
        required=True,
        help="the adapter's train-task map: JSONL of {task_id, world_id, instruction?, app?}",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("inputs", nargs="+", help="JSONL files of rows, or Harbor result.json files")
    args = p.parse_args(argv)
    trajectories, uncatalogued = convert(args.format, args.inputs, load_catalog(args.catalog))
    with args.out.open("x") as f:
        for t in trajectories:
            f.write(t.model_dump_json() + "\n")
    counts = Counter(
        (
            "infra"
            if t.infra_error
            else "success" if t.success else "failure_with_progress" if any(c.passed for c in t.checks) else "failure"
        )
        for t in trajectories
    )
    summary = {
        "trajectories": len(trajectories),
        "uncatalogued": uncatalogued,
        "worlds": len({t.world_id for t in trajectories}),
        **counts,
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
