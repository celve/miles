"""One small trajectory format for failure-driven generation, and converters from the rollout records we have.

Convert (writes one `Trajectory` per line and prints counts):
    python -m examples.experimental.cua_synth.strategies.trajectory --format mobilegym-eval \
        --catalog catalog.jsonl --out trajectories.jsonl train-i29.jsonl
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


def load_catalog(path: str | Path | None) -> dict[str, CatalogEntry]:
    if path is None:
        return {}
    rows = [CatalogEntry.model_validate_json(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return {r.task_id: r for r in rows}


def load_trajectories(paths: Iterable[str | Path]) -> list[Trajectory]:
    out = []
    for path in paths:
        out += [Trajectory.model_validate_json(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return out


def _place(task_id: str, default_world: str, default_app: str | None, catalog: dict[str, CatalogEntry]) -> dict:
    entry = catalog.get(task_id)
    if entry is None:
        return {"world_id": default_world, "app": default_app}
    return {"world_id": entry.world_id, "app": entry.app or default_app, "instruction": entry.instruction}


def from_mobilegym_eval(row: dict, *, line: int, source: str, catalog: dict[str, CatalogEntry]) -> Trajectory:
    """A MobileGym evaluate.py result row (LIN-3739's eval JSONL); its world defaults to the task's suite (app)."""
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
        **_place(row["task_id"], row.get("suite") or row["task_id"].split(".")[0], row.get("suite"), catalog),
    )


def from_harbor_trial(row: dict, *, line: int, source: str, catalog: dict[str, CatalogEntry]) -> Trajectory:
    """A Harbor trial: native `result.json` or LIN-3676's `trials.jsonl` projection; its world defaults to the task.

    A trial with no rewards, or one stopped by anything but the agent itself, is infra; an agent timeout is a learner
    failure, as LIN-3676 counted them.
    """
    trial = row.get("trial_name") or row["trial"]
    task = row.get("task_name") or trial.split("__")[0]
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
        **_place(task, task, None, catalog),
    )


CONVERTERS: dict[str, Callable[..., Trajectory]] = {
    "mobilegym-eval": from_mobilegym_eval,
    "harbor-trials": from_harbor_trial,
}


def convert(fmt: str, paths: Iterable[str | Path], catalog: dict[str, CatalogEntry]) -> list[Trajectory]:
    converter = CONVERTERS[fmt]
    out = []
    for path in paths:
        path = Path(path)
        if path.suffix == ".json":
            row = json.loads(path.read_text())
            out.append(
                converter(row, line=0, source=f"{fmt}:{path.parent.parent.name}/{path.parent.name}", catalog=catalog)
            )
            continue
        for i, text in enumerate(path.read_text().splitlines()):
            if text.strip():
                out.append(
                    converter(
                        json.loads(text), line=i, source=f"{fmt}:{path.parent.name}/{path.stem}", catalog=catalog
                    )
                )
    return out


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--format", required=True, choices=sorted(CONVERTERS))
    p.add_argument("--catalog", help="JSONL of {task_id, world_id, instruction?, app?} from the substrate's adapter")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("inputs", nargs="+", help="JSONL files of rows, or Harbor result.json files")
    args = p.parse_args(argv)
    trajectories = convert(args.format, args.inputs, load_catalog(args.catalog))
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
    summary = {"trajectories": len(trajectories), "worlds": len({t.world_id for t in trajectories}), **counts}
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
