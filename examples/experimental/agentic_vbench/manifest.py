"""Pinned AgenticVBench v1 task manifest, media SHA256s, and source-disjoint splits."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
MEDIA_PINS_PATH = HERE / "media_pins.json"

UPSTREAM_REPO = "PhiloLabs/agentic-vbench"
UPSTREAM_COMMIT = "e9519fb76bff77e5eba934355151448792ae0cd1"

SMOKE_6_TASKS: tuple[str, ...] = (
    "agentic-vbench-assembly-task1",
    "agentic-vbench-assembly-task10",
    "agentic-vbench-sequencing-task1",
    "agentic-vbench-sequencing-task2",
    "exp-color-shot-gobelins-task01",
    "exp-codec-restore-task01",
)

# The Claude Code integration pilot's two training tasks.
PILOT_2_TASKS: tuple[str, ...] = ("agentic-vbench-assembly-task1", "agentic-vbench-sequencing-task1")

# Pre-registered 12 training tasks (4 per family), each from a unique single-task source production.
GRPO_12_TRAIN_TASKS: tuple[str, ...] = (
    "agentic-vbench-assembly-task1",
    "agentic-vbench-assembly-task5",
    "agentic-vbench-assembly-task9",
    "agentic-vbench-assembly-task10",
    "agentic-vbench-sequencing-task1",
    "agentic-vbench-sequencing-task2",
    "agentic-vbench-sequencing-task3",
    "agentic-vbench-sequencing-task18",
    "exp-color-shot-gobelins-task01",
    "exp-declip-task01",
    "exp-content-cut-wsj-task01",
    "exp-swap-car-task01",
)

# Paired 18-task visual subset (6 per family, video-bearing tasks only) for the no-frames ablation.
NOFRAMES_18_TASKS: tuple[str, ...] = (
    "agentic-vbench-assembly-task1",
    "agentic-vbench-assembly-task5",
    "agentic-vbench-assembly-task9",
    "agentic-vbench-assembly-task10",
    "agentic-vbench-assembly-task11",
    "agentic-vbench-assembly-task13",
    "agentic-vbench-sequencing-task1",
    "agentic-vbench-sequencing-task2",
    "agentic-vbench-sequencing-task3",
    "agentic-vbench-sequencing-task12",
    "agentic-vbench-sequencing-task18",
    "agentic-vbench-sequencing-task23",
    "exp-color-shot-gobelins-task01",
    "exp-content-cut-wsj-task01",
    "exp-deblur-motion-f1-task01",
    "exp-glitch-dup-long-task01",
    "exp-sr-4x-shot-task01",
    "exp-swap-car-task01",
)


@dataclass(frozen=True)
class TaskPin:
    task_id: str
    family: str
    upstream_rel_dir: str
    hf_repo: str
    hf_revision: str
    hf_zip_path: str
    pinned_url: str
    zip_sha256: str
    zip_size_bytes: int
    has_golden_subdir: bool
    cpus: int
    memory_mb: int
    storage_mb: int
    agent_timeout_sec: float
    verifier_timeout_sec: float
    outputs: tuple[str, ...]
    source_meta: str
    source_group: str


def load_manifest(path: Path = MEDIA_PINS_PATH) -> tuple[TaskPin, ...]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("upstream_commit") != UPSTREAM_COMMIT:
        raise ValueError(f"Expected upstream commit {UPSTREAM_COMMIT}, got {raw.get('upstream_commit')!r}")
    return tuple(
        TaskPin(
            task_id=row["task_id"],
            family=row["family"],
            upstream_rel_dir=row["upstream_rel_dir"],
            hf_repo=row["hf_repo"],
            hf_revision=row["hf_revision"],
            hf_zip_path=row["hf_zip_path"],
            pinned_url=row["pinned_url"],
            zip_sha256=row["zip_sha256"],
            zip_size_bytes=int(row["zip_size_bytes"]),
            has_golden_subdir=bool(row["has_golden_subdir"]),
            cpus=int(row["cpus"]),
            memory_mb=int(row["memory_mb"]),
            storage_mb=int(row["storage_mb"]),
            agent_timeout_sec=float(row["agent_timeout_sec"]),
            verifier_timeout_sec=float(row["verifier_timeout_sec"]),
            outputs=tuple(row["outputs"]),
            source_meta=row["source_meta"],
            source_group=row["source_group"],
        )
        for row in raw["tasks"]
    )


def manifest_by_id(path: Path = MEDIA_PINS_PATH) -> dict[str, TaskPin]:
    return {t.task_id: t for t in load_manifest(path)}


def untouched_eval_tasks(
    train_ids: tuple[str, ...] = GRPO_12_TRAIN_TASKS,
    *,
    extra_excluded_groups: set[str] | None = None,
    path: Path = MEDIA_PINS_PATH,
) -> tuple[TaskPin, ...]:
    """Return all tasks whose ID and source production group are disjoint from ``train_ids``."""
    tasks = load_manifest(path)
    by_id = {t.task_id: t for t in tasks}
    missing = [tid for tid in train_ids if tid not in by_id]
    if missing:
        raise ValueError(f"Unknown train task ID(s): {missing}")
    train_set = set(train_ids)
    excluded_groups = {by_id[tid].source_group for tid in train_ids} | (extra_excluded_groups or set())
    return tuple(t for t in tasks if t.task_id not in train_set and t.source_group not in excluded_groups)
