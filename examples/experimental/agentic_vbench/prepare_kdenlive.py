"""Stage AgenticVBench Pro's Kdenlive task as a Harbor task dir and a one-row Miles dataset."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from kdenlive_template import RESOURCES, TASK_ID, TASK_REL_DIR
from prepare import UPSTREAM_COMMIT, verify_upstream_commit

AGENT_NAME = "kdenlive-desktop"


def stage(upstream_repo: Path, tasks_dir: Path, data_path: Path) -> Path:
    """Only the instruction is staged: the materials and the answer key live in the two templates."""
    solve = upstream_repo / TASK_REL_DIR / "steps" / "solve"
    task_dir = tasks_dir / TASK_ID
    shutil.rmtree(task_dir, ignore_errors=True)
    for sub in ("environment", "tests"):
        (task_dir / sub).mkdir(parents=True)
    shutil.copy2(solve / "instruction.md", task_dir / "instruction.md")
    cpus, memory_mb = RESOURCES["policy"]
    (task_dir / "task.toml").write_text(
        'version = "1.0"\n\n'
        f'[metadata]\nfamily = "pro"\nupstream_commit = "{UPSTREAM_COMMIT}"\n\n'
        f"[environment]\ncpus = {cpus}\nmemory_mb = {memory_mb}\nstorage_mb = 20480\n"
        'network_mode = "no-network"\nworkdir = "/workspace"\n\n'
        "[agent]\ntimeout_sec = 3900.0\n\n[verifier]\ntimeout_sec = 1800.0\n"
    )
    (task_dir / "environment" / "Dockerfile").write_text("FROM ubuntu:24.04\nWORKDIR /workspace\n")
    (task_dir / "tests" / "test.sh").write_text("#!/bin/bash\necho 'graded by kdenlive_verifier.py' >&2; exit 1\n")
    row = {
        "prompt": (solve / "instruction.md").read_text(encoding="utf-8"),
        "metadata": {"instance_id": TASK_ID, "family": "pro", "agent_name": AGENT_NAME},
    }
    data_path.parent.mkdir(parents=True, exist_ok=True)
    data_path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    return task_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-repo", type=Path, required=True)
    parser.add_argument("--tasks-dir", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    args = parser.parse_args()
    verify_upstream_commit(args.upstream_repo)
    print(stage(args.upstream_repo, args.tasks_dir, args.data_path))
