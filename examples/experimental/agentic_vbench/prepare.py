"""Pin, cache, and stage AgenticVBench v1 tasks for isolated Miles Harbor runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Iterable

from manifest import (
    GRPO_12_TRAIN_TASKS,
    NOFRAMES_18_TASKS,
    PILOT_2_TASKS,
    SMOKE_6_TASKS,
    UPSTREAM_COMMIT,
    TaskPin,
    load_manifest,
    untouched_eval_tasks,
)

AGENT_NAME = "agentic-vbench"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_upstream_commit(upstream_repo: Path) -> None:
    proc = subprocess.run(
        ["git", "-C", str(upstream_repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    head = proc.stdout.strip()
    if head != UPSTREAM_COMMIT:
        raise RuntimeError(
            f"{upstream_repo} is at {head}, expected pinned commit {UPSTREAM_COMMIT}; "
            f"run `git -C {upstream_repo} checkout {UPSTREAM_COMMIT}` first"
        )


def download_and_verify_zip(pin: TaskPin, zips_dir: Path) -> Path:
    zips_dir.mkdir(parents=True, exist_ok=True)
    dest = zips_dir / f"{pin.task_id}.zip"
    if dest.is_file() and _sha256_file(dest) == pin.zip_sha256:
        return dest
    tmp = dest.with_suffix(".zip.part")
    req = urllib.request.Request(pin.pinned_url, headers={"User-Agent": "miles-agentic-vbench/1.0"})
    if hf_token := os.getenv("HF_TOKEN", "").strip():
        req.add_header("Authorization", f"Bearer {hf_token}")
    with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    got = _sha256_file(tmp)
    if got != pin.zip_sha256:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"SHA256 mismatch for {pin.task_id}: expected {pin.zip_sha256}, got {got}")
    tmp.replace(dest)
    return dest


def _safe_extract_member(zf: zipfile.ZipFile, member: zipfile.ZipInfo, dest_root: Path, rel_path: str) -> None:
    if not rel_path or rel_path.endswith("/"):
        return
    target = (dest_root / rel_path).resolve()
    if not str(target).startswith(str(dest_root.resolve()) + os.sep):
        raise ValueError(f"Unsafe zip member path {member.filename!r}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with zf.open(member, "r") as src, target.open("wb") as dst:
        shutil.copyfileobj(src, dst)


def unpack_task_media(pin: TaskPin, zip_path: Path, cache_dir: Path) -> tuple[Path, Path | None, Path]:
    """Split a pinned task zip into policy-visible materials/ (+ deterministic tar) and Repair-only golden/."""
    materials_dir = cache_dir / "materials" / pin.task_id
    golden_dir = (cache_dir / "golden" / pin.task_id) if pin.has_golden_subdir else None
    tar_path = cache_dir / "materials_tar" / f"{pin.task_id}.tar"
    marker = cache_dir / "unpacked_markers" / f"{pin.task_id}.sha256"

    if (
        marker.is_file()
        and marker.read_text(encoding="utf-8").strip() == pin.zip_sha256
        and materials_dir.is_dir()
        and tar_path.is_file()
        and (golden_dir is None or golden_dir.is_dir())
    ):
        return materials_dir, golden_dir, tar_path

    if materials_dir.exists():
        shutil.rmtree(materials_dir)
    materials_dir.mkdir(parents=True, exist_ok=True)
    if golden_dir is not None:
        if golden_dir.exists():
            shutil.rmtree(golden_dir)
        golden_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in sorted(zf.infolist(), key=lambda i: i.filename):
            name = info.filename.lstrip("/")
            if name.startswith("__MACOSX/") or Path(name).name == ".DS_Store":
                continue
            if pin.has_golden_subdir:
                if name.startswith("input/"):
                    _safe_extract_member(zf, info, materials_dir, name.removeprefix("input/"))
                elif name.startswith("golden/") and golden_dir is not None:
                    _safe_extract_member(zf, info, golden_dir, name.removeprefix("golden/"))
            else:
                _safe_extract_member(zf, info, materials_dir, name)

    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = tar_path.with_suffix(".tar.part")
    with tarfile.open(tmp_tar, "w") as tf:
        for file_path in sorted(p for p in materials_dir.rglob("*") if p.is_file()):
            tf.add(file_path, arcname=file_path.relative_to(materials_dir).as_posix())
    tmp_tar.replace(tar_path)

    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(pin.zip_sha256 + "\n", encoding="utf-8")
    return materials_dir, golden_dir, tar_path


def rewrite_offline_test_sh(upstream_test_sh: str) -> str:
    """Keep upstream's judge.py invocation and local arg setup while removing runtime curl/pip fetches."""
    m = re.search(r"(python3 /tests/judge\.py[\s\S]+)$", upstream_test_sh)
    if not m:
        raise ValueError("Cannot locate `python3 /tests/judge.py` command in upstream test.sh")
    judge_cmd = m.group(1).strip()
    extra_setup = ""
    if "WIN_ARG" in judge_cmd:
        extra_setup = (
            "WIN_ARG=()\n"
            "if [ -f /tests/gt_window.json ]; then\n"
            "    WIN_ARG=(--gt-window-json /tests/gt_window.json)\n"
            "fi\n\n"
        )
    return (
        "#!/bin/bash\n"
        "set -euo pipefail\n\n"
        "mkdir -p /logs/verifier /logs/artifacts\n"
        "if [ -d /workspace/output ]; then\n"
        "    cp -a /workspace/output/. /logs/artifacts/ 2>/dev/null || true\n"
        "fi\n\n"
        f"{extra_setup}"
        f"{judge_cmd}\n"
    )


def _render_task_toml(pin: TaskPin) -> str:
    return (
        'version = "1.0"\n\n'
        "[metadata]\n"
        f'family = "{pin.family}"\n'
        f'source_group = "{pin.source_group}"\n'
        f'upstream_commit = "{UPSTREAM_COMMIT}"\n'
        f'zip_sha256 = "{pin.zip_sha256}"\n\n'
        "[environment]\n"
        "build_timeout_sec = 600.0\n"
        f"cpus = {pin.cpus}\n"
        f"memory_mb = {pin.memory_mb}\n"
        f"storage_mb = {pin.storage_mb}\n"
        'network_mode = "no-network"\n\n'
        "[agent]\n"
        f"timeout_sec = {pin.agent_timeout_sec}\n\n"
        "[verifier]\n"
        f"timeout_sec = {pin.verifier_timeout_sec}\n"
    )


def stage_harbor_task(pin: TaskPin, upstream_repo: Path, tasks_dir: Path) -> Path:
    src_solve = upstream_repo / pin.upstream_rel_dir / "steps" / "solve"
    if not src_solve.is_dir():
        raise FileNotFoundError(f"Missing upstream task dir {src_solve}")

    dst = tasks_dir / pin.task_id
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "environment").mkdir(parents=True, exist_ok=True)
    (dst / "tests").mkdir(parents=True, exist_ok=True)
    (dst / "solution").mkdir(parents=True, exist_ok=True)

    (dst / "task.toml").write_text(_render_task_toml(pin), encoding="utf-8")
    shutil.copy2(src_solve / "instruction.md", dst / "instruction.md")
    shutil.copy2(src_solve / "tests" / "judge.py", dst / "tests" / "judge.py")
    offline_test = rewrite_offline_test_sh((src_solve / "tests" / "test.sh").read_text(encoding="utf-8"))
    test_sh_path = dst / "tests" / "test.sh"
    test_sh_path.write_text(offline_test, encoding="utf-8")
    test_sh_path.chmod(0o755)
    shutil.copy2(src_solve / "solution" / "solve.sh", dst / "solution" / "solve.sh")
    (dst / "solution" / "solve.sh").chmod(0o755)
    (dst / "environment" / "Dockerfile").write_text(
        "FROM mirror.gcr.io/library/python:3.12-slim\nWORKDIR /workspace\n",
        encoding="utf-8",
    )
    return dst


_REPURPOSE_OLD_ENV_LINE = (
    '- The container has `ffmpeg`, `python3`, and a pre-cached Whisper "base" model. Internet is available for `pip install`.'
)
_REPURPOSE_OFFLINE_ENV_LINE = (
    "- The container has `ffmpeg`, `python3`, `librosa`, `cv2`, `PIL`, offline Piper TTS "
    "(`/opt/vbench/voices/en_US-lessac-medium.onnx`), and the fast built-in GPU speech-to-text CLI `transcribe FILE`. "
    "The container has no internet access; do not run `pip install`."
)


def load_repurpose_pins(path: Path | None = None) -> list[dict]:
    pins_path = path or (Path(__file__).resolve().parent / "repurpose_pins.json")
    raw = json.loads(pins_path.read_text(encoding="utf-8"))
    if raw.get("upstream_commit") != UPSTREAM_COMMIT:
        raise ValueError(f"Expected upstream commit {UPSTREAM_COMMIT}, got {raw.get('upstream_commit')!r}")
    return list(raw["tasks"])


def rewrite_repurpose_instruction(text: str) -> str:
    return text.replace(_REPURPOSE_OLD_ENV_LINE, _REPURPOSE_OFFLINE_ENV_LINE)


def stage_repurpose_task(pin: dict, upstream_repo: Path, tasks_dir: Path) -> Path:
    """Stage one Repurpose Harbor task with offline instructions and rubric/config/judge assets."""
    tid = str(pin["task_id"])
    src_task = upstream_repo / pin["upstream_rel_dir"]
    src_solve = src_task / "steps" / "solve"
    if not src_solve.is_dir():
        raise FileNotFoundError(f"Missing upstream repurpose dir {src_solve}")

    dst = tasks_dir / tid
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "environment").mkdir(parents=True, exist_ok=True)
    (dst / "tests").mkdir(parents=True, exist_ok=True)
    (dst / "solution").mkdir(parents=True, exist_ok=True)

    task_toml = (
        'version = "1.0"\n\n'
        "[metadata]\n"
        'family = "repurpose"\n'
        f'source_group = "{pin["source_group"]}"\n'
        f'upstream_commit = "{UPSTREAM_COMMIT}"\n'
        f'source_sha256 = "{pin["sha256"]}"\n\n'
        "[environment]\n"
        "build_timeout_sec = 600.0\n"
        "cpus = 4\n"
        "memory_mb = 8192\n"
        "storage_mb = 16384\n"
        'network_mode = "no-network"\n\n'
        "[agent]\n"
        "timeout_sec = 1800.0\n\n"
        "[verifier]\n"
        "timeout_sec = 1800.0\n"
    )
    (dst / "task.toml").write_text(task_toml, encoding="utf-8")
    instr = rewrite_repurpose_instruction((src_solve / "instruction.md").read_text(encoding="utf-8"))
    (dst / "instruction.md").write_text(instr, encoding="utf-8")
    for fname in ("judge.py", "rubric.json", "config.yaml", "test.sh"):
        shutil.copy2(src_solve / "tests" / fname, dst / "tests" / fname)
    (dst / "tests" / "test.sh").chmod(0o755)
    (dst / "environment" / "Dockerfile").write_text(
        "FROM mirror.gcr.io/library/python:3.12-slim\nWORKDIR /workspace\n",
        encoding="utf-8",
    )
    return dst


def write_jsonl(pins: Iterable[TaskPin], upstream_repo: Path, out_path: Path, agent_name: str = AGENT_NAME) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for pin in pins:
        instruction = (upstream_repo / pin.upstream_rel_dir / "steps" / "solve" / "instruction.md").read_text(
            encoding="utf-8"
        )
        rows.append(
            {
                "prompt": instruction,
                "metadata": {
                    "instance_id": pin.task_id,
                    "family": pin.family,
                    "agent_name": agent_name,
                    "source_group": pin.source_group,
                    "outputs": list(pin.outputs),
                },
            }
        )
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return len(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-repo", type=Path, required=True, help="Local clone of PhiloLabs/agentic-vbench")
    parser.add_argument("--cache-dir", type=Path, required=True, help="Local media/golden cache directory")
    parser.add_argument("--tasks-dir", type=Path, required=True, help="Flat Harbor tasks directory to write")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory to write Miles JSONL datasets")
    parser.add_argument("--subset", choices=("pilot2", "smoke6", "all64"), default="all64")
    parser.add_argument(
        "--agent-name", default=AGENT_NAME, help="pilot2 rows' agent: agentic-vbench, or claude-code for Claude Code."
    )
    parser.add_argument(
        "--skip-download", action="store_true", help="Stage Harbor tasks/JSONL without fetching HF zips"
    )
    args = parser.parse_args(argv)

    verify_upstream_commit(args.upstream_repo)
    all_pins = load_manifest()
    by_id = {p.task_id: p for p in all_pins}
    subsets = {"pilot2": PILOT_2_TASKS, "smoke6": SMOKE_6_TASKS}
    selected = tuple(by_id[tid] for tid in subsets[args.subset]) if args.subset in subsets else all_pins

    for idx, pin in enumerate(selected, 1):
        stage_harbor_task(pin, args.upstream_repo, args.tasks_dir)
        if not args.skip_download:
            zpath = download_and_verify_zip(pin, args.cache_dir / "zips")
            unpack_task_media(pin, zpath, args.cache_dir)
        print(f"[{idx}/{len(selected)}] staged {pin.task_id} ({pin.family})", flush=True)

    if args.subset == "pilot2":
        counts = {
            "pilot2.jsonl": write_jsonl(
                selected, args.upstream_repo, args.data_dir / "pilot2.jsonl", agent_name=args.agent_name
            )
        }
    else:
        counts = {
            "smoke6.jsonl": write_jsonl(
                [by_id[tid] for tid in SMOKE_6_TASKS], args.upstream_repo, args.data_dir / "smoke6.jsonl"
            ),
        }
    if args.subset == "all64":
        counts["eval64.jsonl"] = write_jsonl(all_pins, args.upstream_repo, args.data_dir / "eval64.jsonl")
        counts["noframes18.jsonl"] = write_jsonl(
            [by_id[tid] for tid in NOFRAMES_18_TASKS], args.upstream_repo, args.data_dir / "noframes18.jsonl"
        )
        counts["grpo12_train.jsonl"] = write_jsonl(
            [by_id[tid] for tid in GRPO_12_TRAIN_TASKS], args.upstream_repo, args.data_dir / "grpo12_train.jsonl"
        )
        counts["grpo_untouched_eval.jsonl"] = write_jsonl(
            untouched_eval_tasks(), args.upstream_repo, args.data_dir / "grpo_untouched_eval.jsonl"
        )
    print(json.dumps({"subset": args.subset, "tasks_staged": len(selected), "jsonl_counts": counts}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
