import hashlib
import tarfile
import zipfile
from pathlib import Path

import pytest
from manifest import (
    GRPO_12_TRAIN_TASKS,
    NOFRAMES_18_TASKS,
    SMOKE_6_TASKS,
    TaskPin,
    load_manifest,
    manifest_by_id,
    untouched_eval_tasks,
)
from prepare import rewrite_offline_test_sh, unpack_task_media


def test_manifest_counts_pins_and_flat_ids():
    tasks = load_manifest()
    assert len(tasks) == 64
    by_family = {}
    for t in tasks:
        by_family.setdefault(t.family, []).append(t)
        assert "/" not in t.task_id
        assert len(t.zip_sha256) == 64
        assert t.hf_revision in t.pinned_url
        assert "resolve/main/" not in t.pinned_url
        assert t.agent_timeout_sec >= 1800.0
        assert t.verifier_timeout_sec == 1800.0
    assert len(by_family["assembly"]) == 18
    assert len(by_family["sequencing"]) == 28
    assert len(by_family["repair"]) == 18


def test_smoke_noframes_and_source_disjoint_grpo_splits():
    by_id = manifest_by_id()
    assert len(SMOKE_6_TASKS) == 6
    assert all(tid in by_id for tid in SMOKE_6_TASKS)

    assert len(NOFRAMES_18_TASKS) == 18
    assert all(tid in by_id for tid in NOFRAMES_18_TASKS)
    for tid in NOFRAMES_18_TASKS:
        assert "enhanced.wav" not in by_id[tid].outputs

    assert len(GRPO_12_TRAIN_TASKS) == 12
    train_families = [by_id[tid].family for tid in GRPO_12_TRAIN_TASKS]
    assert train_families.count("assembly") == 4
    assert train_families.count("sequencing") == 4
    assert train_families.count("repair") == 4

    untouched = untouched_eval_tasks()
    train_set = set(GRPO_12_TRAIN_TASKS)
    train_groups = {by_id[tid].source_group for tid in GRPO_12_TRAIN_TASKS}
    assert len(untouched) == 52
    for t in untouched:
        assert t.task_id not in train_set
        assert t.source_group not in train_groups


def test_rewrite_offline_test_sh_removes_curl_and_pip_but_keeps_judge():
    upstream = """#!/bin/bash
set -euo pipefail
mkdir -p /logs/verifier /logs/artifacts
python3 -c "import cv2" 2>/dev/null || pip install --quiet opencv-python-headless
mkdir -p /tests /tmp/g
curl --fail "$MATERIALS_URL" -o /tmp/g.zip
unzip -qo /tmp/g.zip 'golden/*' -d /tmp/g
cp -r /tmp/g/golden/. /tests/
rm -rf /tmp/g.zip /tmp/g
python3 /tests/judge.py \\
    --output-mp4 /workspace/output/output.mp4 \\
    --original /tests/original.mp4 \\
    --reward-json /logs/verifier/reward.json \\
    --reward-txt /logs/verifier/reward.txt
"""
    rewritten = rewrite_offline_test_sh(upstream)
    assert "curl" not in rewritten
    assert "pip install" not in rewritten
    assert "MATERIALS_URL" not in rewritten
    assert "python3 /tests/judge.py" in rewritten
    assert "--original /tests/original.mp4" in rewritten
    assert "--reward-json /logs/verifier/reward.json" in rewritten

    deblur = """#!/bin/bash
set -euo pipefail
WIN_ARG=()
if [ -f /tests/gt_window.json ]; then
    WIN_ARG=(--gt-window-json /tests/gt_window.json)
fi
curl --fail "$MATERIALS_URL" -o /tmp/g.zip
python3 /tests/judge.py "${WIN_ARG[@]}" --reward-json /logs/verifier/reward.json
"""
    rewritten_deblur = rewrite_offline_test_sh(deblur)
    assert "curl" not in rewritten_deblur
    assert "WIN_ARG=()" in rewritten_deblur
    assert '"${WIN_ARG[@]}"' in rewritten_deblur


def test_unpack_repair_zip_separates_materials_and_golden(tmp_path: Path):
    zpath = tmp_path / "repair.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("input/source.mp4", b"fake-input-bytes")
        zf.writestr("golden/original.mp4", b"secret-golden-bytes")
        zf.writestr("golden/gt_window.json", b'{"start": 1.0, "end": 3.0}')
    digest = hashlib.sha256(zpath.read_bytes()).hexdigest()
    pin = TaskPin(
        task_id="exp-test-repair",
        family="repair",
        upstream_rel_dir="tasks/agentic_vbench_repair/exp-test-repair",
        hf_repo="r",
        hf_revision="rev",
        hf_zip_path="materials/exp-test-repair.zip",
        pinned_url="https://example.invalid/exp-test-repair.zip",
        zip_sha256=digest,
        zip_size_bytes=zpath.stat().st_size,
        has_golden_subdir=True,
        cpus=2,
        memory_mb=4096,
        storage_mb=8192,
        agent_timeout_sec=1800.0,
        verifier_timeout_sec=1800.0,
        outputs=("output.mp4",),
        source_meta="test",
        source_group="unique:exp-test-repair",
    )

    cache_dir = tmp_path / "cache"
    mat_dir, golden_dir, tar_path = unpack_task_media(pin, zpath, cache_dir)
    assert (mat_dir / "source.mp4").read_bytes() == b"fake-input-bytes"
    assert not (mat_dir / "original.mp4").exists()
    assert golden_dir is not None
    assert (golden_dir / "original.mp4").read_bytes() == b"secret-golden-bytes"

    with tarfile.open(tar_path, "r") as tf:
        names = tf.getnames()
    assert names == ["source.mp4"]


def test_unpack_rejects_zip_path_traversal(tmp_path: Path):
    zpath = tmp_path / "evil.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("../escape.txt", b"boom")
    digest = hashlib.sha256(zpath.read_bytes()).hexdigest()
    pin = TaskPin(
        task_id="evil-task",
        family="assembly",
        upstream_rel_dir="x",
        hf_repo="r",
        hf_revision="rev",
        hf_zip_path="materials/evil.zip",
        pinned_url="https://example.invalid/evil.zip",
        zip_sha256=digest,
        zip_size_bytes=zpath.stat().st_size,
        has_golden_subdir=False,
        cpus=2,
        memory_mb=4096,
        storage_mb=8192,
        agent_timeout_sec=1800.0,
        verifier_timeout_sec=1800.0,
        outputs=("solution.mp4",),
        source_meta="x",
        source_group="unique:evil",
    )
    with pytest.raises(ValueError, match="Unsafe zip member path"):
        unpack_task_media(pin, zpath, tmp_path / "cache")
