import json

import pytest

from tests.e2e.fsdp import test_sd35_medium_flow_grpo_ocr_2xGPU as gate

STANDARDS = [gate.STANDARD, gate.FUSED_MERGE_STANDARD]

_MERGE = """
class BaseLayerWithLoRA:
    def _merge_lora_into_data(self, data, lora_list):
        for start in range(0, rows, chunk_rows):
            {merge}
"""
_UNFUSED = "data_2d[start:end].add_(lora_B_2d[start:end] @ lora_A_sliced, alpha=scale)"
_FUSED = "data_2d[start:end].addmm_(lora_B_2d[start:end], lora_A_sliced, alpha=scale)"


def _write_standard_series(path, standard, *, nudge=0.0):
    want = json.loads(standard.read_text())["metrics"]
    records = [
        {key: values[i] + (nudge if key == "train/loss" else 0.0) for key, values in want.items() if i < len(values)}
        for i in range(max(len(values) for values in want.values()))
    ]
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


@pytest.mark.parametrize("standard", STANDARDS, ids=lambda path: path.name)
def test_the_standard_gates_normalized_rewards_and_loss(standard):
    want = json.loads(standard.read_text())["metrics"]

    assert {"rollout/reward/norm_mean", "rollout/reward/norm_std", "train/loss"} <= gate.TOLERANCES.keys()
    assert gate.TOLERANCES.keys() == want.keys()


def test_both_standards_record_the_same_steps():
    original, fused = (json.loads(path.read_text())["metrics"] for path in STANDARDS)

    assert {key: len(values) for key, values in fused.items()} == {
        key: len(values) for key, values in original.items()
    }


def test_exact_mode_rejects_a_difference_the_tolerances_absorb(tmp_path, monkeypatch):
    metrics = tmp_path / "metrics.jsonl"
    _write_standard_series(metrics, gate.STANDARD, nudge=1e-9)

    gate.check(metrics, gate.STANDARD)
    monkeypatch.setattr(gate, "EXACT", True)
    with pytest.raises(AssertionError, match="train/loss"):
        gate.check(metrics, gate.STANDARD)


@pytest.mark.parametrize("standard", STANDARDS, ids=lambda path: path.name)
def test_exact_mode_accepts_the_standard_itself(tmp_path, monkeypatch, standard):
    metrics = tmp_path / "metrics.jsonl"
    _write_standard_series(metrics, standard)
    monkeypatch.setattr(gate, "EXACT", True)

    gate.check(metrics, standard)


def test_the_series_on_a_fused_merge_sglang_fails_the_original_standard(tmp_path):
    metrics = tmp_path / "metrics.jsonl"
    _write_standard_series(metrics, gate.FUSED_MERGE_STANDARD)

    with pytest.raises(AssertionError, match=r"train/grad_norm\[3\]"):
        gate.check(metrics, gate.STANDARD)


@pytest.mark.parametrize("merge, fused", [(_UNFUSED, False), (_FUSED, True)])
def test_the_standard_follows_how_sglang_merges_the_lora(merge, fused):
    assert gate.fuses_lora_merge(_MERGE.format(merge=merge)) is fused


def test_an_sglang_without_the_known_merge_needs_its_own_standard():
    with pytest.raises(AssertionError, match="record a standard for this SGLang"):
        gate.fuses_lora_merge("def merge_lora_weights(self):\n    pass\n")
