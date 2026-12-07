"""The OCR reward pool a diffusion run declares with --reward-pool-config, and where Miles places it."""

import pytest
from tests.fast.utils.diffusion.test_validation import _parse_diffusion_run

from miles.ray.placement_group import _get_placement_group_layout
from miles.ray.specs.entrypoint import compute_specs
from miles.ray.specs.reward import RewardPoolSpec
from miles.utils.external_utils.command_utils import encode_pseudo_file

_GPU_POOL = "- {name: ocr, scorer_path: miles.rollout.rm_hub.ocr.OcrBatchScorer, num_workers: 1, uses_gpu: true, batch_size: 1}\n"


def _reward_specs(args) -> dict[str, RewardPoolSpec]:
    return {spec.name: spec for spec in compute_specs(args) if isinstance(spec, RewardPoolSpec)}


def test_the_recipe_starts_one_cpu_ocr_pool_beside_the_colocated_gpus():
    args = _parse_diffusion_run("--global-batch-size", "64")

    (spec,) = _reward_specs(args).values()

    assert spec.name == "reward-ocr"
    assert (spec.pool.num_workers, spec.pool.batch_size, spec.pool.uses_gpu) == (4, 1, False)
    assert _get_placement_group_layout(args) == (2, 0)


def test_a_gpu_pool_still_needs_gpus_of_its_own():
    with pytest.raises(ValueError, match="GPUs of their own for a GPU pool"):
        _parse_diffusion_run("--global-batch-size", "64", "--reward-pool-config", encode_pseudo_file(_GPU_POOL))


def test_ocr_without_its_pool_is_rejected_at_startup():
    with pytest.raises(ValueError, match="--rm-type ocr scores on a reward pool named ocr"):
        _parse_diffusion_run("--global-batch-size", "64", reward_pool_config=None)


def test_an_ocr_worker_scores_each_image_of_a_call_on_its_own(monkeypatch):
    from miles.rollout.rm_hub import ocr

    monkeypatch.setattr(ocr, "OcrScorer", lambda: lambda image, prompt: float(image + len(prompt)))
    scorer = ocr.OcrBatchScorer(device=None)

    assert scorer.score_batch([1, 2], ['"a"', '"bb"']) == [4.0, 6.0]


async def constant_reward(args, samples):
    return [0.5] * len(samples)


def test_a_global_custom_reward_runs_without_a_pool():
    args = _parse_diffusion_run(
        "--global-batch-size", "64", "--custom-rm-path", f"{__name__}.constant_reward", reward_pool_config=None
    )

    assert _reward_specs(args) == {}
    assert _get_placement_group_layout(args) == (2, 0)
