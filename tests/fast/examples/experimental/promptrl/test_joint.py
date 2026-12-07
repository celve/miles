import asyncio
import io
import json
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from examples.experimental.promptrl import joint
from PIL import Image
from scripts import run_promptrl_qwen25_vl_3b_flux1_dev as recipe
from tests.fast.fixtures.args_fixtures import parse_fsdp_test_config
from transformers import Qwen2_5_VLConfig

from miles.ray.rollout import train_data_conversion as text_conversion
from miles.ray.rollout.rollout_executor import _compute_rollout_function_config
from miles.rollout.base_types import RolloutFnTrainInput
from miles.rollout.diffusion_rollout import conversion as diffusion_conversion
from miles.rollout.diffusion_rollout.client import ImageClient
from miles.rollout.diffusion_rollout.rollout_fn import build_sampling_params
from miles.rollout.generate_hub import single_turn
from miles.rollout.inference_rollout.inference_rollout_common import compute_sampling_params
from miles.rollout.rm_hub.promptrl import format_reward
from miles.utils.args.trainer_utils import compute_trainer_config
from miles.utils.diffusion.types import DenoisingEnv, DiffusionRollout, DiTTrajectory
from miles.utils.types import Sample

ORIGINAL = 'a shop sign that says "OPEN"'
ROLLOUT_ID = 3
NUM_GROUPS = 2
STEPS = 20


def _parse(tmp_path, **script_args):
    Qwen2_5_VLConfig().save_pretrained(tmp_path / "Qwen2.5-VL-3B-Instruct")
    args = recipe.ScriptArgs(num_gpus=2, model_dir=str(tmp_path), output_dir=str(tmp_path / "out"), **script_args)
    return parse_fsdp_test_config(*shlex.split(recipe._train_args(args)))


@pytest.fixture(scope="module")
def config(tmp_path_factory):
    parsed = _parse(tmp_path_factory.mktemp("joint"), dump_train_data=True)
    routers = {recipe.REFINER_ID: ("refiner-host", 1), recipe.FLUX_ID: ("flux-host", 2)}
    return parsed.model_copy(update=dict(sglang_model_routers=routers))


@pytest.fixture(scope="module")
def fn_args(config):
    """The args the rollout executor hands the rollout function: a namespace holding every field as an extra."""
    return _compute_rollout_function_config(config, config.rollout_function_path)


class _Scorer:
    def __init__(self, score) -> None:
        self._score = score

    async def score(self, media, texts):
        return [self._score(item.data, text) for item, text in zip(media, texts, strict=True)]


def _brightness(png: bytes, text: str) -> float:
    assert text == ORIGINAL, "the generation reward reads the original prompt"
    return Image.open(io.BytesIO(png)).getpixel((0, 0))[0] / 255


class _Prompts:
    def get_samples(self, num_samples):
        return [
            [
                Sample(
                    group_index=g,
                    index=g * 8 + p,
                    prompt="<chat>",
                    metadata=dict(reward_tag="ocr", original_prompt=ORIGINAL),
                )
                for p in range(8)
            ]
            for g in range(num_samples)
        ]


async def _refine(input, url):
    """The refiner rewrites; position 1 forgets its answer tags."""
    sample = input.sample
    assert url == "http://refiner-host:1/generate"
    position = sample.index % 8
    sample.response = f"a sign {position}" if position == 1 else f"<answer>a sign {position}</answer>"
    sample.tokens, sample.response_length, sample.rollout_log_probs = [1, 2, 3, 4, 5], 2, [-0.1, -0.2]
    sample.status = Sample.Status.COMPLETED


def _rollout(brightness: float) -> DiffusionRollout:
    return DiffusionRollout(
        generated_output=torch.full((3, 1, 4, 4), brightness),
        rollout_log_probs=torch.zeros(STEPS),
        sampled_latents=torch.zeros(STEPS, 4),
        denoising_env=DenoisingEnv(),
        dit_trajectory=DiTTrajectory(
            latents=torch.zeros(STEPS + 1, 4),
            timesteps=torch.linspace(1000, 0, STEPS + 1),
            sigmas=torch.linspace(1, 0, STEPS + 1),
        ),
    )


@pytest.fixture
def run(fn_args, monkeypatch):
    """The joint rollout of one rollout id over two prompts, against stand-in engines and scorers."""
    monkeypatch.setattr(joint, "generate_text", _refine)
    requests = []

    async def request(body):
        requests.append(body)
        return [_rollout(brightness=(body["seed"] % 8) / 10)]

    fn = object.__new__(joint.PromptRLRolloutFn)
    fn.refiner_id, fn.generator_id = joint.joint_policy_ids(fn_args)
    fn.image_args = joint.compute_image_args(fn_args, generator_id=fn.generator_id)
    fn.image_params = build_sampling_params(fn.image_args)
    fn.client = ImageClient(fn.image_args, {})
    monkeypatch.setattr(fn.client.dispatcher, "_request", request)
    fn.refiner_url = "http://refiner-host:1/generate"
    fn.pending = {}
    fn.data_source = _Prompts()
    scorers = {"format": _Scorer(lambda png, text: format_reward(text)), "ocr": _Scorer(_brightness)}
    fn.state = SimpleNamespace(
        args=fn_args.model_copy(update=dict(rollout_batch_size=NUM_GROUPS)),
        sampling_params={"temperature": 1.0},
        generate_fn_semaphore=asyncio.Semaphore(4),
        reward_kwargs=scorers,
    )

    async def both():
        return {
            model_id: (
                await fn._call_train(RolloutFnTrainInput(rollout_id=ROLLOUT_ID, trainer_model_id=model_id))
            ).samples
            for model_id in (recipe.REFINER_ID, recipe.FLUX_ID)
        }

    return SimpleNamespace(shares=asyncio.run(both()), requests=requests, fn=fn)


def test_each_image_renders_its_own_prompt_with_its_own_seed(run, config):
    prompts = [r["prompt"] for r in run.requests]
    assert sorted(prompts) == sorted([f"a sign {p}" for p in range(6)] * NUM_GROUPS + [ORIGINAL] * 2 * NUM_GROUPS)
    assert all(r["num_outputs_per_prompt"] == 1 for r in run.requests)
    seeds = sorted(r["seed"] for r in run.requests)
    assert seeds == [config.rollout_seed + i for i in range(8 * NUM_GROUPS)]


def test_the_refiner_gets_its_rewrites_and_the_generator_every_image(run):
    refined, images = run.shares[recipe.REFINER_ID], run.shares[recipe.FLUX_ID]

    assert [[s.index % 8 for s in group] for group in refined] == [list(range(6))] * NUM_GROUPS
    assert [[s.index % 8 for s in group] for group in images] == [list(range(8))] * NUM_GROUPS
    assert {s.trainer_model_id for group in refined for s in group} == {recipe.REFINER_ID}
    assert {s.trainer_model_id for group in images for s in group} == {recipe.FLUX_ID}
    assert {s.diffusion.rollout_id for group in images for s in group} == {ROLLOUT_ID}
    assert run.fn.pending == {}


def test_a_rollout_id_is_generated_once_for_both_policies(run):
    assert len(run.requests) == 8 * NUM_GROUPS


def test_rewards_share_the_group_s_advantages_and_retained_images_take_the_mean_format(run):
    for rewrites, images in zip(run.shares[recipe.REFINER_ID], run.shares[recipe.FLUX_ID], strict=True):
        formats = [image.reward["format"] for image in images]
        assert formats[:6] == [1.0, 0.0, 1.0, 1.0, 1.0, 1.0]
        assert formats[6:] == [5 / 6, 5 / 6]
        totals = [image.reward["format"] + image.reward["generation"] for image in images]
        assert [image.reward["reward"] for image in images] == totals
        mean = sum(totals) / 8
        std = (sum((t - mean) ** 2 for t in totals) / 8) ** 0.5
        assert [image.reward["advantage"] for image in images] == pytest.approx(
            [(t - mean) / (std + 1e-4) for t in totals], abs=1e-5
        )
        assert [s.reward for s in rewrites] == [image.reward for image in images[:6]]


def test_advantages_are_clamped():
    args = SimpleNamespace(
        n_samples_per_prompt=8,
        grpo_std_normalization=True,
        diffusion_population_reward_std=True,
        diffusion_globalize_reward_std=False,
        diffusion_adv_clip_max=1.0,
    )

    advantages = joint.clamped_advantages(args, [0.0] * 7 + [1.0])

    assert max(advantages) == 1.0 and min(advantages) > -1.0


def test_the_refiner_trains_on_its_rewrites_and_the_generator_on_every_image(run, config, monkeypatch):
    """Through each policy's converter as the rollout executor calls it, with the dump the launcher asks for."""
    monkeypatch.setattr(diffusion_conversion, "log_metrics", lambda *args, **kwargs: None)
    dump_dir = config.custom_convert_samples_to_train_data_path.config.promptrl_dump_dir
    views = {recipe.REFINER_ID: config} | joint.compute_policy_args(config)
    for model_id, groups in run.shares.items():
        text_conversion.convert_samples_to_train_data(
            views[model_id],
            [sample for group in groups for sample in group],
            metadata={},
            custom_convert_samples_to_train_data_func=joint.convert_samples_to_train_data,
            custom_reward_post_process_func=joint.post_process_rewards,
        )

    refiner = json.loads((Path(dump_dir) / f"rollout_{ROLLOUT_ID:05d}_refiner.json").read_text())
    flux = json.loads((Path(dump_dir) / f"rollout_{ROLLOUT_ID:05d}_flux.json").read_text())
    assert [(r["position"], r["refined"], r["loss_tokens"]) for r in refiner["rows"]] == [
        (p, True, 2) for p in range(6)
    ] * 2
    assert [(r["position"], r["refined"], r["train_pairs"]) for r in flux["rows"]] == [
        (p, p < 6, STEPS) for p in range(8)
    ] * NUM_GROUPS
    images = [image for group in run.shares[recipe.FLUX_ID] for image in group]
    assert [r["advantage"] for r in flux["rows"]] == [image.reward["advantage"] for image in images]
    assert [r["image_prompt"] for r in flux["rows"]] == [image.prompt for image in images]
    assert [r["image_prompt"] for r in refiner["rows"]] == [image.prompt for image in images if image.index % 8 < 6]
    assert [r["advantage"] for r in refiner["rows"]] == [
        image.reward["advantage"] for image in images if image.index % 8 < 6
    ]


def test_the_step_logs_the_generation_reward_alone(run, monkeypatch):
    logged = []
    monkeypatch.setattr(joint, "log_metrics", lambda args, metrics, *, step_key: logged.append((metrics, step_key)))
    for groups in run.shares.values():
        joint.log_rollout_data(ROLLOUT_ID, run.fn.state.args, [s for group in groups for s in group], None, 1.0)

    images = [image for group in run.shares[recipe.FLUX_ID] for image in group]
    (rewrites_logged, _), (images_logged, step_key) = logged
    assert step_key == "rollout/step" and images_logged["rollout/step"] == ROLLOUT_ID
    assert images_logged["rollout/reward/generation_mean"] == pytest.approx(
        sum(image.reward["generation"] for image in images) / len(images)
    )
    assert images_logged["rollout/reward/generation_num_samples"] == 8 * NUM_GROUPS
    assert images_logged["rollout/reward/generation_refined_mean"] == pytest.approx(
        sum(image.reward["generation"] for image in images if image.index % 8 < 6) / (6 * NUM_GROUPS)
    )
    assert rewrites_logged["rollout/reward/format_mean"] == pytest.approx(5 / 6)


def test_the_flow_only_reward_is_the_generation_reward_alone():
    samples = [
        Sample(
            index=i, metadata=dict(reward_tag="ocr", original_prompt=ORIGINAL), diffusion=_rollout(brightness=i / 10)
        )
        for i in range(2)
    ]

    rewards = asyncio.run(joint.generation_reward(None, samples, ocr=_Scorer(_brightness), ocr_pool=object()))

    assert rewards == [{"reward": g, "generation": g} for g in (0.0, round(0.1 * 255) / 255)]


def test_the_flow_only_launch_trains_flux_alone(tmp_path):
    parsed = _parse(tmp_path, flow_only=True)

    assert (parsed.model_kind, parsed.global_batch_size, parsed.diffusion_microgroup_size) == ("diffusion", 64, 8)
    assert parsed.custom_rm_path.path == "examples.experimental.promptrl.joint.generation_reward"


def test_the_joint_launch_trains_the_refiner_on_its_rewrites_only(config):
    flux = compute_trainer_config(config, config.raw_megatron.get(recipe.FLUX_ID))

    assert (config.model_kind, config.global_batch_size, config.rollout_top_k) == ("text", 48, 50)
    assert config.train_env_vars == flux.train_env_vars == {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    assert (flux.model_kind, flux.global_batch_size, flux.eps_clip_high) == ("diffusion", 64, 1e-4)


@pytest.mark.parametrize("task, decay_iters", [("ocr", 12_285), ("geneval", 31_250)])
@pytest.mark.parametrize("flow_only", [False, True])
def test_each_model_trains_at_its_paper_lr_decayed_over_five_epochs_of_the_task(tmp_path, task, decay_iters, flow_only):
    parsed = _parse(tmp_path, task=task, flow_only=flow_only)
    # The flow-only run's one trainer is the run's own, FLUX.
    trainers = {t.model_id or recipe.FLUX_ID: compute_trainer_config(parsed, t) for t in parsed.raw_megatron.trainers}

    resolved = {model: (trainer.backend.lr, trainer.backend.lr_decay_iters) for model, trainer in trainers.items()}
    paper = {recipe.FLUX_ID: 3e-7} if flow_only else {recipe.REFINER_ID: 1e-6, recipe.FLUX_ID: 3e-7}
    assert resolved == {model: (lr, decay_iters) for model, lr in paper.items()}


def test_an_untagged_rewrite_renders_without_qwen_s_stop_token(fn_args, monkeypatch):
    """The refiner's real request and response handling, against an SGLang that keeps the matched stop token in the
    text unless the request skips special tokens, as its detokenizer does under no_stop_trim."""

    async def sglang(url, payload, headers=None):
        stop = "" if payload["sampling_params"]["skip_special_tokens"] else "<|im_end|>"
        meta_info = {"output_token_logprobs": [[-0.1, 64], [-0.2, 151645]], "finish_reason": {"type": "stop"}}
        return {"text": f"a sign{stop}", "meta_info": meta_info}

    monkeypatch.setattr(single_turn, "post", sglang)
    fn = object.__new__(joint.PromptRLRolloutFn)
    fn.refiner_url = "http://refiner-host:1/generate"
    fn.state = SimpleNamespace(
        args=fn_args,
        tokenizer=SimpleNamespace(encode=lambda text, add_special_tokens: [1, 2]),
        processor=None,
        sampling_params=compute_sampling_params(
            fn_args,
            temperature=fn_args.rollout_temperature,
            top_p=fn_args.rollout_top_p,
            top_k=fn_args.rollout_top_k,
            max_new_tokens=fn_args.rollout_max_response_len,
        ),
        generate_fn_semaphore=asyncio.Semaphore(1),
    )
    sample = Sample(index=1, prompt="<chat>")

    asyncio.run(fn._refine(sample))

    assert (joint.refined_prompt(sample.response), sample.tokens) == ("a sign", [1, 2, 64, 151645])


def test_several_images_per_request_are_refused(fn_args):
    with pytest.raises(AssertionError, match="its own prompt"):
        joint.compute_image_args(
            fn_args.model_copy(update=dict(diffusion_microgroup_size=8)), generator_id=recipe.FLUX_ID
        )
