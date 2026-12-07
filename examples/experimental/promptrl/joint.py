"""PromptRL's joint step (arXiv 2602.01382; code G-U-N/UniRL@53c28c9) on `train_multi_policy.py`: a text policy, the
prompt refiner, and a diffusion policy, the generator, trained in lockstep on one rollout.

Per prompt, the first `n - NUM_ORIGINAL` samples are the refiner's: it rewrites the prompt and the generator renders the
rewrite. The last `NUM_ORIGINAL` images render the original prompt. Each image gets its own noise seed. Its reward is
format + generation (`miles.rollout.rm_hub.promptrl`), where a retained image's format is the mean of its group's refined
formats, as the release's edit trainer does (`unirl/trainer/edit_grpo_trainer.py` `compute_rewards`). The advantages are
the generator's group-normalized rewards over all n images, clamped; each refined sample takes its image's advantage.
The refiner trains on its rewrites only, the generator on every image.

The run's rollout function generates a rollout id once, on the first policy's `get`, and keeps the other policy's share
for its own `get`. Each sample's reward is a dict read with `--reward-key reward`; `post_process_rewards` hands the
stamped advantages to both converters.
"""

import asyncio
import io
import json
import logging
import os
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import torch
from PIL import Image

from miles.ray.rollout import train_data_conversion as text_conversion
from miles.ray.rollout.rollout_executor import compute_policy_args
from miles.rollout.base_types import (
    GenerateFnInput,
    RolloutFnConstructorInput,
    RolloutFnTrainInput,
    RolloutFnTrainOutput,
)
from miles.rollout.diffusion_rollout import conversion as diffusion_conversion
from miles.rollout.diffusion_rollout.client import ImageClient
from miles.rollout.diffusion_rollout.conversion import compute_grpo_advantages
from miles.rollout.diffusion_rollout.rollout_fn import build_sampling_params
from miles.rollout.generate_hub.single_turn import generate as generate_text
from miles.rollout.inference_rollout.inference_rollout_common import InferenceRolloutFn
from miles.rollout.rm_hub.ocr import image_to_rgb_uint8
from miles.rollout.rm_hub.promptrl import FORMAT_SCORER, ORIGINAL_PROMPT_KEY, generation_rewards, refined_prompt
from miles.rollout.rm_hub.scorers import ImageMedia
from miles.utils.args.schema import A, Arg, BaseConfig
from miles.utils.diffusion.metrics import log_metrics
from miles.utils.metric_utils import compute_rollout_step, namespace_metrics
from miles.utils.multi_policy.model_kinds import DIFFUSION_MODEL_KIND
from miles.utils.retry_utils import NonRetryableError
from miles.utils.types import Sample

logger = logging.getLogger(__name__)

# The paper's m: images per prompt rendered from the original prompt, kept beside the rewrites.
NUM_ORIGINAL = 2
FORMAT_WEIGHT = GENERATION_WEIGHT = 1.0

# Keys of each sample's reward dict; the launch reads REWARD with --reward-key.
REWARD, ADVANTAGE, FORMAT, GENERATION = "reward", "advantage", "format", "generation"
# Each joint sample's place in its rollout, in its metadata.
PROMPTRL_KEY = "promptrl"


@dataclass(frozen=True)
class _Group:
    refined: list[Sample]
    images: list[Sample]


class PromptRLRolloutFn(InferenceRolloutFn):
    def __init__(self, input: RolloutFnConstructorInput) -> None:
        super().__init__(input)
        args = input.args
        self.refiner_id, self.generator_id = joint_policy_ids(args)
        self.image_args = compute_image_args(args, generator_id=self.generator_id)
        self.image_params = build_sampling_params(self.image_args)
        self.client = ImageClient(self.image_args, self.state.reward_kwargs)
        host, port = args.sglang_model_routers[self.refiner_id]
        self.refiner_url = f"http://{host}:{port}/generate"
        self.pending: dict[int, dict[str, list[list[Sample]]]] = {}

    async def _call_train(self, input: RolloutFnTrainInput) -> RolloutFnTrainOutput:
        shares = self.pending.pop(input.rollout_id, None) or await self._generate(input.rollout_id)
        samples = shares.pop(input.trainer_model_id)
        if shares:
            self.pending[input.rollout_id] = shares
        return RolloutFnTrainOutput(samples=samples)

    async def _generate(self, rollout_id: int) -> dict[str, list[list[Sample]]]:
        args = self.state.args
        groups = self.data_source.get_samples(args.rollout_batch_size)
        first = groups[0][0]
        self.client.dispatcher.reset(index_offset=first.index - first.group_index * args.n_samples_per_prompt)
        joint = await asyncio.gather(*(self._generate_group(group, rollout_id=rollout_id) for group in groups))
        return {self.refiner_id: [g.refined for g in joint], self.generator_id: [g.images for g in joint]}

    async def _generate_group(self, group: list[Sample], *, rollout_id: int) -> _Group:
        assert len(group) == self.state.args.n_samples_per_prompt, f"group of {len(group)}"
        num_refined = len(group) - NUM_ORIGINAL
        images = await asyncio.gather(
            *(
                self._render(sample, position=position, refined=position < num_refined, rollout_id=rollout_id)
                for position, sample in enumerate(group)
            )
        )
        refined = group[:num_refined]
        await self._reward(refined, images)
        for sample in refined:
            sample.trainer_model_id = self.refiner_id
        return _Group(refined=refined, images=list(images))

    async def _render(self, sample: Sample, *, position: int, refined: bool, rollout_id: int) -> Sample:
        if refined:
            await self._refine(sample)
            prompt = refined_prompt(sample.response)
        else:
            prompt = sample.metadata[ORIGINAL_PROMPT_KEY]
        place = {"rollout_id": rollout_id, "position": position, "refined": refined, "image_prompt": prompt}
        sample.metadata[PROMPTRL_KEY] = place
        image = Sample(
            group_index=sample.group_index,
            index=sample.index,
            prompt=prompt,
            metadata=deepcopy(sample.metadata),
            label=deepcopy(sample.label),
            trainer_model_id=self.generator_id,
        )
        image.diffusion, _ = await self.client.generate(image, self.image_params)
        image.diffusion.rollout_id = rollout_id
        image.status = Sample.Status.COMPLETED
        return image

    async def _refine(self, sample: Sample) -> None:
        params = deepcopy(self.state.sampling_params)
        async with self.state.generate_fn_semaphore:
            await generate_text(
                GenerateFnInput(state=self.state, sample=sample, sampling_params=params, evaluation=False),
                url=self.refiner_url,
            )
        if sample.status not in (Sample.Status.COMPLETED, Sample.Status.TRUNCATED):
            raise NonRetryableError(f"the refiner's sample {sample.index} ended {sample.status}")

    async def _reward(self, refined: list[Sample], images: list[Sample]) -> None:
        """Stamp each image and each rewrite with its reward dict, advantages over the whole group."""
        scorers = self.state.reward_kwargs
        pngs = await asyncio.to_thread(lambda: [image_png(image.diffusion.generated_output) for image in images])
        media = [ImageMedia(data=png) for png in pngs[: len(refined)]]
        formats, generations = await asyncio.gather(
            scorers[FORMAT_SCORER].score(media, [sample.response for sample in refined]),
            generation_rewards([image.metadata for image in images], pngs, scorers),
        )
        if None in formats or None in generations:
            raise NonRetryableError(f"unscored images of group {images[0].group_index}: {formats}, {generations}")
        formats = formats + [sum(formats) / len(formats)] * (len(images) - len(refined))
        totals = [FORMAT_WEIGHT * f + GENERATION_WEIGHT * g for f, g in zip(formats, generations, strict=True)]
        advantages = clamped_advantages(self.image_args, totals)
        for i, image in enumerate(images):
            image.reward = {
                REWARD: totals[i],
                ADVANTAGE: advantages[i],
                FORMAT: formats[i],
                GENERATION: generations[i],
            }
        for sample, image in zip(refined, images[: len(refined)], strict=True):
            sample.reward = dict(image.reward)

    async def dispose(self) -> None:
        await self.client.dispose()


def joint_policy_ids(args) -> tuple[str, str]:
    """(refiner, generator): the run's text and diffusion policies, as `validate_multi_policy_model_kinds` admits."""
    kinds = {t.model_id: t.overrides.get("model_kind", args.model_kind) for t in args.raw_megatron.trainers}
    generators = [model_id for model_id, kind in kinds.items() if kind == DIFFUSION_MODEL_KIND]
    refiners = [model_id for model_id, kind in kinds.items() if kind != DIFFUSION_MODEL_KIND]
    assert len(generators) == 1 and len(refiners) == 1, f"PromptRL trains one refiner and one generator, got {kinds}"
    return refiners[0], generators[0]


def compute_image_args(args, *, generator_id: str):
    """The generator's view of the run's args, which the image client and the advantages read."""
    image_args = compute_policy_args(args)[generator_id]
    host, port = args.sglang_model_routers[generator_id]
    # The client posts to the generator's router, and the rollout scores each group itself, so the client's
    # dispatcher must not: this view wins over the run's router and --group-rm.
    image_args = image_args.model_copy(update=dict(sglang_router_ip=host, sglang_router_port=port, group_rm=True))
    n = image_args.n_samples_per_prompt
    assert n > NUM_ORIGINAL, f"--n-samples-per-prompt {n} leaves no rewrite beside the {NUM_ORIGINAL} original images"
    # A microgroup shares one request, so one prompt; each image here has its own.
    assert image_args.diffusion_microgroup_size == 1, "PromptRL renders each image from its own prompt"
    return image_args


def clamped_advantages(image_args, totals: list[float]) -> list[float]:
    clip = image_args.diffusion_adv_clip_max
    return [max(-clip, min(clip, a)) for a in compute_grpo_advantages(image_args, raw_rewards=totals)]


def image_png(cfhw: torch.Tensor) -> bytes:
    """The image as the release's scorers get it, rounded to uint8 as diffusers' `numpy_to_pil` does."""
    buffer = io.BytesIO()
    Image.fromarray(image_to_rgb_uint8(cfhw)).save(buffer, format="PNG")
    return buffer.getvalue()


def post_process_rewards(args, samples: list[Sample]) -> tuple[list[float], list[float]]:
    """`--custom-reward-post-process-path`: the stamped rewards and advantages, for either policy's share."""
    return [sample.reward[REWARD] for sample in samples], [sample.reward[ADVANTAGE] for sample in samples]


class PromptRLConvertConfig(BaseConfig):
    promptrl_dump_dir: A[
        str | None,
        Arg(help="Directory for one JSON per policy and rollout of what each sample trains on."),
    ] = None


def convert_samples_to_train_data(args, samples: list[Sample]) -> dict[str, Any]:
    """`--custom-convert-samples-to-train-data-path`: each policy's share through its own kind's converter."""
    if args.model_kind == DIFFUSION_MODEL_KIND:
        data = diffusion_conversion.convert_samples_to_train_data(args, samples)
    else:
        data = text_conversion.convert_samples_to_train_data(
            args,
            samples,
            metadata={},
            custom_convert_samples_to_train_data_func=None,
            custom_reward_post_process_func=post_process_rewards,
        )
    if args.promptrl_dump_dir is not None:
        _dump_train_data(args.promptrl_dump_dir, samples, data)
    return data


convert_samples_to_train_data.config_class = PromptRLConvertConfig


def _dump_train_data(directory: str, samples: list[Sample], data: dict[str, Any]) -> None:
    """What the loss reads per sample, a rewrite's loss tokens or an image's train pairs and its advantage, with the
    prompt its image rendered."""
    if "diffusion_train_pairs" in data:
        weights = [
            {"train_pairs": len(pairs), "advantage": pairs[0]["advantage"]} for pairs in data["diffusion_train_pairs"]
        ]
    else:
        weights = [
            {"loss_tokens": int(sum(mask)), "advantage": reward}
            for mask, reward in zip(data["loss_masks"], data["rewards"], strict=True)
        ]
    rows = [
        {"sample_index": sample.index, "group_index": sample.group_index, **_place(sample), **weight}
        for sample, weight in zip(samples, weights, strict=True)
    ]
    (rollout_id,) = {row["rollout_id"] for row in rows}
    (policy,) = {sample.trainer_model_id for sample in samples}
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, f"rollout_{rollout_id:05d}_{policy}.json"), "w") as f:
        json.dump({"rollout_id": rollout_id, "policy": policy, "rows": rows}, f, indent=1)


def _place(sample: Sample) -> dict[str, Any]:
    place = sample.metadata[PROMPTRL_KEY]
    return {key: place[key] for key in ("rollout_id", "position", "refined", "image_prompt")}


def log_rollout_data(rollout_id, args, samples: list[Sample], rollout_extra_metrics, rollout_time) -> bool:
    """`--custom-rollout-log-function-path`: the generation reward alone over a step's images, and the refiner's format
    reward; Miles' own rollout metrics follow."""
    images = [sample for sample in samples if sample.diffusion is not None]
    rewrites = [sample for sample in samples if sample.diffusion is None]
    metrics = {}
    if images:
        metrics |= _mean(images, GENERATION, "rollout/reward/generation")
        metrics["rollout/reward/generation_num_samples"] = float(len(images))
        if refined := [image for image in images if image.metadata.get(PROMPTRL_KEY, {}).get("refined")]:
            metrics |= _mean(refined, GENERATION, "rollout/reward/generation_refined")
    if rewrites:
        metrics |= _mean(rewrites, FORMAT, "rollout/reward/format")
    log_dict, step_key = namespace_metrics(
        metrics, trainer_model_id=None, step_name="rollout/step", step=compute_rollout_step(args, rollout_id)
    )
    logger.info(f"promptrl rollout {rollout_id}: {log_dict}")
    log_metrics(args, log_dict, step_key=step_key)
    return False


def _mean(samples: list[Sample], key: str, name: str) -> dict[str, float]:
    return {f"{name}_mean": sum(sample.reward[key] for sample in samples) / len(samples)}


async def generation_reward(args, samples: list[Sample], **kwargs) -> list[dict[str, float]]:
    """`--custom-rm-path` of the flow-only run, which renders every image from the original prompt: the generation
    reward alone, from the scorer each sample's tag names."""
    pngs = await asyncio.to_thread(lambda: [image_png(sample.diffusion.generated_output) for sample in samples])
    generations = await generation_rewards([sample.metadata for sample in samples], pngs, kwargs)
    if None in generations:
        raise NonRetryableError(f"unscored images {[s.index for s, g in zip(samples, generations) if g is None]}")
    return [{REWARD: g, GENERATION: g} for g in generations]
