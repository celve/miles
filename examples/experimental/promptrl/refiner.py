"""PromptRL's prompt refiner (arXiv 2602.01382; code G-U-N/UniRL@53c28c9) trained against a frozen FLUX.1-dev: the
language-model half of PromptRL's step, with the generator served by SGLang Diffusion and never trained.

Per prompt, Miles samples the refiner's `--n-samples-per-prompt` rewrites (the paper's n - m = 6), and the group reward
renders 8 images: one from each rewrite and `NUM_ORIGINAL` (the paper's m = 2) from the original prompt, each with its
own seed. An image's reward is 1.0 x format + 1.0 x generation (`miles.rollout.rm_hub.promptrl`); a retained image's
format is the mean of its group's rewrites' formats, as the release's edit trainer gives it
(`unirl/trainer/edit_grpo_trainer.py` 723-733). Advantages are normalized over all 8 images of the group,
(r - mean) / (population std + 1e-4), clamped to +-5, and each rewrite takes its image's. The refiner trains on its
rewrites only: the retained images are never samples.

Launch with `--group-rm --custom-rm-path <this>.refiner_group_reward --reward-key reward`, and
`--custom-convert-samples-to-train-data-path <this>.convert_samples_to_train_data` with
`--custom-reward-post-process-path <this>.post_process_rewards`, which hand the stamped advantages to the loss.
"""

import asyncio
import hashlib
import json
import logging
import os
import statistics
import time
from typing import Any

from miles.ray.rollout import train_data_conversion
from miles.rollout.generate_utils.image_generation import (
    ImageGenerationClient,
    ImageRequest,
    image_generation_client,
)
from miles.rollout.rm_hub.promptrl import FORMAT_SCORER, ORIGINAL_PROMPT_KEY, generation_rewards, refined_prompt
from miles.rollout.rm_hub.scorers import ImageMedia
from miles.utils.args.schema import A, Arg, BaseConfig
from miles.utils.metric_utils import compute_rollout_step
from miles.utils.retry_utils import NonRetryableError
from miles.utils.tracking_utils import tracking
from miles.utils.types import Sample

logger = logging.getLogger(__name__)

# The paper's m: images per prompt rendered from the original prompt beside the rewrites.
NUM_ORIGINAL = 2
FORMAT_WEIGHT = GENERATION_WEIGHT = 1.0
ADVANTAGE_EPS = 1e-4
ADVANTAGE_CLAMP = 5.0
_IMAGE_TIMEOUT_SECS = 600.0

# Keys of each rewrite's reward dict; the launch reads REWARD with --reward-key.
REWARD, ADVANTAGE, FORMAT, GENERATION = "reward", "advantage", "format", "generation"
# Each rewrite's metadata: its image, and on the group's first rewrite the retained images too.
PROMPTRL_KEY = "promptrl"

_clients: dict[tuple[str, tuple], ImageGenerationClient] = {}


class RefinerRewardConfig(BaseConfig):
    promptrl_generator_model: A[
        str,
        Arg(
            help="The frozen diffusion model's name in --sglang-config; its request_defaults there set the image's "
            "size, steps and guidance."
        ),
    ] = "flux"


class RefinerConvertConfig(BaseConfig):
    promptrl_dump_dir: A[
        str | None,
        Arg(help="Directory for one JSON per rollout of what each rewrite trains on, beside its group's images."),
    ] = None


async def refiner_group_reward(args, samples: list[Sample], **kwargs) -> list[dict[str, float]]:
    """`--group-rm --custom-rm-path`: render the group's rewrites and its original prompt, score all of them, and give
    each rewrite its image's reward and group-normalized advantage."""
    if not args.rollout_skip_special_tokens:
        raise NonRetryableError("the refiner's rewrite is rendered as text: run with --rollout-skip-special-tokens")
    original = samples[0].metadata[ORIGINAL_PROMPT_KEY]
    images = [_image(sample.response, refined=True, position=i) for i, sample in enumerate(samples)]
    images += [_image(original, refined=False, position=len(samples) + i) for i in range(NUM_ORIGINAL)]
    for image in images:
        image["seed"] = image_seed(original, group_index=samples[0].group_index, position=image["position"])

    started = time.time()
    client = _client(args)
    pngs = await asyncio.gather(
        *(client.generate_image(ImageRequest(prompt=image["image_prompt"], seed=image["seed"])) for image in images)
    )
    rendered = time.time()
    formats, generations = await asyncio.gather(
        kwargs[FORMAT_SCORER].score(
            [ImageMedia(data=png) for png in pngs[: len(samples)]], [sample.response for sample in samples]
        ),
        generation_rewards([samples[0].metadata] * len(images), list(pngs), kwargs),
    )
    if None in formats or None in generations:
        raise NonRetryableError(f"unscored images of group {samples[0].group_index}: {formats}, {generations}")

    formats = formats + [statistics.fmean(formats)] * NUM_ORIGINAL
    totals = [FORMAT_WEIGHT * f + GENERATION_WEIGHT * g for f, g in zip(formats, generations, strict=True)]
    for image, f, g, total, advantage in zip(
        images, formats, generations, totals, group_advantages(totals), strict=True
    ):
        image |= {FORMAT: f, GENERATION: g, REWARD: total, ADVANTAGE: advantage}
    timing = {"render_secs": rendered - started, "score_secs": time.time() - rendered}
    for sample, image in zip(samples, images[: len(samples)], strict=True):
        sample.metadata = {**sample.metadata, PROMPTRL_KEY: {"image": image} | timing}
    samples[0].metadata[PROMPTRL_KEY]["retained"] = images[len(samples) :]
    return [{key: image[key] for key in (REWARD, ADVANTAGE, FORMAT, GENERATION)} for image in images[: len(samples)]]


refiner_group_reward.config_class = RefinerRewardConfig


def _image(text: str, *, refined: bool, position: int) -> dict[str, Any]:
    return {"position": position, "refined": refined, "image_prompt": refined_prompt(text) if refined else text}


def image_seed(original_prompt: str, *, group_index: int, position: int) -> int:
    """A 31-bit seed per image, fixed by the prompt, the group's draw of it and the image's place in the group."""
    digest = hashlib.blake2b(f"{group_index}\x00{position}\x00{original_prompt}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") & 0x7FFFFFFF


def group_advantages(totals: list[float]) -> list[float]:
    """PromptRL's advantages over one group: (r - mean) / (population std + eps), clamped."""
    mean, std = statistics.fmean(totals), statistics.pstdev(totals)
    return [max(-ADVANTAGE_CLAMP, min(ADVANTAGE_CLAMP, (r - mean) / (std + ADVANTAGE_EPS))) for r in totals]


def _client(args) -> ImageGenerationClient:
    # One client per router, so every group shares its connection pool.
    key = (args.promptrl_generator_model, tuple(args.sglang_model_routers.get(args.promptrl_generator_model) or ()))
    if key not in _clients:
        _clients[key] = image_generation_client(
            args, args.promptrl_generator_model, timeout_secs=_IMAGE_TIMEOUT_SECS
        )
    return _clients[key]


def post_process_rewards(args, samples: list[Sample]) -> tuple[list[float], list[float]]:
    """`--custom-reward-post-process-path`: the stamped rewards and advantages, which Miles' own normalization would
    otherwise recompute over the 6 rewrites alone."""
    return [sample.reward[REWARD] for sample in samples], [sample.reward[ADVANTAGE] for sample in samples]


def convert_samples_to_train_data(args, samples: list[Sample]) -> dict[str, Any]:
    """`--custom-convert-samples-to-train-data-path`: Miles' own conversion with the stamped advantages, and the dump of
    what the loss reads per rewrite."""
    data = train_data_conversion.convert_samples_to_train_data(
        args,
        samples,
        metadata={},
        custom_convert_samples_to_train_data_func=None,
        custom_reward_post_process_func=post_process_rewards,
    )
    if args.promptrl_dump_dir is not None:
        _dump_train_data(args.promptrl_dump_dir, samples, data)
    return data


convert_samples_to_train_data.config_class = RefinerConvertConfig


def _dump_train_data(directory: str, samples: list[Sample], data: dict[str, Any]) -> None:
    rows = [
        {
            "sample_index": sample.index,
            "group_index": sample.group_index,
            "loss_tokens": int(sum(mask)),
            "train_advantage": advantage,
            **sample.metadata[PROMPTRL_KEY]["image"],
        }
        for sample, mask, advantage in zip(samples, data["loss_masks"], data["rewards"], strict=True)
    ]
    retained = [
        {"group_index": sample.group_index, **image}
        for sample in samples
        for image in sample.metadata[PROMPTRL_KEY].get("retained", [])
    ]
    # The converter is not told the rollout id; sample indices grow across rollouts, so the first one orders the files.
    first = min(sample.index for sample in samples)
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, f"samples_{first:09d}.json"), "w") as f:
        json.dump({"first_sample_index": first, "rewrites": rows, "retained": retained}, f, indent=1)


def log_rollout_data(rollout_id, args, samples: list[Sample], rollout_extra_metrics, rollout_time) -> bool:
    """`--custom-rollout-log-function-path`: the generation reward over every image of the step, which Fig. 5 plots,
    split by rewrites and original prompts, and the rewrites' format reward; Miles' own rollout metrics follow."""
    rewrites = [sample.metadata[PROMPTRL_KEY]["image"] for sample in samples if PROMPTRL_KEY in sample.metadata]
    if not rewrites:
        return False
    retained = [image for sample in samples for image in sample.metadata.get(PROMPTRL_KEY, {}).get("retained", [])]
    timings = [sample.metadata[PROMPTRL_KEY] for sample in samples if PROMPTRL_KEY in sample.metadata]
    metrics = {
        "rollout/promptrl/generation_mean": statistics.fmean(i[GENERATION] for i in rewrites + retained),
        "rollout/promptrl/generation_refined_mean": statistics.fmean(i[GENERATION] for i in rewrites),
        "rollout/promptrl/format_mean": statistics.fmean(i[FORMAT] for i in rewrites),
        "rollout/promptrl/reward_mean": statistics.fmean(i[REWARD] for i in rewrites + retained),
        "rollout/promptrl/num_images": float(len(rewrites) + len(retained)),
        "rollout/promptrl/render_secs_max": max(t["render_secs"] for t in timings),
        "rollout/promptrl/score_secs_max": max(t["score_secs"] for t in timings),
    }
    if retained:
        metrics["rollout/promptrl/generation_original_mean"] = statistics.fmean(i[GENERATION] for i in retained)
    metrics["rollout/step"] = compute_rollout_step(args, rollout_id)
    logger.info(f"promptrl rollout {rollout_id}: {json.dumps(metrics)}")
    tracking.log(args, metrics, step_key="rollout/step")
    return False
