"""Diffusion training on the shared per-sample inference rollout."""

from argparse import Namespace
from collections.abc import Collection
from typing import Any

from miles.rollout.base_types import (
    RolloutFnConstructorInput,
    RolloutFnInput,
    RolloutFnOutput,
    RolloutFnTrainInput,
    RolloutFnTrainOutput,
)
from miles.rollout.diffusion_rollout.client import ImageClient
from miles.rollout.diffusion_rollout.data_source import read_eval_prompts
from miles.rollout.diffusion_rollout.generate import use_image_client
from miles.rollout.inference_rollout.inference_rollout_common import InferenceRolloutFn, RolloutGenerationHooks
from miles.rollout.rm_hub.ocr import OCR_POOL
from miles.utils.eval_config import EvalDatasetConfig

# Built-in rewards that score on a reward pool of the same name.
_POOLED_REWARDS = (OCR_POOL,)


class DiffusionRolloutFn(InferenceRolloutFn):
    def __init__(self, input: RolloutFnConstructorInput) -> None:
        # A global custom reward replaces every built-in reward, including prompt overrides.
        if input.args.custom_rm_path is None:
            _check_selected_rewards_have_pools(
                _selected_rm_types(input.args, input.data_source), declared=input.reward_pools.keys()
            )
        super().__init__(input)
        self.client = ImageClient(input.args, self.state.reward_kwargs)

    def generation_hooks(self) -> RolloutGenerationHooks:
        return RolloutGenerationHooks(
            sampling_params=build_sampling_params,
            load_tokenizer=False,
            engine_abort=False,
            eval_prompts=read_eval_prompts,
            eval_sampling_params=build_eval_sampling_params,
            eval_seed_key="seed",
            retry_group_reward_errors=False,
        )

    async def __call__(self, input: RolloutFnInput) -> RolloutFnOutput:
        with use_image_client(self.client):
            return await super().__call__(input)

    async def _call_train(self, input: RolloutFnTrainInput) -> RolloutFnTrainOutput:
        self.client.dispatcher.reset(index_offset=self.data_source.sample_index_offset)
        output = await super()._call_train(input)
        for group in output.samples:
            for sample in group:
                sample.diffusion.rollout_id = input.rollout_id
        return output

    async def dispose(self) -> None:
        await self.client.dispose()


def _selected_rm_types(args: Namespace, data_source) -> set[str]:
    """The launch reward and every reward a prompt's metadata `rm_type` overrides it with."""
    overrides = {
        str(metadata.get("rm_type")).strip() for _, metadata, _ in data_source.dataset if metadata.get("rm_type")
    }
    return {args.rm_type} | overrides


def _check_selected_rewards_have_pools(rm_types: set[str], *, declared: Collection[str]) -> None:
    """Reward pools start at launch, before the prompts are read, so every built-in reward a prompt selects must have
    been declared."""
    if missing := sorted((rm_types & set(_POOLED_REWARDS)) - set(declared)):
        raise ValueError(
            f"prompts select the {', '.join(missing)} reward, whose pool this run does not start; declare it in "
            "--reward-pool-config"
        )


def build_sampling_params(args: Namespace) -> dict[str, Any]:
    """Static fields of the ``POST /rollout/generate`` body for training rollouts."""
    return _image_params(args) | {
        "rollout": True,
        "rollout_sde_type": "sde",
        "rollout_noise_level": args.diffusion_noise_level,
        "rollout_log_prob_no_const": False,
        "rollout_debug_mode": args.diffusion_train_next_latent == "sampled",
        "rollout_return_denoising_env": True,
        "rollout_return_dit_trajectory": True,
    }


def build_eval_sampling_params(args: Namespace, dataset_cfg: EvalDatasetConfig) -> dict[str, Any]:
    return _image_params(args) | {
        "rollout": False,
        "num_inference_steps": args.diffusion_eval_num_steps or args.diffusion_num_steps,
        "rollout_return_denoising_env": False,
        "rollout_return_dit_trajectory": False,
    }


def _image_params(args: Namespace) -> dict[str, Any]:
    params: dict[str, Any] = {
        "generator_device": "cuda",
        "width": args.diffusion_width,
        "height": args.diffusion_height,
        "num_inference_steps": args.diffusion_num_steps,
        "guidance_scale": args.diffusion_guidance_scale,
        "true_cfg_scale": None,
        # One image per sample, returned in the dtype the engine decoded it in.
        "rollout_video_dtype": "keep",
        "num_frames": 1,
        "extra_sampling_params": {"quality": args.diffusion_quality},
    }
    if args.diffusion_negative_prompt is not None:
        params["negative_prompt"] = args.diffusion_negative_prompt
    return params
