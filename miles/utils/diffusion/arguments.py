"""Startup validation and derived defaults of `--model-kind diffusion` runs.

The diffusion path supports one layout: a single SD3 or FLUX.1 model, Flow-GRPO with the OCR reward or a custom
one, a LoRA adapter or every DiT weight on FSDP, colocated single-GPU engines and the synchronous loop. Everything
else is rejected here, before any worker starts, rather than failing inside one.
"""

import math

from miles.backends.fsdp_utils.arguments import FSDPArgs
from miles.backends.sglang_utils.sglang_api_client import WorkerType
from miles.backends.sglang_utils.sglang_config import EngineKind
from miles.rollout.rm_hub.ocr import OCR_POOL
from miles.router.backend import RouterKind
from miles.utils.args.configs.algo import AlgoConfig
from miles.utils.args.configs.backend_fields import TrainerBackendTraitConfig
from miles.utils.args.configs.data import DataConfig
from miles.utils.args.configs.diffusion import DiffusionConfig
from miles.utils.args.configs.reward_model import RewardModelRolloutOnlyConfig
from miles.utils.args.configs.reward_pool import RewardPoolConfig
from miles.utils.args.configs.rollout import RolloutRelatedConfig, RolloutRelatedRolloutOnlyConfig
from miles.utils.args.custom_function import CustomFunctionConfig
from miles.utils.diffusion.algorithms import ALGORITHMS

_HOOKS = {
    "rollout_function_path": "miles.rollout.diffusion_rollout.rollout_fn.DiffusionRolloutFn",
    "custom_generate_function_path": "miles.rollout.diffusion_rollout.generate.generate",
    "data_source_path": "miles.rollout.diffusion_rollout.data_source.DiffusionPromptDataSource",
    "custom_convert_samples_to_train_data_path": "miles.rollout.diffusion_rollout.conversion.convert_samples_to_train_data",
}

# (what is unsupported, whether this run asks for it)
_UNSUPPORTED = [
    ("a training backend other than --train-backend fsdp", lambda a: a.train_backend != "fsdp"),
    ("separate rollout GPUs: weights sync over CUDA IPC, so --colocate is required", lambda a: not a.colocate),
    (
        "engines spanning several GPUs (--rollout-num-gpus-per-engine > 1)",
        lambda a: a.rollout_num_gpus_per_engine != 1,
    ),
    ("a router other than --router miles", lambda a: a.router != RouterKind.MILES),
    ("an advantage estimator other than grpo, including a critic", lambda a: a.advantage_estimator != "grpo"),
    ("a token KL to a reference model (--use-kl-loss, --kl-coef)", lambda a: a.use_kl_loss or a.kl_coef != 0),
    ("on-policy distillation (--use-opd)", lambda a: a.use_opd),
    (
        "a dedicated checkpoint eval fleet (--eval-num-gpus); use the colocated engines for eval",
        lambda a: a.eval_num_gpus > 0,
    ),
    ("--group-rm with scheduled evaluation", lambda a: a.group_rm and a.eval_interval is not None),
    (
        "--diffusion-eval-num-steps < 1",
        lambda a: a.diffusion_eval_num_steps is not None and a.diffusion_eval_num_steps < 1,
    ),
    ("--diffusion-microgroup-size < 1", lambda a: a.diffusion_microgroup_size < 1),
    (
        "the output store or the Mooncake object store",
        lambda a: a.use_output_store or str(a.object_store_backend).lower().endswith("mooncake"),
    ),
    ("fault tolerance (--use-fault-tolerance)", lambda a: a.use_fault_tolerance),
    ("--delay-split-train-data-by-dp", lambda a: a.delay_split_train_data_by_dp),
    ("independent data parallelism (--indep-dp)", lambda a: a.indep_dp),
    (
        "the text LoRA stack (--lora-rank, --multi-lora); use --diffusion-lora-rank",
        lambda a: a.lora_rank > 0 or a.multi_lora_n_adapters > 0,
    ),
    ("routing replay or true on-policy mode", lambda a: a.use_rollout_routing_replay or a.true_on_policy_mode),
    ("--debug-train-only or --debug-rollout-only", lambda a: a.debug_train_only or a.debug_rollout_only),
    (
        f"a --loss-type other than the diffusion algorithms {sorted(ALGORITHMS)}",
        lambda a: a.loss_type not in ALGORITHMS,
    ),
    (
        "token-based batching (--use-dynamic-batch-size, --use-dynamic-global-batch-size); images are tiled by "
        "--diffusion-micro-batch-size-sample/-tstep into --global-batch-size steps",
        lambda a: a.use_dynamic_batch_size or a.use_dynamic_global_batch_size,
    ),
    (
        "--micro-batch-size: use --diffusion-micro-batch-size-sample and --diffusion-micro-batch-size-tstep",
        lambda a: a.micro_batch_size != TrainerBackendTraitConfig.model_fields["micro_batch_size"].default,
    ),
    (
        "asymmetric or dual-clip PPO (--eps-clip-high, --eps-clip-c); --eps-clip sets the symmetric ratio clip",
        lambda a: a.eps_clip_high not in (None, a.eps_clip) or a.eps_clip_c is not None,
    ),
]

# What the diffusion rollout cannot do; a diffusion policy of a multi policy run has the run's own rollout instead.
_UNSUPPORTED_ROLLOUT = [
    # In a multi policy run --ref-load is the text policy's; the DiT keeps its own frozen reference either way.
    ("a separate reference model (--ref-load)", lambda a: a.ref_load is not None),
    ("fully async or partial rollout", lambda a: a.fully_async or a.partial_rollout),
    ("--over-sampling-batch-size without diffusion engine abort", lambda a: a.over_sampling_batch_size is not None),
    (
        "--rollout-sample-filter-path, which marks samples the diffusion converter cannot skip",
        lambda a: a.rollout_sample_filter_path is not None,
    ),
    (
        "--recompute-logprobs-via-prefill, which requires text token log-probs",
        lambda a: a.recompute_logprobs_via_prefill,
    ),
    ("--disable-rollout-global-dataset, which the shared rollout requires", lambda a: not a.rollout_global_dataset),
    (
        "a reward other than --rm-type ocr or a --custom-rm-path",
        lambda a: a.custom_rm_path is None and a.rm_type != "ocr",
    ),
    ("--ci-test: its version readback and sample-ownership audit read token fields", lambda a: a.ci_test),
    (
        "debug dumps (--save-debug-rollout-data, --save-debug-train-data, --dump-details)",
        lambda a: a.save_debug_rollout_data is not None
        or a.save_debug_train_data is not None
        or a.dump_details is not None,
    ),
]


# Text-training and text-sampling flags the diffusion path never reads (the ones above have their own messages);
# each must keep its default, or the run would silently differ from what was asked.
_UNREAD = {
    AlgoConfig: sorted(
        AlgoConfig.model_fields.keys()
        - {"eps_clip", "advantage_estimator", "ref_load", "kl_coef", "use_kl_loss", "eps_clip_high", "eps_clip_c"}
        # Selects the diffusion algorithm, which validates the flags it reads and those it does not.
        - {"loss_type"}
        - {"use_rollout_routing_replay"}
        # Derived from --advantage-estimator after parsing, which the grpo check above already pins.
        - {"use_critic"}
        # Read by the shared train loop (train.py), which saves through the diffusion actor's checkpointing.
        - {"save_trigger_sentinel"}
    ),
    RolloutRelatedConfig: [
        "rollout_temperature",
        "rollout_top_p",
        "rollout_top_k",
        "rollout_max_response_len",
        "rollout_top_logprobs_num",
        "custom_agent_function_path",
        "rollout_data_postprocess_path",
    ],
    DataConfig: [
        # --apply-chat-template-kwargs only acts with --apply-chat-template, and its parser default is not the model's.
        *("apply_chat_template", "chat_template_path"),
        *("multimodal_keys", "tool_key"),
        # The mixer replaces --data-source-path after this validation runs, which would drop the diffusion prompts.
        *("rollout_data_yaml_config", "rollout_data_reset_on_load"),
        *("multimodal_token_space_processing", "shared_media_dir"),
    ],
    # The text converter applies this token-length penalty; the diffusion converter has no tokens to penalize.
    RewardModelRolloutOnlyConfig: ["length_penalty_coeff", "length_penalty_min_tokens"],
    RolloutRelatedRolloutOnlyConfig: [
        "max_seq_len",
        "rollout_max_prompt_len",
        "rollout_stop",
        "rollout_stop_token_ids",
        "buffer_filter_path",
    ],
}
_UNREAD_DEFAULTS = {
    **{
        name: config.model_fields[name].get_default(call_default_factory=True)
        for config, names in _UNREAD.items()
        for name in names
    },
    # The text FSDP trainer's precision, attention and kernel options; the DiT takes its own.
    **{
        name: vars(FSDPArgs())[name]
        for name in (
            *("fp16", "bf16", "keep_fp32_master", "attn_implementation"),
            *("kernel_backend", "kernel_mapping_path", "kernel_strict"),
        )
    },
}
_PRECISION_FLAGS = {"--fp16", "--bf16", "--keep-fp32-master"}
_BUILT_IN_STEP_STRATEGY = DiffusionConfig.model_fields["diffusion_step_strategy_path"].default


def validate_diffusion_args(args, *, owns_rollout: bool = True) -> None:
    """`owns_rollout` is false for a diffusion policy of a multi policy run, whose rollout, hooks and text flags
    are the run's own; only the trainer's rules apply to it then."""
    # Miles' default text loss names no diffusion algorithm; Flow-GRPO is the diffusion default.
    if args.loss_type == AlgoConfig.model_fields["loss_type"].default:
        args.loss_type = "flow_grpo"
    algorithm = ALGORITHMS.get(args.loss_type)
    checks = (
        _UNSUPPORTED + (_UNSUPPORTED_ROLLOUT if owns_rollout else []) + (algorithm.unsupported if algorithm else [])
    )
    unsupported = [what for what, requested in checks if requested(args)]
    if unsupported:
        raise ValueError("--model-kind diffusion does not support: " + "; ".join(unsupported))
    if owns_rollout:
        _check_unread_flags(args)
        _derive_hooks(args)
    if args.diffusion_lora_rank < 0 or args.diffusion_num_sde_steps <= 0:
        raise ValueError(
            "--diffusion-lora-rank must be >= 0 (0 trains every DiT weight) and --diffusion-num-sde-steps positive"
        )
    if args.diffusion_lora_rank == 0:
        lora_flags = [
            f"--{name.replace('_', '-')}"
            for name in ("diffusion_lora_alpha", "diffusion_lora_init", "diffusion_lora_target_modules")
            if vars(args)[name] != DiffusionConfig.model_fields[name].default
        ]
        if lora_flags:
            raise ValueError(
                "--diffusion-lora-rank 0 trains every DiT weight and never reads: " + ", ".join(lora_flags)
            )
    # The SDE log-prob divides by the noise's standard deviation, which scales with this level.
    if not (math.isfinite(args.diffusion_noise_level) and args.diffusion_noise_level > 0):
        raise ValueError(f"--diffusion-noise-level must be finite and positive, got {args.diffusion_noise_level}")

    # Local: shared code reaches into the trainer package only from inside a function (tests/fast/utils/diffusion/test_layout.py).
    from miles.backends.fsdp_utils.diffusion.pipeline_config import get_train_pipeline_config, resolve_model_family

    if args.diffusion_model_family is None:
        args.diffusion_model_family = resolve_model_family(args.hf_checkpoint)
    family = get_train_pipeline_config(args.diffusion_model_family)
    if args.diffusion_lora_rank > 0 and args.diffusion_lora_target_modules is None:
        args.diffusion_lora_target_modules = family.lora_target_modules
    if family.embedded_guidance_scale is not None:
        # The engine embeds its own configured scale and would run true CFG on a negative prompt.
        if args.diffusion_negative_prompt is not None:
            raise ValueError(f"{family.model_family} embeds its guidance and takes no --diffusion-negative-prompt")
        if args.diffusion_guidance_scale != family.embedded_guidance_scale:
            raise ValueError(
                f"{family.model_family}'s engine embeds guidance {family.embedded_guidance_scale}; "
                f"--diffusion-guidance-scale {args.diffusion_guidance_scale} would train on a different input"
            )


def _check_unread_flags(args) -> None:
    unread = [
        f"--{name.replace('_', '-')}" for name, default in _UNREAD_DEFAULTS.items() if vars(args)[name] != default
    ]
    if unread:
        hint = "; set precision with --diffusion-forward-dtype" if _PRECISION_FLAGS & set(unread) else ""
        raise ValueError(
            f"--model-kind diffusion with --loss-type {args.loss_type} never reads: " + ", ".join(unread) + hint
        )


def validate_diffusion_batch_size(args) -> None:
    """Run once `--num-steps-per-rollout` has been turned into `--global-batch-size`."""
    num_images = args.rollout_batch_size * args.n_samples_per_prompt
    if args.global_batch_size is None:
        raise ValueError("--model-kind diffusion needs --global-batch-size or --num-steps-per-rollout")
    # The derivation floor-divides, so a non-dividing step count would silently train a different number of steps.
    if args.num_steps_per_rollout is not None and num_images % args.num_steps_per_rollout:
        raise ValueError("--num-steps-per-rollout must divide --rollout-batch-size x --n-samples-per-prompt")
    if num_images % args.global_batch_size:
        raise ValueError("--global-batch-size must divide --rollout-batch-size x --n-samples-per-prompt")
    if args.diffusion_old_log_prob == "trainer" and args.global_batch_size != num_images:
        # Past the first step the policy has moved, and the trainer's forward is no longer the rollout policy's.
        raise ValueError(
            "--diffusion-old-log-prob trainer needs one optimizer step per rollout: --global-batch-size "
            f"{args.global_batch_size} must equal --rollout-batch-size x --n-samples-per-prompt ({num_images})"
        )
    # FSDP is pure data parallel: each rank takes every dp-th image and trains its share of each step's batch.
    dp_size = args.actor_num_nodes * args.actor_num_gpus_per_node
    if args.global_batch_size % dp_size:
        raise ValueError(
            f"--global-batch-size {args.global_batch_size} must be a multiple of the {dp_size} trainer ranks"
        )
    sample_tile, step_tile = args.diffusion_micro_batch_size_sample, args.diffusion_micro_batch_size_tstep
    if sample_tile <= 0 or step_tile <= 0:
        raise ValueError("--diffusion-micro-batch-size-sample and --diffusion-micro-batch-size-tstep must be positive")
    images_per_rank_step = args.global_batch_size // dp_size
    if images_per_rank_step % min(sample_tile, images_per_rank_step):
        raise ValueError(
            f"--diffusion-micro-batch-size-sample {sample_tile} does not tile the "
            f"{images_per_rank_step} images each trainer rank takes per optimizer step"
        )
    # The built-in SDE window trains --diffusion-num-sde-steps steps per image; a custom strategy's window is only
    # known when it runs, where the trainer's tiler checks it.
    window = args.diffusion_num_sde_steps
    if args.diffusion_step_strategy_path == _BUILT_IN_STEP_STRATEGY and window % min(step_tile, window):
        raise ValueError(
            f"--diffusion-micro-batch-size-tstep {step_tile} does not tile the {window} SDE steps of each image"
        )


def _derive_hooks(args) -> None:
    """`--model-kind diffusion` sets its four hooks; an explicit different one is an error."""
    default_source = DataConfig.model_fields["data_source_path"].default.path
    wrong = {}
    for name, hook in _HOOKS.items():
        value = vars(args)[name]
        path = value.path if isinstance(value, CustomFunctionConfig) else value
        if path is None or (name == "data_source_path" and path == default_source):
            vars(args)[name] = hook
        elif path != hook:
            wrong[f"--{name.replace('_', '-')}"] = path
    if wrong:
        raise ValueError(f"--model-kind diffusion sets its own hooks {_HOOKS}; got {wrong}")


def validate_diffusion_sglang_config(sglang) -> None:
    """One model served by regular single-GPU engine groups: the trainer syncs one DiT into one engine kind."""
    if len(sglang.models) != 1:
        raise ValueError(f"--model-kind diffusion serves exactly one model, got {[m.name for m in sglang.models]}")
    validate_trained_diffusion_model(sglang.models[0])


def validate_trained_diffusion_model(model) -> None:
    """The engines a diffusion trainer syncs its DiT into, whether it is the run's one policy or one of several."""
    if not model.update_weights:
        # A frozen model's engines get no LoRA sync, yet every weight version would still be published.
        raise ValueError("--model-kind diffusion trains its one model, so that model needs update_weights: true")
    for group in model.server_groups:
        if group.engine_kind != EngineKind.DIFFUSION:
            raise ValueError("--model-kind diffusion serves its model from diffusion engines, not engine_kind text")
        if group.worker_type != WorkerType.REGULAR or group.num_gpus_per_engine != 1:
            raise ValueError(
                f"--model-kind diffusion serves regular single-GPU engine groups, got {group.worker_type.value} "
                f"with {group.num_gpus_per_engine} GPUs per engine"
            )
        if int(group.overrides.get("batching_max_size") or 1) > 1:
            raise ValueError(
                "--model-kind diffusion uses client batching and requires server-group batching_max_size <= 1"
            )


def validate_diffusion_reward_pools(args, reward_pools: list[RewardPoolConfig]) -> None:
    """`--rm-type ocr` scores on the `ocr` reward pool, which only `--reward-pool-config` starts."""
    if args.custom_rm_path is None and args.rm_type == OCR_POOL and OCR_POOL not in {p.name for p in reward_pools}:
        raise ValueError(
            "--rm-type ocr scores on a reward pool named ocr: declare it in --reward-pool-config with scorer_path "
            "miles.rollout.rm_hub.ocr.OcrBatchScorer"
        )
