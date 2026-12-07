import shlex
from argparse import Namespace
from types import SimpleNamespace

import pytest
from scripts import run_flux1_dev_flow_grpo_ocr as flux_recipe
from scripts import run_sd35_medium_flow_grpo_ocr as recipe
from tests.fast.fixtures.args_fixtures import _RESOLVED_AFTER_PARSING, parser_defaults

from miles.backends.fsdp_utils.arguments import FSDPArgs
from miles.backends.sglang_utils.sglang_api_client import WorkerType
from miles.utils.args.configs.diffusion import DiffusionConfig
from miles.utils.diffusion.arguments import (
    _HOOKS,
    validate_diffusion_args,
    validate_diffusion_batch_size,
    validate_diffusion_sglang_config,
)
from miles.utils.external_utils.command_utils import encode_pseudo_file


def _supported(**overrides):
    # The CLI defaults the validator really sees: fields derived after parsing (e.g. multi_lora) are absent.
    defaults = {k: v for k, v in parser_defaults().items() if k not in _RESOLVED_AFTER_PARSING}
    recipe = dict(
        train_backend="fsdp",
        colocate=True,
        router="miles",
        rollout_batch_size=8,
        n_samples_per_prompt=16,
        global_batch_size=64,
        hf_checkpoint="/models/stable-diffusion-3.5-medium",
        # An FSDP backend flag, absent from the shared parser's defaults.
        optimizer_cpu_offload=False,
        micro_batch_size=1,
        rm_type="ocr",
        eps_clip=1e-4,
    )
    return Namespace(**(defaults | vars(FSDPArgs()) | recipe | overrides))


def test_the_recipe_layout_passes_and_resolves_the_family_defaults():
    args = _supported()

    validate_diffusion_args(args)

    assert args.diffusion_model_family == "sd3"
    assert "attn.to_q" in args.diffusion_lora_target_modules


@pytest.mark.parametrize(
    "override,message",
    [
        (dict(train_backend="megatron"), "fsdp"),
        (dict(colocate=False), "colocate"),
        (dict(rollout_num_gpus_per_engine=2), "several GPUs"),
        (dict(router="sglang"), "router"),
        (dict(advantage_estimator="ppo"), "critic"),
        (dict(ref_load="/ref"), "reference"),
        (dict(use_kl_loss=True), "reference"),
        (dict(use_opd=True), "distillation"),
        (dict(fully_async=True), "async"),
        (dict(partial_rollout=True), "async"),
        (dict(rm_type="math"), "reward"),
        (dict(rm_type=None), "reward"),
        (dict(use_output_store=True), "output store"),
        (dict(object_store_backend="mooncake"), "Mooncake"),
        (dict(use_fault_tolerance=True), "fault tolerance"),
        (dict(delay_split_train_data_by_dp=True), "delay-split"),
        (dict(indep_dp=True), "independent"),
        (dict(lora_rank=8), "text LoRA"),
        (dict(multi_lora_n_adapters=2), "text LoRA"),
        (dict(true_on_policy_mode=True), "on-policy"),
        (dict(debug_rollout_only=True), "debug"),
        (dict(ci_test=True), "ci-test"),
        (dict(eps_clip=0.2), "explicitly"),
        (dict(loss_type="custom_loss"), "--loss-type other than the diffusion algorithms"),
        (dict(loss_type="sft_loss"), "--loss-type other than the diffusion algorithms"),
        (dict(use_dynamic_batch_size=True), "token-based batching"),
        (dict(use_dynamic_global_batch_size=True), "token-based batching"),
        (dict(micro_batch_size=8), "--micro-batch-size"),
        (dict(eps_clip_high=0.3), "asymmetric"),
        (dict(eps_clip_c=3.0), "dual-clip"),
        (dict(save_debug_rollout_data="/dump/{rollout_id}.pt"), "debug dumps"),
        (dict(save_debug_train_data="/dump/{rollout_id}_{rank}.pt"), "debug dumps"),
        (dict(dump_details="/dump"), "debug dumps"),
    ],
)
def test_each_unsupported_option_is_rejected_at_startup(override, message):
    with pytest.raises(ValueError, match=message):
        validate_diffusion_args(_supported(**override))


def test_an_upper_clip_equal_to_the_clip_is_symmetric():
    """Parsing gives --eps-clip-high the value of --eps-clip, which the DiT's symmetric clip already is."""
    validate_diffusion_args(_supported(eps_clip_high=1e-4))


def test_a_custom_reward_replaces_the_ocr_reward():
    validate_diffusion_args(_supported(rm_type=None, custom_rm_path="my.rewards.score"))


def test_a_text_run_rejects_the_image_reward():
    from tests.fast.fixtures.args_fixtures import parse_fsdp_test_config

    with pytest.raises(ValueError, match="--rm-type ocr"):
        parse_fsdp_test_config("--rm-type", "ocr")


def test_optimizer_cpu_offload_is_supported():
    validate_diffusion_args(_supported(optimizer_cpu_offload=True))


def test_model_kind_sets_its_hooks_and_leaves_rollout_logging_to_miles():
    args = _supported()

    validate_diffusion_args(args)

    assert {name: vars(args)[name] for name in _HOOKS} == _HOOKS
    assert args.custom_rollout_log_function_path is None


def test_the_diffusion_flags_hold_no_copy_of_the_ppo_clip_flags():
    assert not {"diffusion_clip_range", "diffusion_clip_grad"} & DiffusionConfig.model_fields.keys()


def test_a_parsed_diffusion_run_needs_an_explicit_eps_clip():
    from tests.fast.fixtures.args_fixtures import parse_fsdp_test_config

    with pytest.raises(ValueError, match="--eps-clip 0.2"):
        parse_fsdp_test_config("--model-kind", "diffusion")


def test_a_foreign_hook_is_rejected():
    with pytest.raises(ValueError, match="hooks"):
        validate_diffusion_args(_supported(rollout_function_path="miles.rollout.other.Fn"))


def _group(worker_type=WorkerType.REGULAR, num_gpus_per_engine=1, engine_kind="diffusion"):
    return SimpleNamespace(
        worker_type=worker_type, num_gpus_per_engine=num_gpus_per_engine, engine_kind=engine_kind, overrides={}
    )


def _model(name, groups, update_weights=True):
    return SimpleNamespace(name=name, server_groups=groups, update_weights=update_weights)


def test_a_frozen_sole_model_is_rejected():
    with pytest.raises(ValueError, match="update_weights"):
        validate_diffusion_sglang_config(SimpleNamespace(models=[_model("m", [_group()], update_weights=False)]))


def test_the_engine_layout_is_one_model_of_regular_single_gpu_groups():
    validate_diffusion_sglang_config(SimpleNamespace(models=[_model("m", [_group()])]))
    with pytest.raises(ValueError, match="exactly one model"):
        validate_diffusion_sglang_config(SimpleNamespace(models=[_model(n, [_group()]) for n in "ab"]))
    for group in (_group(WorkerType.PREFILL), _group(num_gpus_per_engine=2)):
        with pytest.raises(ValueError, match="regular single-GPU"):
            validate_diffusion_sglang_config(SimpleNamespace(models=[_model("m", [group])]))


def test_a_model_path_that_differs_from_the_checkpoint_freezes_the_model_and_is_rejected(tmp_path):
    from tests.fast.ray.rollout.conftest import make_sglang_config_yaml

    from miles.backends.sglang_utils.sglang_config import SglangConfig

    config_path = tmp_path / "sglang.yaml"
    config_path.write_text(
        make_sglang_config_yaml(
            model_path="/models/another-copy",
            server_groups=[{"worker_type": "regular", "num_gpus": 2, "num_gpus_per_engine": 1}],
        )
    )
    supported = _supported(sglang_config=str(config_path), rollout_num_gpus=2, actor_num_gpus_per_node=2)
    sglang, _ = SglangConfig.parse_args(Namespace(**(parser_defaults() | vars(supported))))

    assert sglang.models[0].update_weights is False
    with pytest.raises(ValueError, match="update_weights"):
        validate_diffusion_sglang_config(sglang)


def test_a_text_engine_group_is_rejected_in_a_diffusion_run():
    with pytest.raises(ValueError, match="engine_kind text"):
        validate_diffusion_sglang_config(SimpleNamespace(models=[_model("m", [_group(), _group(engine_kind="text")])]))


def _parse_diffusion_run(*argv, reward_pool_config=recipe._REWARD_POOL_CONFIG):
    from tests.fast.fixtures.args_fixtures import parse_fsdp_test_config

    pools = () if reward_pool_config is None else ("--reward-pool-config", encode_pseudo_file(reward_pool_config))
    return parse_fsdp_test_config(
        *("--model-kind", "diffusion", "--colocate", "--use-miles-router", "--rm-type", "ocr", "--eps-clip", "1e-4"),
        *("--hf-checkpoint", "/models/stable-diffusion-3.5-medium", "--actor-num-gpus-per-node", "2"),
        *("--rollout-batch-size", "8", "--n-samples-per-prompt", "16"),
        *pools,
        *argv,
    )


def test_a_parsed_diffusion_run_derives_its_batch_size_from_steps_per_rollout():
    assert _parse_diffusion_run("--num-steps-per-rollout", "2").global_batch_size == 64


@pytest.mark.parametrize(
    "override,flag",
    [
        (dict(custom_loss_function_path="my.loss"), "--custom-loss-function-path"),
        (dict(entropy_coef=0.01), "--entropy-coef"),
        (dict(use_tis=True), "--use-tis"),
        (dict(rollout_temperature=0.7), "--rollout-temperature"),
        (dict(rollout_max_response_len=64), "--rollout-max-response-len"),
        (dict(fp16=True), "--fp16.*--diffusion-forward-dtype"),
        (dict(attn_implementation="sdpa"), "--attn-implementation"),
        (dict(apply_chat_template=True), "--apply-chat-template"),
        (dict(multimodal_keys={"image": "img"}), "--multimodal-keys"),
        (dict(rollout_data_yaml_config="mix.yaml"), "--rollout-data-yaml-config"),
        (dict(multimodal_token_space_processing=True), "--multimodal-token-space-processing"),
        (dict(length_penalty_coeff=0.1), "--length-penalty-coeff"),
    ],
)
def test_a_text_flag_the_diffusion_path_never_reads_is_rejected(override, flag):
    with pytest.raises(ValueError, match=f"never reads: .*{flag}"):
        validate_diffusion_args(_supported(**override))


def test_a_parsed_fp16_run_is_pointed_at_the_diffusion_dtype():
    with pytest.raises(ValueError, match="--fp16.*--diffusion-forward-dtype"):
        _parse_diffusion_run("--global-batch-size", "64", "--fp16")


def test_a_parsed_length_penalty_run_is_rejected():
    with pytest.raises(ValueError, match="--length-penalty-coeff"):
        _parse_diffusion_run("--global-batch-size", "64", "--length-penalty-coeff", "0.1")


def test_the_shared_loop_save_sentinel_stays_accepted():
    config = _parse_diffusion_run(
        "--global-batch-size", "64", "--save", "/ckpts", "--save-trigger-sentinel", "/tmp/checkpoint-now"
    )

    assert config.save_trigger_sentinel == "/tmp/checkpoint-now"


def test_the_parsed_recipe_flags_pass_the_unread_flag_check():
    assert _parse_diffusion_run("--global-batch-size", "64").global_batch_size == 64


def test_a_step_count_that_does_not_divide_the_images_is_rejected():
    with pytest.raises(ValueError, match="num-steps-per-rollout must divide"):
        _parse_diffusion_run("--num-steps-per-rollout", "48")


def test_an_optimizer_batch_the_trainer_ranks_cannot_share_is_rejected():
    with pytest.raises(ValueError, match="multiple of the 2 trainer ranks"):
        _parse_diffusion_run("--rollout-batch-size", "3", "--n-samples-per-prompt", "2", "--global-batch-size", "3")


def test_a_sample_micro_batch_that_does_not_tile_a_rank_step_is_rejected():
    with pytest.raises(ValueError, match="--diffusion-micro-batch-size-sample 12 does not tile the 32 images"):
        _parse_diffusion_run("--global-batch-size", "64", "--diffusion-micro-batch-size-sample", "12")


@pytest.mark.parametrize("flag", ["--diffusion-micro-batch-size-sample", "--diffusion-micro-batch-size-tstep"])
@pytest.mark.parametrize("size", ["0", "-1"])
def test_a_non_positive_tile_dimension_is_rejected(flag, size):
    with pytest.raises(ValueError, match="must be positive"):
        _parse_diffusion_run("--global-batch-size", "64", flag, size)


def test_a_step_micro_batch_that_does_not_tile_the_built_in_sde_window_is_rejected():
    with pytest.raises(ValueError, match="--diffusion-micro-batch-size-tstep 3 does not tile the 10 SDE steps"):
        _parse_diffusion_run("--global-batch-size", "64", "--diffusion-micro-batch-size-tstep", "3")


def test_a_custom_step_strategy_keeps_its_window_check_for_run_time():
    args = _parse_diffusion_run(
        "--global-batch-size",
        "64",
        "--diffusion-micro-batch-size-tstep",
        "3",
        "--diffusion-step-strategy-path",
        "my.strategies.every_third_step",
    )

    assert args.diffusion_micro_batch_size_tstep == 3


@pytest.mark.parametrize("noise_level", ["0", "-0.1", "nan", "inf"])
def test_the_sde_noise_level_must_be_finite_and_positive(noise_level):
    with pytest.raises(ValueError, match="--diffusion-noise-level"):
        _parse_diffusion_run("--global-batch-size", "64", "--diffusion-noise-level", noise_level)


@pytest.mark.parametrize("global_batch_size,message", [(None, "num-steps-per-rollout"), (48, "must divide")])
def test_the_batch_size_must_be_set_and_divide_the_rollout(global_batch_size, message):
    with pytest.raises(ValueError, match=message):
        validate_diffusion_batch_size(_supported(global_batch_size=global_batch_size))


def test_a_text_run_rejects_the_diffusion_loss():
    from tests.fast.fixtures.args_fixtures import parse_fsdp_test_config

    with pytest.raises(ValueError, match="--loss-type flow_grpo is a diffusion algorithm"):
        parse_fsdp_test_config("--loss-type", "flow_grpo")


@pytest.mark.parametrize("argv", [(), ("--loss-type", "policy_loss"), ("--loss-type", "flow_grpo")])
def test_a_diffusion_run_trains_flow_grpo_by_default_or_by_name(argv):
    assert _parse_diffusion_run("--global-batch-size", "64", *argv).loss_type == "flow_grpo"


@pytest.mark.parametrize(
    "options",
    [
        ["--eval-num-gpus", "2"],
        ["--diffusion-eval-num-steps", "0"],
        ["--group-rm", "--eval-interval", "1"],
        ["--over-sampling-batch-size", "16"],
        ["--rollout-sample-filter-path", "miles.rollout.filter_hub.sample_filters.mask_truncated_zero_reward"],
        ["--recompute-logprobs-via-prefill"],
        ["--diffusion-microgroup-size", "0"],
        ["--disable-rollout-global-dataset"],
        ["--custom-generate-function-path", "miles.rollout.generate_hub.single_turn.generate"],
    ],
)
def test_the_cli_rejects_incompatible_shared_rollout_flags(options):
    with pytest.raises(ValueError, match=options[0]):
        _parse_diffusion_run("--global-batch-size", "64", *options)


def test_the_cli_accepts_the_diffusion_generate_hook_and_sample_submission():
    hook = _HOOKS["custom_generate_function_path"]
    config = _parse_diffusion_run(
        "--global-batch-size",
        "64",
        "--custom-generate-function-path",
        hook,
        "--rollout-submission-granularity",
        "sample",
    )
    assert config.custom_generate_function_path.path == hook
    assert config.rollout_submission_granularity == "sample"


def test_a_server_group_may_not_enable_engine_batching():
    group = _group()
    group.overrides["batching_max_size"] = 2
    with pytest.raises(ValueError, match="batching_max_size"):
        validate_diffusion_sglang_config(SimpleNamespace(models=[_model("m", [group])]))
    group.overrides["batching_max_size"] = 1
    validate_diffusion_sglang_config(SimpleNamespace(models=[_model("m", [group])]))


def test_the_cli_resolves_scheduled_diffusion_eval(tmp_path):
    path = str(tmp_path / "eval.jsonl")
    args = _parse_diffusion_run(
        "--global-batch-size",
        "64",
        "--eval-prompt-data",
        "ocr",
        path,
        "--eval-interval",
        "1",
        "--diffusion-eval-num-steps",
        "7",
    )
    assert args.eval_datasets[0].path == path
    assert args.diffusion_eval_num_steps == 7
    assert args.eval_function_path.path == args.rollout_function_path.path == _HOOKS["rollout_function_path"]


def test_a_full_parameter_flux_run_passes_and_derives_no_lora_targets():
    args = _supported(
        hf_checkpoint="/models/FLUX.1-dev", diffusion_lora_rank=0, diffusion_guidance_scale=3.5, diffusion_kl_beta=4e-3
    )

    validate_diffusion_args(args)

    assert args.diffusion_model_family == "flux" and args.diffusion_lora_target_modules is None


@pytest.mark.parametrize(
    "override, flag",
    [
        (dict(diffusion_lora_alpha=16), "--diffusion-lora-alpha"),
        (dict(diffusion_lora_init="kaiming-uniform"), "--diffusion-lora-init"),
        (dict(diffusion_lora_target_modules=["attn.to_q"]), "--diffusion-lora-target-modules"),
    ],
)
def test_a_full_parameter_run_rejects_the_lora_flags_it_never_reads(override, flag):
    with pytest.raises(ValueError, match=f"never reads: {flag}"):
        validate_diffusion_args(_supported(diffusion_lora_rank=0, **override))


def test_a_negative_lora_rank_is_rejected():
    with pytest.raises(ValueError, match="must be >= 0"):
        validate_diffusion_args(_supported(diffusion_lora_rank=-1))


@pytest.mark.parametrize(
    "override, message",
    [
        (dict(diffusion_guidance_scale=4.5), "embeds guidance 3.5"),
        (dict(diffusion_negative_prompt=" "), "no --diffusion-negative-prompt"),
    ],
)
def test_flux_takes_the_engines_embedded_guidance_and_no_negative_prompt(override, message):
    args = _supported(hf_checkpoint="/models/FLUX.1-dev", **({"diffusion_guidance_scale": 3.5} | override))

    with pytest.raises(ValueError, match=message):
        validate_diffusion_args(args)


def test_the_flux_recipe_argv_parses_and_passes_startup(monkeypatch):
    from tests.fast.fixtures.args_fixtures import parse_fsdp_test_config

    captured = {}
    backend = SimpleNamespace(execute_train=lambda train_args, **kwargs: captured.update(argv=train_args))
    monkeypatch.setattr(flux_recipe.ScriptArgs, "create_backend", lambda self: backend)
    flux_recipe.execute(flux_recipe.ScriptArgs(model_path="/models/FLUX.1-dev"))

    config = parse_fsdp_test_config(*shlex.split(captured["argv"]))

    assert config.diffusion_model_family == "flux" and config.diffusion_lora_rank == 0
    assert (config.diffusion_kl_std, config.diffusion_population_reward_std) == ("noise_std", True)
    assert config.global_batch_size == config.rollout_batch_size * config.n_samples_per_prompt == 64
    assert (config.diffusion_train_next_latent, config.diffusion_old_log_prob) == ("sampled", "trainer")
    assert config.raw_fsdp.lr_decay_style == "linear"


@pytest.mark.parametrize("num_rollout", [100, 500])
def test_the_flux_recipe_decays_the_lr_over_five_epochs_of_its_prompts_whatever_the_run_length(
    monkeypatch, num_rollout
):
    from tests.fast.fixtures.args_fixtures import parse_fsdp_test_config

    captured = {}
    backend = SimpleNamespace(execute_train=lambda train_args, **kwargs: captured.update(argv=train_args))
    monkeypatch.setattr(flux_recipe.ScriptArgs, "create_backend", lambda self: backend)
    flux_recipe.execute(flux_recipe.ScriptArgs(model_path="/models/FLUX.1-dev", num_rollout=num_rollout))

    config = parse_fsdp_test_config(*shlex.split(captured["argv"]))

    assert config.num_rollout == num_rollout
    assert config.raw_fsdp.lr_decay_iters == 5 * 2457 == 12_285


def test_a_trainer_old_log_prob_needs_one_optimizer_step_per_rollout():
    validate_diffusion_batch_size(_supported(diffusion_old_log_prob="trainer", global_batch_size=128))
    with pytest.raises(ValueError, match="one optimizer step per rollout"):
        validate_diffusion_batch_size(_supported(diffusion_old_log_prob="trainer", global_batch_size=64))
