"""The launcher's argv, parsed by Miles: `llmi_grpo.sh`'s settings, the judges and image engines behind Miles' router."""

import shlex
import subprocess
from types import SimpleNamespace

import pytest
import torch
from examples.experimental.llmi.reward import LlmiLogConfig, LlmiRewardConfig
from examples.experimental.llmi.run_qwen3_4b_llmi import (
    ScriptArgs,
    _download_models_command,
    _train_args,
    execute,
    prepare,
)
from tests.fast.fixtures.args_fixtures import parse_megatron_test_config
from transformers import Qwen3Config

from miles.backends.megatron_utils.model import get_optimizer_param_scheduler
from miles.backends.sglang_utils.sglang_config import EngineKind, ModelRole
from miles.utils.args.trainer_utils import compute_trainer_config
from miles.utils.external_utils.command_utils.common import substitute_placeholders


def _parse(tmp_path, monkeypatch, **script_args):
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    Qwen3Config(
        hidden_size=128,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_hidden_layers=1,
        intermediate_size=256,
        head_dim=64,
        rms_norm_eps=1e-5,
        tie_word_embeddings=True,
    ).save_pretrained(tmp_path / "Qwen3-4B-Instruct-2507")
    (tmp_path / "Qwen3-4B-Instruct-2507_torch_dist").mkdir(exist_ok=True)
    args = ScriptArgs(run_id="test", model_dir=str(tmp_path), **script_args)
    return parse_megatron_test_config("--ffn-hidden-size", "256", *shlex.split(_train_args(args)))


@pytest.fixture
def config(monkeypatch, tmp_path):
    return _parse(tmp_path, monkeypatch)


def test_the_grpo_settings_are_llmi_grpo_sh(config):
    assert (config.rollout_batch_size, config.n_samples_per_prompt, config.global_batch_size) == (32, 8, 256)
    assert config.num_epoch == 1 and config.rollout_shuffle
    assert (config.rollout_temperature, config.rollout_top_p, config.rollout_top_k) == (1.0, 1.0, -1)
    assert config.rollout_max_response_len == 24576 and config.rollout_skip_special_tokens
    assert config.advantage_estimator == "grpo" and config.grpo_std_normalization
    assert (config.eps_clip, config.eps_clip_high, config.eps_clip_c) == (0.2, 0.2, 10.0)
    assert not config.use_kl_loss and config.kl_coef == 0.0 and config.entropy_coef == 0.0
    assert not config.use_tis
    megatron = config.raw_megatron.base_args
    assert megatron["calculate_per_token_loss"]
    assert (megatron["lr"], megatron["min_lr"], megatron["lr_decay_style"]) == (1e-6, 1e-8, "cosine")
    assert (megatron["lr_warmup_iters"], megatron["weight_decay"], megatron["clip_grad"]) == (5, 0.1, 1.0)
    assert (megatron["adam_beta1"], megatron["adam_beta2"], megatron["adam_eps"]) == (0.9, 0.999, 1e-8)
    assert megatron["recompute_granularity"] == "full"


def test_the_test_set_is_evaluated_greedily_every_10_steps(config):
    (dataset,) = config.eval_datasets
    assert dataset.name == "llmi_test" and dataset.path.endswith("/llmi/test.jsonl")
    assert (dataset.n_samples_per_eval_prompt, dataset.temperature, dataset.max_response_len) == (1, 0.0, 24576)
    assert config.eval_interval == 10 and not config.skip_eval_before_train


def test_the_prompts_are_chat_messages_with_their_metadata(config):
    assert config.prompt_data.endswith("/llmi/train.jsonl")
    assert (config.input_key, config.metadata_key, config.apply_chat_template) == ("prompt", "metadata", True)


def test_the_reward_and_log_hooks_get_their_settings(config):
    assert config.custom_rm_path.path == "examples.experimental.llmi.reward.llmi_rm"
    assert config.custom_rm_path.config == LlmiRewardConfig(
        llmi_diffusion_max_concurrency=7,
        llmi_edit_max_concurrency=1,
        llmi_code_python="/root/datasets/llmi/code-venv/bin/python",
    )
    for hook in (config.custom_rollout_log_function_path, config.custom_eval_rollout_log_function_path):
        assert hook.config == LlmiLogConfig(llmi_sample_log="/root/shared_data/test/samples")
    assert not config.group_rm


def test_the_judges_and_image_engines_are_frozen_models_behind_miles_router(config, tmp_path):
    policy, mllm, llm, diffusion, edit = config.sglang.models
    assert policy.name == "policy" and policy.update_weights
    for judge, gpus, path in ((mllm, 4, "Qwen2.5-VL-72B-Instruct"), (llm, 8, "Qwen3-235B-A22B-Instruct-2507")):
        assert judge.role == ModelRole.REWARD and judge.update_weights is False
        (group,) = judge.server_groups
        assert (group.num_gpus_per_engine, group.model_path) == (gpus, f"{tmp_path}/{path}")
        assert group.overrides["context_length"] == 32768
    for engine, model_id in ((diffusion, "Qwen-Image"), (edit, "Qwen-Image-Edit")):
        (group,) = engine.server_groups
        assert group.engine_kind == EngineKind.DIFFUSION and engine.update_weights is False
        assert group.overrides["model_id"] == model_id and group.overrides["text_encoder_cpu_offload"] is False
    assert config.router == "miles" and config.pin_rollout_manager_to_head


def test_the_job_fills_three_nodes(config):
    assert config.rollout_num_gpus == 22 and config.actor_num_gpus_per_node == 2 and not config.colocate
    assert config.num_gpus_per_node == 8


def test_a_judge_across_a_node_boundary_is_refused():
    with pytest.raises(AssertionError, match="mllm_judge.*node boundary"):
        ScriptArgs(train_gpus=4, policy_gpus=2, diffusion_gpus=5)


def test_a_layout_that_does_not_fill_the_nodes_is_refused():
    with pytest.raises(AssertionError, match="needs 23 GPUs"):
        ScriptArgs(diffusion_gpus=6)


def test_a_short_run_and_saved_images_reach_the_run(monkeypatch, tmp_path):
    config = _parse(tmp_path, monkeypatch, num_rollout=2, save_images=True)

    assert config.num_rollout == 2
    assert config.custom_rm_path.config.llmi_image_dir == "/root/shared_data/test/images"


def test_a_short_run_keeps_the_epochs_lr_schedule(monkeypatch, tmp_path):
    config = _parse(tmp_path, monkeypatch, num_rollout=2)
    args = compute_trainer_config(config, config.raw_megatron.trainers[0])
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=1e-6)

    scheduler = get_optimizer_param_scheduler(args=args, optimizer=optimizer)

    assert scheduler.lr_decay_steps == 67 * 256 and scheduler.lr_warmup_steps == 5 * 256
    assert optimizer.param_groups[0]["lr"] == 0.0


def _backend(monkeypatch, **calls) -> SimpleNamespace:
    backend = SimpleNamespace(**calls)
    monkeypatch.setattr(ScriptArgs, "create_backend", lambda self: backend)
    return backend


def test_prepare_converts_the_data_and_builds_the_code_venv(monkeypatch):
    monkeypatch.setenv("MILES_SCRIPT_EXTERNAL_RAY", "1")
    conversions, commands, everywhere = [], [], []
    _backend(
        monkeypatch,
        exec_command_cpu=commands.append,
        exec_command_multi_node=lambda cmd, num_nodes: everywhere.append((cmd, num_nodes)),
        convert_checkpoint=lambda **kw: conversions.append(kw),
    )

    prepare(ScriptArgs(model_dir="/m", data_dir="/d"))

    (conversion,) = conversions
    assert (conversion["hf_checkpoint"], conversion["num_gpus_per_node"]) == ("/m/Qwen3-4B-Instruct-2507", 2)
    assert [num_nodes for _, num_nodes in everywhere] == [3]
    assert any("make_data /d/llmi/train/test.parquet /d/llmi/test.jsonl" in c for c in commands)
    assert any(
        "pip install -q 'matplotlib<3.11' 'pandas<3' 'seaborn==0.13.2' 'numpy<2' scipy pillow" in c for c in commands
    )


def test_each_node_downloads_the_models_its_engines_load(tmp_path):
    (tmp_path / "hf").write_text('#!/bin/sh\necho "$2" >> "$(dirname "$0")/downloads"\n')
    (tmp_path / "hf").chmod(0o755)
    command = _download_models_command(ScriptArgs(model_dir=str(tmp_path / "m")))

    downloads = {}
    for node in range(3):
        (tmp_path / "downloads").write_text("")
        node_command = substitute_placeholders(command, node_rank=str(node), nnodes="3", master_addr="h", node_ip="n")
        subprocess.run(["bash", "-c", node_command], check=True, env={"PATH": f"{tmp_path}:/usr/bin:/bin"})
        downloads[node] = (tmp_path / "downloads").read_text().split()

    assert downloads == {
        0: ["Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen2.5-VL-72B-Instruct"],
        1: ["Qwen/Qwen3-235B-A22B-Instruct-2507"],
        2: ["Qwen/Qwen-Image", "Qwen/Qwen-Image-Edit"],
    }


@pytest.mark.parametrize("entrypoint", [prepare, execute])
def test_a_launch_without_a_joined_cluster_is_refused(monkeypatch, entrypoint):
    monkeypatch.delenv("MILES_SCRIPT_EXTERNAL_RAY", raising=False)
    _backend(monkeypatch, exec_command_cpu=print, exec_command_multi_node=print, execute_train=print)

    with pytest.raises(AssertionError, match="MILES_SCRIPT_EXTERNAL_RAY=1"):
        entrypoint(ScriptArgs())


def test_ray_is_stopped_gracefully_by_default():
    assert ScriptArgs().graceful_ray_stop


def test_the_search_key_reaches_the_job_only_when_set(monkeypatch):
    from examples.experimental.llmi import run_qwen3_4b_llmi

    monkeypatch.delenv("SERP_API_KEY", raising=False)
    assert run_qwen3_4b_llmi._search_key_env() == {}
    monkeypatch.setenv("SERP_API_KEY", "k")
    assert run_qwen3_4b_llmi._search_key_env() == {"SERP_API_KEY": "k"}
