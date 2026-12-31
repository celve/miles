import shlex
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from examples.experimental.cua_eval.osworld import run_cua_rl_qwen3_8_27b as launcher
from miles.rollout.agentic.worker.client import forwarded_env
from miles.rollout.filter_hub.common_filters import apply_preput_filters
from miles.rollout.generate_hub.agentic_tool_call import _worker_env_patterns
from miles.utils.arguments import parse_args_and_get_parser
from miles.utils.external_utils.model_args_utils import load_model_args
from miles.utils.misc import load_function
from miles.utils.types import Sample


def _validated(tmp_path, monkeypatch, **kwargs):
    config = launcher.ScriptArgs(
        model_dir=str(tmp_path), enable_thinking=False, agent_worker_url="http://localhost:26034", **kwargs
    )
    return _parse(config, monkeypatch)


def _parse(config, monkeypatch):
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **kw: (9, 0))
    monkeypatch.setattr("megatron.training.arguments.get_device_arch_version", lambda: 9)
    monkeypatch.setattr("miles.utils.arguments.load_hf_config", lambda _: SimpleNamespace(model_type="qwen3_5"))
    Path(config.ref_load).mkdir()
    model = shlex.split(load_model_args(config.megatron_model_type))
    argv = shlex.split(launcher._build_train_args(config))
    monkeypatch.setattr(sys, "argv", ["train.py", *model, *argv])
    args, _ = parse_args_and_get_parser()
    return args


@pytest.mark.parametrize("prompts", [16, 32])
def test_refill_and_two_step_geometry(tmp_path, monkeypatch, prompts):
    args = _validated(tmp_path, monkeypatch, rollout_batch_size=prompts)
    assert args.n_samples_per_prompt == 8
    assert args.rollout_shuffle and args.over_sampling_batch_size == 4
    assert args.num_steps_per_rollout == 2 and args.global_batch_size == prompts * 4
    assert not args.skip_actor_forward_only
    assert not args.use_rollout_logprobs
    dynamic_filter = load_function(args.dynamic_sampling_filter_path)
    group = [[Sample(reward=1.0)] for _ in range(8)]
    assert not apply_preput_filters(args, dynamic_filter, group).keep
    group[0][0].reward = 0.0
    assert apply_preput_filters(args, dynamic_filter, group).keep
    group[1][0].reward = None
    assert not apply_preput_filters(args, dynamic_filter, group).keep
    group[1][0].reward = 1.0
    group[2][0].status = Sample.Status.ABORTED
    assert not apply_preput_filters(args, dynamic_filter, group).keep


def test_importance_sampling_and_dual_clip(tmp_path, monkeypatch):
    args = _validated(tmp_path, monkeypatch)
    assert args.use_tis and args.tis_clip == 2.0
    assert args.eps_clip_c == 3.0


def test_reference_kl_and_symmetric_clip(tmp_path, monkeypatch):
    args = _validated(tmp_path, monkeypatch)
    assert args.use_kl_loss and args.kl_loss_coef == 0.01 and args.kl_loss_type == "low_var_kl"
    assert args.eps_clip == args.eps_clip_high == 0.2
    assert not args.zero_advantage_has_no_gradient


def test_session_caps_and_full_sampling_support(tmp_path, monkeypatch):
    args = _validated(tmp_path, monkeypatch)
    assert args.rollout_max_response_len == 2048
    assert args.session_fit_max_seq_len and args.max_seq_len == 131072
    assert (args.rollout_top_p, args.rollout_top_k) == (1.0, -1)
    assert not args.use_sampling_support_replay


def test_legacy_batch_and_optional_training_flags(tmp_path, monkeypatch):
    args = _validated(
        tmp_path,
        monkeypatch,
        rollout_batch_size=16,
        global_batch_size=64,
        n_samples_per_prompt=4,
        rollout_shuffle=False,
        drop_zero_std_groups=False,
        use_kl_loss=False,
        use_tis=False,
        eps_clip_high=0.28,
        session_fit_max_seq_len=False,
    )
    assert args.num_steps_per_rollout == 1
    assert not args.rollout_shuffle and not args.dynamic_sampling_filter_path
    assert not args.use_kl_loss and args.kl_loss_coef == 0
    assert not args.use_tis and args.eps_clip_high == 0.28
    assert not args.session_fit_max_seq_len


def test_cli_overrides_reach_worker_and_training(tmp_path, monkeypatch):
    import typer

    captured = []
    monkeypatch.setattr(launcher, "execute", captured.append)
    app = typer.Typer()
    app.command()(launcher.main)
    typer.main.get_command(app)(
        args=["--model-dir", str(tmp_path)]
        + shlex.split(
            "--skip-prepare --no-enable-thinking --no-structured-termination --rollout-max-response-len 1024 --max-steps 25 --rollout-batch-size 16 --num-steps-per-rollout 2 --global-batch-size 64 --kl-loss-coef 0.02 --eps-clip 0.1 --eps-clip-high 0.15 --eps-clip-c 4 --tis-clip 1.5"
        ),
        standalone_mode=False,
    )
    (config,) = captured
    args = _parse(config, monkeypatch)
    for key, value in launcher._extra_env_vars(config).items():
        monkeypatch.setenv(key, value)
    env = forwarded_env(_worker_env_patterns(args))
    assert env["CUA_RL_STRUCTURED_TERMINATION"] == env["CUA_RL_ENABLE_THINKING"] == "0"
    assert env["CUA_RL_MAX_TOKENS"] == str(args.rollout_max_response_len) == "1024"
    assert env["CUA_RL_MAX_STEPS"] == "25"
    assert (args.kl_loss_coef, args.eps_clip, args.eps_clip_high, args.eps_clip_c, args.tis_clip) == (
        0.02,
        0.1,
        0.15,
        4,
        1.5,
    )


def test_inconsistent_batch_is_rejected():
    with pytest.raises(ValueError, match="global-batch-size"):
        launcher.ScriptArgs(rollout_batch_size=16, num_steps_per_rollout=2, global_batch_size=128)
