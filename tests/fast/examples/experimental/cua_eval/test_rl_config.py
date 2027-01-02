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
    backend = config.create_backend()
    submitted = []
    monkeypatch.setattr(config, "create_backend", lambda: backend)
    monkeypatch.setattr(backend, "exec_command_cpu", lambda *a: None)
    monkeypatch.setattr(backend, "_execute_train_inner", lambda request, **kw: submitted.append(request.train_args))
    launcher.execute(config)
    argv = shlex.split(submitted[0])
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
        calculate_per_token_loss=False,
        eps_clip_high=0.28,
        session_fit_max_seq_len=False,
    )
    assert args.num_steps_per_rollout == 1
    assert not args.rollout_shuffle and not args.dynamic_sampling_filter_path
    assert not args.use_kl_loss and args.kl_loss_coef == 0
    assert not args.use_tis and args.eps_clip_high == 0.28
    assert args.raw_megatron.base_args["calculate_per_token_loss"] is False
    assert not args.session_fit_max_seq_len


def test_cli_overrides_reach_worker_and_training(tmp_path, monkeypatch):
    import typer

    captured = []
    app = typer.Typer()
    app.command()(launcher.main)
    with monkeypatch.context() as cli:
        cli.setattr(launcher, "execute", captured.append)
        typer.main.get_command(app)(
            args=["--model-dir", str(tmp_path)]
            + shlex.split(
                "--skip-prepare --max-desktops 128 --mm-preprocess-cache-dir /scratch/cache "
                "--reset-settle-seconds 9 --eval-settle-seconds 4 "
                "--no-enable-thinking --no-structured-termination --no-calculate-per-token-loss "
                "--rollout-max-response-len 1024 --max-steps 25 "
                "--rollout-batch-size 16 --num-steps-per-rollout 2 --global-batch-size 64 "
                "--kl-loss-coef 0.02 --eps-clip 0.1 --eps-clip-high 0.15 --eps-clip-c 4 --tis-clip 1.5"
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
    assert env["CUA_RL_MAX_DESKTOPS"] == "128"
    assert args.sglang.actor_value("token_space_preprocess_cache_dir") == f"/scratch/cache/{args.run_uuid}_mm_cache"
    assert args.custom_checkpointer_path is not None
    assert args.run_uuid != launcher.ScriptArgs(mm_preprocess_cache_dir="/scratch/cache").run_uuid
    assert env["CUA_RL_RESET_SETTLE_SECONDS"] == "9"
    assert env["CUA_RL_EVAL_SETTLE_SECONDS"] == "4"
    assert args.raw_megatron.base_args["calculate_per_token_loss"] is False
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


def test_training_preprocessing_and_log_probs(tmp_path, monkeypatch):
    from miles.backends.training_utils.data.token_space_media_process import RolloutEngineProcessorArgs

    config = launcher.ScriptArgs(model_dir=str(tmp_path))
    args = _parse(config, monkeypatch)
    assert launcher._extra_env_vars(config)["CUA_RL_MAX_DESKTOPS"] == "64"
    assert args.trainer_mm_processor_worker_num == 4 and not args.trainer_mm_build_whole_round
    assert args.sglang.actor_value("enable_token_space_preprocess_cache")
    assert args.sglang.actor_value("token_space_preprocess_cache_trust_url")
    assert args.sglang.actor_value("mm_preprocess_cache_size_mb") == 8192
    processor = RolloutEngineProcessorArgs.from_sglang_config(args.sglang, hf_checkpoint=args.hf_checkpoint)
    assert processor.token_space_preprocess_cache_dir is None
    assert args.custom_checkpointer_path is None
    assert "--sglang-token-space-preprocess-cache-dir" not in sys.argv
    assert args.log_probs_backend == "fused_lm_head"
    assert sys.argv.count("--vocab-size") == 1
    assert sys.argv[sys.argv.index("--vocab-size") + 1] == "248320"


@pytest.mark.asyncio
async def test_cleanup_on_each_node_even_between_saves(tmp_path, monkeypatch):
    import ray

    from miles.ray.checkpointer import CheckpointerContext, create_checkpointer

    args = _validated(tmp_path, monkeypatch, num_rollout=3, save_interval=2, mm_preprocess_cache_dir="/scratch")
    assert args.sglang.actor_value("token_space_preprocess_cache_dir") == f"/scratch/{args.run_uuid}_mm_cache"
    assert args.custom_checkpointer_path is not None

    saved = []
    nodes = ["a" * 56, "b" * 56]

    async def save(rollout_id, force_sync, save_subdir):
        saved.append(rollout_id)

    class Task:
        def __init__(self, fn):
            self.fn = fn

        def options(self, scheduling_strategy):
            assert not scheduling_strategy.soft

            async def run(path):
                assert path == Path("/scratch") / f"{args.run_uuid}_mm_cache"
                self.fn(tmp_path / scheduling_strategy.node_id / path.name)

            return SimpleNamespace(remote=run)

    monkeypatch.setattr(ray, "nodes", lambda: [{"Alive": True, "NodeID": n} for n in nodes] + [{"Alive": False}])
    monkeypatch.setattr(ray, "remote", lambda **kw: Task)
    checkpointer = create_checkpointer(args, CheckpointerContext(save, None, [], None, True))
    for rollout in range(3):
        for node in nodes:
            root = tmp_path / node
            cache = root / f"{args.run_uuid}_mm_cache" / "ab"
            cache.mkdir(parents=True)
            (cache / "abc.pt").touch()
            (root / "other_mm_cache").touch()
        if rollout == 2:
            await checkpointer.close(succeeded=False)
        else:
            await checkpointer.after_train(rollout)
        for node in nodes:
            assert [p.name for p in (tmp_path / node).iterdir()] == ["other_mm_cache"]
    assert saved == [1]


def test_fused_head_projection_matches_dense_log_probs_and_gradients(tmp_path, monkeypatch):
    from miles.backends.megatron_utils.lm_head import lm_head_forward_kwargs

    args = _validated(tmp_path, monkeypatch)
    kwargs, head = lm_head_forward_kwargs(args, [SimpleNamespace(role="actor")])
    vocab = args.raw_megatron.base_args["vocab_size"]
    assert vocab == args.raw_megatron.base_args["padded_vocab_size"] == 248320
    rng = torch.Generator().manual_seed(42)
    hidden = torch.randn(5, 1, 4, generator=rng, requires_grad=True)
    weights = torch.randn(vocab, 4, generator=rng, requires_grad=True)

    class Layer:
        sequence_parallel = False

        def __call__(self, x, weight, runtime_gather_output):
            assert not runtime_gather_output
            return x @ weight.T, None

    rows = torch.tensor([0, 2, 4])
    targets = torch.tensor([0, 12345, vocab - 1])
    states = kwargs["output_processor"](
        hidden_states=hidden, output_layer=Layer(), output_weight=weights, context=head
    )
    selected = head.project(states[0, rows]).log_softmax(-1)[torch.arange(3), targets]
    dense = (hidden[:, 0] @ weights.T).log_softmax(-1)[rows, targets]
    torch.testing.assert_close(selected, dense)
    actual = torch.autograd.grad(selected.sum(), (hidden, weights))
    expected = torch.autograd.grad(dense.sum(), (hidden, weights))
    torch.testing.assert_close(actual, expected)


def test_non_ray_uses_bounded_memory_without_a_disk_cache():
    from miles.utils.workers.types import ClusterBackend

    config = launcher.ScriptArgs(cluster_backend=ClusterBackend.KUBERNETES)
    assert config.run_uuid is None
    argv = shlex.split(launcher._build_train_args(config))
    assert "--sglang-enable-token-space-preprocess-cache" in argv
    assert argv[argv.index("--sglang-mm-preprocess-cache-size-mb") + 1] == "8192"
    assert "--sglang-token-space-preprocess-cache-dir" not in argv
    assert "--custom-checkpointer-path" not in argv


def test_disk_cache_requires_an_absolute_ray_root():
    from miles.utils.workers.types import ClusterBackend

    with pytest.raises(ValueError, match="absolute"):
        launcher.ScriptArgs(mm_preprocess_cache_dir="relative")
    with pytest.raises(ValueError, match="Ray"):
        launcher.ScriptArgs(cluster_backend=ClusterBackend.KUBERNETES, mm_preprocess_cache_dir="/scratch")


def test_default_horizon_and_per_token_loss_gradient_parity(tmp_path, monkeypatch):
    from tests.fast.backends.training_utils.loss.loss_test_utils import make_parallel_state

    from miles.backends.training_utils import parallel
    from miles.backends.training_utils.loss.objective import loss_function
    from miles.utils.args.trainer_utils import compute_trainer_config
    from miles.utils.timer import Timer

    (tmp_path / "pt").mkdir()
    (tmp_path / "sm").mkdir()
    config = launcher.ScriptArgs(
        model_dir=str(tmp_path / "pt"), output_dir=str(tmp_path / "pt"), enable_thinking=False
    )
    assert launcher._extra_env_vars(config)["CUA_RL_MAX_STEPS"] == "100"

    per_token_all = _parse(config, monkeypatch)
    sample_mean_all = _validated(
        tmp_path / "sm", monkeypatch, output_dir=str(tmp_path / "sm"), calculate_per_token_loss=False
    )
    per_token_args = compute_trainer_config(per_token_all, per_token_all.raw_megatron.trainers[0])
    sample_mean_args = compute_trainer_config(sample_mean_all, sample_mean_all.raw_megatron.trainers[0])
    assert per_token_args.backend.calculate_per_token_loss is True
    assert sample_mean_args.backend.calculate_per_token_loss is False

    monkeypatch.setattr(parallel, "_parallel_state", None)
    make_parallel_state()
    monkeypatch.setattr(Timer(), "seq_lens", [], raising=False)

    response_lengths = [2, 6]
    batch = {
        "advantages": [torch.ones(length) for length in response_lengths],
        "log_probs": [torch.log(torch.full((length,), 0.5)) for length in response_lengths],
        "rollout_log_probs": [torch.log(torch.full((length,), 0.5)) for length in response_lengths],
        "ref_log_probs": [torch.log(torch.full((length,), 0.4)) for length in response_lengths],
        "unconcat_tokens": [torch.zeros(length + 1, dtype=torch.long) for length in response_lengths],
        "response_lengths": response_lengths,
        "total_lengths": [length + 1 for length in response_lengths],
        "loss_masks": [torch.ones(length) for length in response_lengths],
    }

    def run_loss(args, *, megatron_scaling):
        cpu_backend = SimpleNamespace(**{**vars(args.backend), "vocab_size": None, "bf16": False})
        cpu_args = args.model_copy(
            update={"log_probs_backend": "torch", "true_on_policy_mode": True, "backend": cpu_backend}
        )
        logits = torch.zeros((1, sum(batch["total_lengths"]), 2), requires_grad=True)
        loss, normalizer, metrics = loss_function(
            args=cpu_args,
            batch=batch,
            num_microbatches=1,
            logits=logits,
            apply_megatron_loss_scaling=megatron_scaling,
            num_step_tokens=sum(response_lengths),
            num_rollouts=len(response_lengths),
        )
        (grad,) = torch.autograd.grad(loss, (logits,))
        return loss, normalizer, metrics, grad[0]

    loss_pt_meg, norm_pt, metrics_pt, grad_pt = run_loss(per_token_args, megatron_scaling=True)
    loss_pt_direct, _, _, grad_pt_direct = run_loss(per_token_args, megatron_scaling=False)
    assert norm_pt.item() == sum(response_lengths)
    assert metrics_pt["values"][0].item() == sum(response_lengths)
    torch.testing.assert_close(loss_pt_meg / norm_pt, loss_pt_direct)
    torch.testing.assert_close(grad_pt / norm_pt, grad_pt_direct)
    # Short episode response logits are rows 0..1; long episode response logits are rows 3..8.
    torch.testing.assert_close(grad_pt[0], grad_pt[3])
    torch.testing.assert_close(grad_pt[0:2], grad_pt[3:5])

    _, norm_sm, _, grad_sm = run_loss(sample_mean_args, megatron_scaling=False)
    assert norm_sm.item() == 1
    torch.testing.assert_close(grad_sm[0], grad_sm[3] * (response_lengths[1] / response_lengths[0]))
