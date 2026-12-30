import shlex
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from miles.utils.types import Sample

HERE = Path(__file__).resolve().parents[5] / "examples/experimental/agentic_vbench"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run_qwen3_8_27b_agentic_vbench as launcher  # noqa: E402
import vbench_reward_shaping as vrs  # noqa: E402


def _mk_sample(idx: int, group: int, reward: float, n_tokens: int, *, truncated: bool = False, exit_status: str = "Submitted", rollout_id: int | None = None) -> Sample:
    s = Sample(index=idx, prompt="p", tokens=[1] * n_tokens, response_length=10, reward=reward)
    s.group_index = group
    s.rollout_id = rollout_id if rollout_id is not None else idx
    s.status = Sample.Status.TRUNCATED if truncated else Sample.Status.COMPLETED
    s.metadata = {"exit_status": exit_status}
    return s


def test_overlong_multiplier_bounds_and_cutoff():
    assert vrs.overlong_multiplier(30_000, truncated=False) == pytest.approx(1.0)
    assert vrs.overlong_multiplier(45_000, truncated=False) == pytest.approx(1.0)
    mid = vrs.overlong_multiplier(55_268, truncated=False, max_seq_len=65_536)
    assert 0.84 < mid < 0.86
    assert vrs.overlong_multiplier(65_536, truncated=False, max_seq_len=65_536) == pytest.approx(0.70)
    assert vrs.overlong_multiplier(65_536, truncated=True, max_seq_len=65_536) == pytest.approx(0.65)
    assert vrs.overlong_multiplier(20_000, truncated=True, max_seq_len=65_536) == pytest.approx(0.65)


def test_post_process_overlong_rewards_prefers_clean_over_truncated_and_preserves_zeros():
    args = Namespace(
        max_seq_len=65_536,
        n_samples_per_prompt=4,
        rollout_batch_size=2,
        advantage_estimator="grpo",
        grpo_std_normalization=True,
        rewards_normalization=True,
        reward_key=None,
    )
    samples = [
        _mk_sample(0, 0, 0.50, 35_000, truncated=False),
        _mk_sample(1, 0, 0.50, 65_536, truncated=True),
        _mk_sample(2, 0, 0.0, 30_000, truncated=False),
        _mk_sample(3, 0, 0.0, 65_536, truncated=True),
        _mk_sample(4, 1, 0.0, 30_000, truncated=False),
        _mk_sample(5, 1, 0.0, 65_536, truncated=True),
        _mk_sample(6, 1, 0.0, 50_000, truncated=False),
        _mk_sample(7, 1, 0.0, 60_000, truncated=False, exit_status="TimeLimitExceeded"),
    ]
    raw, norm = vrs.post_process_overlong_rewards(args, samples)
    assert raw == [0.50, 0.50, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert norm[0] > norm[1] > 0.0
    assert norm[2] == pytest.approx(norm[3]) and norm[2] < 0.0
    assert all(abs(x) < 1e-9 for x in norm[4:])


def test_post_process_overlong_rewards_handles_siblings_and_equal_positive_group():
    args = Namespace(
        max_seq_len=65_536,
        n_samples_per_prompt=2,
        rollout_batch_size=1,
        advantage_estimator="grpo",
        grpo_std_normalization=True,
        rewards_normalization=True,
        reward_key=None,
    )
    samples = [
        _mk_sample(0, 0, 0.80, 30_000, rollout_id=10),
        _mk_sample(1, 0, 0.80, 40_000, rollout_id=10),
        _mk_sample(2, 0, 0.80, 65_536, truncated=True, rollout_id=11),
    ]
    raw, norm = vrs.post_process_overlong_rewards(args, samples)
    assert raw == [0.80, 0.80, 0.80]
    assert norm[0] == pytest.approx(norm[1])
    assert 0.0 < norm[0] < 0.30
    assert norm[2] == pytest.approx(-norm[0])


def test_miles_train_data_conversion_invokes_overlong_post_process():
    from miles.ray.rollout.train_data_conversion import _post_process_rewards
    from miles.utils.args.custom_function import CustomFunctionConfig
    from miles.utils.args.custom_view import ImmutableNamespace

    args = ImmutableNamespace(
        max_seq_len=65_536,
        n_samples_per_prompt=2,
        rollout_batch_size=1,
        advantage_estimator="grpo",
        grpo_std_normalization=True,
        rewards_normalization=True,
        reward_key=None,
        length_penalty_coeff=0.0,
        custom_reward_post_process_path=CustomFunctionConfig(path="vbench_reward_shaping.post_process_overlong_rewards"),
    )
    samples = [
        _mk_sample(0, 0, 0.60, 40_000, truncated=False),
        _mk_sample(1, 0, 0.60, 65_536, truncated=True),
    ]
    raw, norm = _post_process_rewards(args, samples, vrs.post_process_overlong_rewards)
    assert raw == [0.60, 0.60]
    assert norm[0] > 0.0 and norm[1] < 0.0


def test_launcher_emits_kl_cosine_warmup_symmetric_clip_and_omits_shaping_on_eval(monkeypatch: pytest.MonkeyPatch):
    captured = {}
    backend = SimpleNamespace(execute_train=lambda **kw: captured.update(kw))
    monkeypatch.setattr(launcher.ScriptArgs, "create_backend", lambda self: backend)

    train_cfg = launcher.ScriptArgs(
        mode="train",
        agent_worker="http://127.0.0.1:26320",
        lr=5e-7,
        lr_decay_style="cosine",
        min_lr=1e-7,
        lr_warmup_iters=3,
        use_kl_loss=True,
        kl_loss_coef=0.01,
        eps_clip_high=0.2,
        custom_reward_post_process_path="vbench_reward_shaping.post_process_overlong_rewards",
    )
    launcher.execute(train_cfg)
    targs = shlex.split(captured["train_args"])
    assert "--use-kl-loss" in targs
    assert targs[targs.index("--kl-loss-coef") + 1] == "0.01"
    assert targs[targs.index("--eps-clip-high") + 1] == "0.2"
    assert targs[targs.index("--lr-decay-style") + 1] == "cosine"
    assert targs[targs.index("--min-lr") + 1] == "1e-07"
    assert targs[targs.index("--lr-warmup-iters") + 1] == "3"
    assert targs[targs.index("--custom-reward-post-process-path") + 1] == "vbench_reward_shaping.post_process_overlong_rewards"

    captured.clear()
    eval_cfg = launcher.ScriptArgs(
        mode="debug_rollout_only",
        agent_worker="http://127.0.0.1:26320",
        custom_reward_post_process_path="vbench_reward_shaping.post_process_overlong_rewards",
    )
    launcher.execute(eval_cfg)
    eargs = shlex.split(captured["train_args"])
    assert "--use-kl-loss" not in eargs
    assert eargs[eargs.index("--kl-loss-coef") + 1] == "0.00"
    assert eargs[eargs.index("--eps-clip-high") + 1] == "0.28"
    assert "--custom-reward-post-process-path" not in eargs
    assert "--min-lr" not in eargs
    assert "--lr-warmup-iters" not in eargs

    captured.clear()
    launcher.execute(launcher.ScriptArgs(mode="train", agent_worker="http://127.0.0.1:26320"))
    bargs = shlex.split(captured["train_args"])
    assert "--use-kl-loss" not in bargs
    assert bargs[bargs.index("--kl-loss-coef") + 1] == "0.00"
    assert bargs[bargs.index("--eps-clip-high") + 1] == "0.28"
    assert bargs[bargs.index("--lr-decay-style") + 1] == "constant"
    assert "--custom-reward-post-process-path" not in bargs

    with pytest.raises(ValueError, match="kl_loss_coef > 0 requires use_kl_loss=True"):
        launcher.execute(launcher.ScriptArgs(mode="train", agent_worker="http://127.0.0.1:26320", kl_loss_coef=0.01))
