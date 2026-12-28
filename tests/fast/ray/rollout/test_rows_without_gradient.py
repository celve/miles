from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from tests.fast.backends.training_utils.loss.loss_test_utils import make_args, make_parallel_state

from miles.backends.training_utils import parallel
from miles.backends.training_utils.loss.hub.logit_processors import get_log_probs_and_entropy
from miles.backends.training_utils.loss.objective import compute_advantages_and_returns, loss_function

from miles.ray.rollout.train_data_conversion import (
    _compute_rollout_mask_sums,
    _normalize_rewards_by_rollout,
    _rows_of_training_side_schedule,
    _rows_without_gradient,
    split_train_data_by_dp,
    split_train_data_by_dp_raw,
)
from miles.utils.arguments import _sample_without_loss_has_no_gradient, _trainer_args, _zero_advantage_has_no_gradient
from miles.utils.dp_schedule import TrainParallelConfig
from miles.utils.ft_utils.process_group_utils import GroupInfo
from miles.utils.types import Sample


def _policy_gradient_args(**overrides) -> SimpleNamespace:
    values = dict(
        loss_type="policy_loss",
        advantage_estimator="grpo",
        kl_coef=0,
        kl_loss_coef=0,
        use_opd=False,
        normalize_advantages=False,
        entropy_coef=0,
        use_kl_loss=False,
        custom_tis_function_path=None,
        custom_pg_loss_reducer_function_path=None,
        calculate_per_token_loss=False,
        enable_mtp_training=False,
        custom_model_provider_path=None,
        delay_split_train_data_by_dp=False,
        enable_witness=False,
        enable_sample_ownership_checker=False,
        train_backend="fsdp",
    )
    return SimpleNamespace(**{**values, **overrides})


_MEGATRON_ROUTER_ARGS = dict(
    train_backend="megatron",
    moe_aux_loss_coeff=0.0,
    moe_z_loss_coeff=None,
    moe_router_enable_expert_bias=False,
    moe_router_bias_update_rate=1e-3,
    dsa_indexer_loss_coeff=None,
)


class TestSampleWithoutLossHasNoGradient:
    @pytest.mark.parametrize("override", [{}, _MEGATRON_ROUTER_ARGS, {"delay_split_train_data_by_dp": True}])
    def test_a_sample_the_loss_ignores_gets_no_gradient_from_a_plain_forward(self, override: dict) -> None:
        assert _sample_without_loss_has_no_gradient(_policy_gradient_args(**override))

    @pytest.mark.parametrize(
        "override",
        [
            {"enable_mtp_training": True},
            {"custom_model_provider_path": "pkg.fn"},
            {"loss_type": "custom_loss"},
            {"calculate_per_token_loss": True},
            {"delay_split_train_data_by_dp": True, "enable_witness": True},
            {"delay_split_train_data_by_dp": True, "enable_sample_ownership_checker": True},
            {**_MEGATRON_ROUTER_ARGS, "moe_aux_loss_coeff": 1e-3},
            {**_MEGATRON_ROUTER_ARGS, "moe_aux_loss_coeff": [0.0, 1e-3]},
            {**_MEGATRON_ROUTER_ARGS, "moe_z_loss_coeff": 1e-3},
            {**_MEGATRON_ROUTER_ARGS, "moe_router_enable_expert_bias": True},
            {**_MEGATRON_ROUTER_ARGS, "dsa_indexer_loss_coeff": 1e-2},
        ],
    )
    def test_a_forward_that_feeds_anything_but_the_loss_keeps_the_sample_in_training(self, override: dict) -> None:
        """Each of these trains or counts on every forwarded token, or allocates per-row state before the split,
        and each also keeps a zero-advantage sample."""
        args = _policy_gradient_args(**override)

        assert not _sample_without_loss_has_no_gradient(args)
        assert not _zero_advantage_has_no_gradient(args)

    def test_an_expert_bias_that_never_updates_counts_no_tokens(self) -> None:
        args = _policy_gradient_args(
            **{**_MEGATRON_ROUTER_ARGS, "moe_router_enable_expert_bias": True, "moe_router_bias_update_rate": 0}
        )

        assert _sample_without_loss_has_no_gradient(args)


class TestZeroAdvantageHasNoGradient:
    def test_a_pure_policy_gradient_loss_ignores_a_zero_advantage_sample(self) -> None:
        assert _zero_advantage_has_no_gradient(_policy_gradient_args())

    @pytest.mark.parametrize(
        "override",
        [
            {"entropy_coef": 0.01},
            {"use_kl_loss": True},
            {"kl_coef": 0.1},
            {"use_opd": True},
            {"normalize_advantages": True},
            {"advantage_estimator": "ppo"},
            {"loss_type": "sft_loss"},
            {"custom_tis_function_path": "pkg.fn"},
            {"custom_pg_loss_reducer_function_path": "pkg.fn"},
        ],
    )
    def test_any_term_or_rescaling_outside_the_advantage_keeps_the_sample_in_training(self, override: dict) -> None:
        """Each of these gives a zero-advantage sample a gradient, changes what its advantage is, or changes
        the loss normalizer when the sample is left out."""
        assert not _zero_advantage_has_no_gradient(_policy_gradient_args(**override))

    def test_each_trainer_is_judged_with_its_own_overrides(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The rollout side splits every trainer's data the same way, so one policy's KL loss keeps the rows."""
        trainers = [SimpleNamespace(overrides={}), SimpleNamespace(overrides={"use_kl_loss": True})]
        monkeypatch.setattr(
            "miles.utils.arguments.resolve_megatron_config", lambda args, base_args: SimpleNamespace(trainers=trainers)
        )
        args = _policy_gradient_args(**_MEGATRON_ROUTER_ARGS, megatron_config="config")

        assert [_zero_advantage_has_no_gradient(trainer) for trainer in _trainer_args(args)] == [True, False]


class TestRowsWithoutGradient:
    _DATA = {
        "loss_masks": [[1, 1], [0, 0], [1, 0], [1, 1]],
        "rewards": [0.5, 0.5, 0.0, -0.5],
    }

    def test_rows_with_no_loss_token_or_a_zero_advantage_are_left_out(self) -> None:
        args = SimpleNamespace(
            sample_without_loss_has_no_gradient=True,
            zero_advantage_has_no_gradient=True,
            enable_sample_ownership_checker=False,
        )

        assert _rows_without_gradient(args, self._DATA) == {1, 2}

    @pytest.mark.parametrize("output_counts, expected", [([1, 1, 1, 1], {1, 2}), ([1, 2, 2, 1], frozenset())])
    def test_the_ownership_checker_keeps_every_row_when_a_source_has_several_outputs(
        self, output_counts: list[int], expected: set[int]
    ) -> None:
        """The checker needs each source's outputs all trained or all dropped, which a row-wise cut can break."""
        args = SimpleNamespace(
            sample_without_loss_has_no_gradient=True,
            zero_advantage_has_no_gradient=True,
            enable_sample_ownership_checker=True,
        )

        assert _rows_without_gradient(args, {**self._DATA, "lineage_output_counts": output_counts}) == expected

    def test_a_loss_with_other_terms_only_leaves_out_rows_with_no_loss_token(self) -> None:
        args = SimpleNamespace(
            sample_without_loss_has_no_gradient=True,
            zero_advantage_has_no_gradient=False,
            enable_sample_ownership_checker=False,
        )

        assert _rows_without_gradient(args, self._DATA) == {1}

    def test_a_forward_with_other_gradient_sources_leaves_no_row_out(self) -> None:
        args = SimpleNamespace(sample_without_loss_has_no_gradient=False, zero_advantage_has_no_gradient=False)

        assert _rows_without_gradient(args, self._DATA) == frozenset()

    def test_a_precomputed_advantage_column_overrides_the_reward(self) -> None:
        """With an "advantages" column the reward is no longer the advantage, so a zero reward proves nothing."""
        args = SimpleNamespace(
            sample_without_loss_has_no_gradient=True,
            zero_advantage_has_no_gradient=True,
            enable_sample_ownership_checker=False,
        )

        assert _rows_without_gradient(args, {**self._DATA, "advantages": [[1.0]] * 4}) == {1}


def _training_side_args(**overrides) -> SimpleNamespace:
    values = dict(
        use_dynamic_batch_size=True,
        global_batch_size=8,
        sample_without_loss_has_no_gradient=True,
        zero_advantage_has_no_gradient=True,
        score_untrained_samples=False,
        balance_data=False,
        multi_lora=False,
        enable_sample_ownership_checker=False,
    )
    return SimpleNamespace(**{**values, **overrides})


def _training_side_data(rewards: list[float], lengths: list[int] | None = None) -> dict:
    lengths = lengths or [4] * len(rewards)
    return {
        "tokens": [[0] * length for length in lengths],
        "loss_masks": [[1] * length for length in lengths],
        "rewards": rewards,
    }


class TestRowsOfTrainingSideSchedule:
    """Backends that schedule on the trainer cut their shard into steps of equal row counts."""

    def test_zero_advantage_rows_leave_a_one_step_rollout(self) -> None:
        data = _training_side_data([1.0, 0.0, -1.0, 0.0, 0.0, 0.5, 0.0, -0.5])

        assert _rows_of_training_side_schedule(_training_side_args(), data, multiple_of=2) == [0, 2, 5, 7]

    def test_the_shortest_rows_stay_to_fill_every_rank(self) -> None:
        """3 rows carry a gradient and 2 ranks need equal counts, so the shortest zero-advantage row stays."""
        data = _training_side_data([1.0, 0.0, -1.0, 0.0, 0.0, 0.5, 0.0, 0.0], lengths=[4, 9, 4, 7, 3, 4, 8, 6])

        assert _rows_of_training_side_schedule(_training_side_args(), data, multiple_of=2) == [0, 2, 4, 5]

    def test_split_keeps_a_micro_batch_group_per_rank_under_vpp(self) -> None:
        """Megatron's interleaved schedule needs microbatch_group_size_per_vp_stage micro-batches per rank, so 1
        row with gradient still keeps 2 ranks x 4 rows."""
        data = _training_side_data([1.0] + [0.0] * 7, lengths=[9, 8, 7, 6, 5, 4, 3, 2])
        config = TrainParallelConfig(
            dp_size=2,
            cp_size=1,
            vpp_size=2,
            microbatch_group_size_per_vp_stage=4,
            independent_dp=True,
            supports_precomputed_schedule=False,
        )

        shards = split_train_data_by_dp(_training_side_args(), data, config)

        assert sorted(row for shard in shards for row in shard["partition"]) == list(range(8))

    def test_a_rollout_without_any_gradient_still_gives_every_rank_a_row(self) -> None:
        data = _training_side_data([0.0] * 8, lengths=[9, 8, 7, 6, 5, 4, 3, 2])

        assert _rows_of_training_side_schedule(_training_side_args(), data, multiple_of=2) == [6, 7]

    @pytest.mark.parametrize(
        "override",
        [
            {"use_dynamic_batch_size": False},
            {"global_batch_size": 4},
            {"score_untrained_samples": True},
            {"zero_advantage_has_no_gradient": False},
        ],
    )
    def test_every_row_stays_when_the_step_cannot_be_repacked_or_must_be_scored(self, override: dict) -> None:
        data = _training_side_data([1.0, 0.0, -1.0, 0.0, 0.0, 0.5, 0.0, -0.5])

        assert _rows_of_training_side_schedule(_training_side_args(**override), data, multiple_of=2) == list(range(8))

    def test_a_multi_lora_batch_keeps_every_row(self) -> None:
        data = _training_side_data([1.0, 0.0, -1.0, 0.0, 0.0, 0.5, 0.0, -0.5])
        data["adapter_slots"] = [0] * 8

        assert _rows_of_training_side_schedule(_training_side_args(), data, multiple_of=2) == list(range(8))

    def test_the_shards_tell_the_trainer_how_many_rows_a_step_holds(self) -> None:
        data = _training_side_data([1.0, 0.0, -1.0, 0.0, 0.0, 0.5, 0.0, -0.5], lengths=[1, 2, 3, 4, 5, 6, 7, 8])

        shards = split_train_data_by_dp_raw(_training_side_args(), data, dp_size=2)

        assert [list(shard["partition"]) for shard in shards] == [[0, 5], [2, 7]]
        assert all(shard["num_local_rows_per_step"] == 2 for shard in shards)
        assert all(shard["num_trained_rollouts"] == [4] for shard in shards)
        # the perf metrics count only the tokens trained on
        assert all(shard["trained_seq_lens"] == [1, 3, 6, 8] for shard in shards)

    def test_shards_of_a_rollout_trained_in_full_carry_no_row_count(self) -> None:
        data = _training_side_data([1.0, 0.5, -1.0, 0.25, -0.25, 0.5, 2.0, -0.5])

        shards = split_train_data_by_dp_raw(_training_side_args(), data, dp_size=2)

        assert all("num_local_rows_per_step" not in shard and "trained_seq_lens" not in shard for shard in shards)


def _qwen_args(**overrides):
    return _policy_gradient_args(
        **{
            **_MEGATRON_ROUTER_ARGS,
            "custom_model_provider_path": "miles_plugins.models.qwen3_5.qwen3_5_mm_model_provider",
            "num_experts": None,
            "attention_dropout": 0.0,
            "hidden_dropout": 0.0,
            **overrides,
        }
    )


@pytest.mark.parametrize(
    "override",
    [
        {"kl_loss_coef": 0.1},
        {"use_kl_loss": True, "kl_loss_coef": 0.1},
        {"entropy_coef": 0.01},
        {"kl_coef": 0.1},
        {"num_experts": 8},
        {"attention_dropout": 0.1},
        {"hidden_dropout": 0.1},
        {"moe_aux_loss_coeff": 0.1},
        {"normalize_advantages": True},
    ],
)
def test_qwen_keeps_rows_outside_pure_dense_policy_gradient(override):
    shards = _folded_step(_qwen_args(**override), skip=True)
    assert sum(len(s["partition"]) for s in shards) == 128


def _folded_step(args, *, skip, uniform_groups=9):
    ids = [r for r in range(64) for _ in range(2)]
    samples = [Sample(rollout_id=r, group_index=r // 4) for r in ids]
    raw = [float((r // 4) % 2 if r // 4 < uniform_groups else r % 4 == 0) for r in ids]
    masks = [[1, 0, 1], [1, 1, 1]] * 64
    schedule_args = _training_side_args(
        sample_without_loss_has_no_gradient=skip and _sample_without_loss_has_no_gradient(args),
        zero_advantage_has_no_gradient=skip and _zero_advantage_has_no_gradient(args),
        advantage_estimator="grpo",
        grpo_std_normalization=True,
        enable_witness=False,
        global_batch_size=64,
        max_tokens_per_gpu=8,
        balance_by_flops=False,
        balance_data=True,
    )
    data = dict(
        tokens=[[(i + j * j) % 5 for j in range(6 + i % 3)] for i in range(len(ids))],
        rewards=_normalize_rewards_by_rollout(schedule_args, samples, raw, None),
        rollout_ids=ids,
        loss_masks=masks,
        rollout_mask_sums=_compute_rollout_mask_sums(ids, masks),
    )
    topology = TrainParallelConfig(
        dp_size=2,
        cp_size=1,
        vpp_size=None,
        microbatch_group_size_per_vp_stage=None,
        independent_dp=False,
        supports_precomputed_schedule=True,
    )
    return split_train_data_by_dp(schedule_args, data, topology)


def test_qwen_all_uniform_keeps_one_row_per_rank():
    shards = _folded_step(_qwen_args(), skip=True, uniform_groups=16)
    assert [len(s["partition"]) for s in shards] == [1, 1]
    assert all(s["num_rollouts"] == [64] for s in shards)


def _policy_step(shards, args):
    weight = torch.linspace(-1, 1, 25).reshape(5, 5).requires_grad_()
    total = 0.0
    tokens_seen = 0
    for shard in shards:
        assert shard["num_rollouts"] == [64] and shard["num_score_only_microbatches"] == 0
        (count,) = shard["num_microbatches"]
        for (i,) in shard["micro_batch_indices"]:
            tokens = torch.tensor(shard["tokens"][i])
            tokens_seen += len(tokens)
            inputs = dict(unconcat_tokens=[tokens], total_lengths=[len(tokens)], response_lengths=[3])
            old = get_log_probs_and_entropy(weight.detach().flip(1)[tokens].unsqueeze(0), args=args, **inputs)
            batch = dict(
                **inputs,
                log_probs=old["log_probs"],
                ref_log_probs=old["log_probs"],
                rewards=[shard["rewards"][i]],
                loss_masks=[torch.tensor(shard["loss_masks"][i])],
                rollout_mask_sums=torch.tensor([shard["rollout_mask_sums"][i]]),
            )
            compute_advantages_and_returns(args, batch)
            loss, _, _ = loss_function(
                args=args,
                batch=batch,
                logits=weight[tokens].unsqueeze(0),
                num_microbatches=count,
                apply_megatron_loss_scaling=True,
                num_rollouts=shard["num_rollouts"][0],
            )
            # Megatron averages across microbatches and DP ranks.
            scaled = loss / (count * len(shards))
            scaled.backward()
            total += scaled.item()
    return tokens_seen, total, weight.grad


@pytest.fixture(scope="module")
def process_group(tmp_path_factory):
    if dist.is_initialized():
        yield
        return
    rendezvous = tmp_path_factory.mktemp("folded-grpo") / "process-group"
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "overrides, expected",
    [({}, 391), ({"use_kl_loss": True, "kl_loss_coef": 0.1}, 895), ({"entropy_coef": 0.01}, 895)],
)
def test_qwen_skipping_preserves_folded_grpo_loss_and_gradient(monkeypatch, process_group, overrides, expected):
    monkeypatch.setattr(parallel, "_parallel_state", None)
    state = make_parallel_state()
    state.intra_dp = state.intra_dp_cp = GroupInfo(rank=0, size=2, group=None)
    config = _qwen_args(**overrides)
    args = make_args(
        kl_coef=config.kl_coef,
        use_kl_loss=config.use_kl_loss,
        kl_loss_coef=config.kl_loss_coef,
        entropy_coef=config.entropy_coef,
        observe_training_entropy=True,
        true_on_policy_mode=False,
        eps_clip_high=0.28,
    )
    full = _folded_step(config, skip=False)
    fast = _folded_step(config, skip=True)
    before, loss, grad = _policy_step(full, args)
    after, new_loss, new_grad = _policy_step(fast, args)
    assert grad.abs().sum() > 0 and loss != 0
    assert new_loss == pytest.approx(loss, abs=1e-7, rel=0)
    torch.testing.assert_close(new_grad, grad, atol=1e-7, rtol=0)
    assert (before, after) == (895, expected)
