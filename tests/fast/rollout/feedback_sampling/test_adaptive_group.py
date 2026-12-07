"""WildAWM adaptive groups, driven through the real runner and rollout loop against the mock SGLang server.

``scripted_reward`` scores attempts by the task's label: each label names a script of rewards handed out in
completion order, so a test fixes what the pool sees without touching generation.
"""

import math
import statistics
from collections import defaultdict
from types import SimpleNamespace

import pytest
from tests.fast.rollout.inference_rollout.integration.utils import integration_env_config, load_and_call_train

from miles.ray.rollout.rollout_executor import _compute_rollout_function_config
from miles.ray.rollout.train_data_conversion import _post_process_rewards
from miles.rollout.feedback_sampling.adaptive_group import _mask_to_failing_turn, generate_and_rm_adaptive_group
from miles.rollout.feedback_sampling.data_source import TASK_ID_KEY, _check_adaptive_args
from miles.rollout.feedback_sampling.group_outcome import (
    FORMAT_FAILURE_KEY,
    FORMAT_FAILURE_SPAN_KEY,
    GroupStatus,
    read_outcome,
)
from miles.rollout.inference_rollout.inference_rollout_common import GenerateState
from miles.rollout.reward_shaping import PRECOMPUTED_ADVANTAGE_KEY
from miles.rollout.submission_scheduler import SampleBackfillSubmission
from miles.utils.async_utils import run
from miles.utils.types import Sample

_SCRIPTS = {
    "mixed": [0, 1],
    "always": [1],
    "never": [0],
    # base four fail, the first extension succeeds
    "late": [0, 0, 0, 0, 1, 0.5],
    "format": ["format"],
    "flaky": ["raise", 0, 1],
}
_calls: dict[str, int] = defaultdict(int)


async def scripted_reward(args, sample: Sample, **kwargs) -> float:
    script = _SCRIPTS[sample.label]
    step = (
        script[min(_calls[sample.label], len(script) - 1)]
        if sample.label != "mixed"
        else script[_calls[sample.label] % 2]
    )
    _calls[sample.label] += 1
    if step == "raise":
        raise RuntimeError("sandbox lost")
    if step == "format":
        sample.metadata[FORMAT_FAILURE_KEY] = True
        return 0
    return step


@pytest.fixture(autouse=True)
def _reset_scripts():
    _calls.clear()


G = 4
_ADAPTIVE = [
    "--data-source-path",
    "miles.rollout.feedback_sampling.data_source.FeedbackDataSource",
    "--feedback-adaptive-group",
    "--n-samples-per-prompt",
    str(G),
    "--custom-rm-path",
    f"{__name__}.scripted_reward",
]


def _env(*labels: str, extra=()):
    rows = [{"input": "What is 1+7?", "label": label} for label in labels]
    return integration_env_config([*_ADAPTIVE, *extra], data_rows=rows)


def _run_one_group(env, *, scheduler=None):
    state = GenerateState(_compute_rollout_function_config(env.args, env.args.rollout_function_path))
    (group,) = env.data_source.get_samples(1)
    if scheduler is not None:
        scheduler.on_submit([group])
    kept = run(
        generate_and_rm_adaptive_group(
            state,
            group,
            state.sampling_params.copy(),
            sample_done_callback=scheduler and scheduler.sample_done_callback,
            extra_samples_callback=scheduler and scheduler.extra_samples_callback,
        )
    )
    return group, kept, read_outcome(kept)


@pytest.mark.parametrize("rollout_env", [pytest.param(_env("always"), id="always")], indirect=True)
def test_base_attempts_all_succeeding_master_the_task(rollout_env):
    _, kept, outcome = _run_one_group(rollout_env)

    assert outcome.status == GroupStatus.MASTERED
    assert len(kept) == G and len(outcome.pool_rewards) == G
    assert _calls["always"] == G


@pytest.mark.parametrize("rollout_env", [pytest.param(_env("never"), id="never")], indirect=True)
def test_a_pool_that_never_separates_extends_to_the_cap_and_is_exhausted(rollout_env):
    _, kept, outcome = _run_one_group(rollout_env)

    assert outcome.status == GroupStatus.EXHAUSTED
    assert len(outcome.pool_rewards) == 3 * G
    assert len(kept) == G


@pytest.mark.parametrize("rollout_env", [pytest.param(_env("late"), id="late")], indirect=True)
def test_an_extension_that_separates_the_pool_makes_it_ready_with_full_pool_advantages(rollout_env):
    group, kept, outcome = _run_one_group(rollout_env)

    pool = outcome.pool_rewards
    assert outcome.status == GroupStatus.READY
    assert G < len(pool) <= 3 * G
    assert len({sample.reward for sample in kept}) >= 2
    mean, std = statistics.fmean(pool), statistics.pstdev(pool)
    for sample in kept:
        assert sample.metadata[PRECOMPUTED_ADVANTAGE_KEY] == pytest.approx((sample.reward - mean) / (std + 1e-6))
    assert sorted(sample.index for sample in kept) == sorted(sample.index for sample in group)
    assert all(sample.lineage.source_sample_index == sample.index for sample in kept)


@pytest.mark.parametrize("rollout_env", [pytest.param(_env("format"), id="format")], indirect=True)
def test_an_all_format_failure_pool_is_ready_with_the_inverse_sqrt_penalty(rollout_env):
    _, kept, outcome = _run_one_group(rollout_env)

    assert outcome.status == GroupStatus.READY
    expected = -1 / math.sqrt(len(outcome.pool_rewards))
    assert [sample.metadata[PRECOMPUTED_ADVANTAGE_KEY] for sample in kept] == [pytest.approx(expected)] * G


@pytest.mark.parametrize("rollout_env", [pytest.param(_env("flaky"), id="flaky")], indirect=True)
def test_a_lost_attempt_is_retried_and_left_out_of_the_pool(rollout_env):
    _, kept, outcome = _run_one_group(rollout_env)

    assert outcome.status == GroupStatus.READY
    assert len(outcome.pool_rewards) == G
    assert _calls["flaky"] == G + 1


@pytest.mark.parametrize("rollout_env", [pytest.param(_env("never"), id="never")], indirect=True)
def test_sample_granularity_accounting_balances_after_extensions(rollout_env):
    scheduler = SampleBackfillSubmission(G)

    _run_one_group(rollout_env, scheduler=scheduler)

    assert scheduler.samples_in_flight == 0


@pytest.mark.parametrize(
    "rollout_env",
    [
        pytest.param(
            _env(
                "never",
                "mixed",
                "always",
                "late",
                extra=["--rollout-batch-size", "2", "--feedback-probe-unseen-tasks"],
            ),
            id="loop",
        )
    ],
    indirect=True,
)
def test_the_loop_trains_only_ready_groups_and_updates_each_multiplier(rollout_env):
    env = rollout_env

    out = load_and_call_train(env.args, env.data_source)

    assert len(out.samples) == 2
    assert all(len(group) == G for group in out.samples)
    assert {read_outcome(group).status for group in out.samples} == {GroupStatus.READY}
    tracker = env.data_source.tracker
    by_label = {group[0].label: group[0].metadata[TASK_ID_KEY] for group in out.samples}
    assert set(by_label) == {"mixed", "late"}
    assert tracker.multiplier(by_label["mixed"]) == pytest.approx(0.2 + 0.8 * 1)
    for task, label in (("0", "never"), ("2", "always")):
        if tracker.visited(task):
            assert tracker.multiplier(task) == (3.0 if label == "never" else 1.0)


def _row(*, reward=0.0, advantage=None, format_failure=False, span=None, response_length=6) -> Sample:
    metadata = {}
    if advantage is not None:
        metadata[PRECOMPUTED_ADVANTAGE_KEY] = advantage
    if format_failure:
        metadata[FORMAT_FAILURE_KEY] = True
    if span is not None:
        metadata[FORMAT_FAILURE_SPAN_KEY] = span
    return Sample(reward=reward, metadata=metadata, response_length=response_length)


_REWARD_ARGS = SimpleNamespace(
    length_penalty_coeff=0.0,
    advantage_estimator="grpo",
    rewards_normalization=True,
    grpo_std_normalization=True,
    reward_key=None,
    n_samples_per_prompt=2,
    rollout_batch_size=2,
)


class TestRewardNormalization:
    def test_a_group_with_pool_advantages_keeps_them_while_others_are_normalized(self):
        samples = [_row(reward=1, advantage=0.25), _row(reward=0, advantage=-1.5), _row(reward=1), _row(reward=0)]

        _, normalized = _post_process_rewards(_REWARD_ARGS, samples, None, prompt_group_sizes=[2, 2])

        assert normalized[:2] == [pytest.approx(0.25), pytest.approx(-1.5)]
        assert normalized[2] == pytest.approx(-normalized[3]) and normalized[2] > 0

    def test_a_group_mixing_both_kinds_is_rejected(self):
        samples = [_row(reward=1, advantage=0.25), _row(reward=0)]

        with pytest.raises(ValueError, match="mix precomputed"):
            _post_process_rewards(_REWARD_ARGS, samples, None, prompt_group_sizes=[2])


class TestFailingTurnMask:
    def test_only_the_turn_that_broke_the_format_stays_in_the_loss(self):
        earlier, failing = _row(), _row(format_failure=True, span=[2, 4])

        _mask_to_failing_turn([earlier, failing])

        assert earlier.remove_sample
        assert not failing.remove_sample
        assert failing.loss_mask == [0, 0, 1, 1, 0, 0]

    def test_a_flagged_row_without_a_span_stays_whole(self):
        row = _row(format_failure=True)

        _mask_to_failing_turn(row)

        assert row.loss_mask is None and not row.remove_sample


@pytest.mark.parametrize(
    "overrides,message",
    [
        pytest.param(dict(n_samples_per_prompt=1), "at least 2", id="single_sample"),
        pytest.param(dict(advantage_estimator="ppo"), "grpo or gspo", id="ppo"),
        pytest.param(dict(rewards_normalization=False), "grpo or gspo", id="no_normalization"),
        pytest.param(dict(length_penalty_coeff=1.0), "--length-penalty-coeff", id="length_penalty"),
        pytest.param(dict(group_rm=True), "--group-rm", id="group_rm"),
        pytest.param(dict(partial_rollout=True), "--partial-rollout", id="partial_rollout"),
    ],
)
def test_adaptive_groups_reject_settings_that_would_lose_the_pool_advantages(overrides, message):
    settings = dict(
        n_samples_per_prompt=4,
        advantage_estimator="grpo",
        rewards_normalization=True,
        custom_reward_post_process_path=None,
        length_penalty_coeff=0.0,
        group_rm=False,
        partial_rollout=False,
        feedback_adaptive_chunk_size=8,
        feedback_adaptive_max_multiple=3,
        feedback_adaptive_max_retries=2,
    )

    with pytest.raises(ValueError, match=message):
        _check_adaptive_args(SimpleNamespace(**(settings | overrides)))
