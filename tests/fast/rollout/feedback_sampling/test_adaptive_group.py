"""WildAWM adaptive groups, driven through the real runner and rollout loop against the mock SGLang server.

``scripted_reward`` scores attempts by the task's label: each label names a script of rewards handed out in
completion order, so a test fixes what the pool sees without touching generation.
"""

import asyncio
import copy
import math
import statistics
import time
from collections import defaultdict
from types import SimpleNamespace

import pytest
from tests.fast.rollout.inference_rollout.integration.utils import integration_env_config, load_and_call_train

from miles.ray.rollout.rollout_executor import _compute_rollout_function_config
from miles.ray.rollout.train_data_conversion import _post_process_rewards, convert_samples_to_train_data
from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.rollout.feedback_sampling.adaptive_group import (
    _mask_to_failing_turn,
    _PoolRunner,
    generate_and_rm_adaptive_group,
)
from miles.rollout.feedback_sampling.data_source import _check_adaptive_args
from miles.rollout.feedback_sampling.group_outcome import (
    FORMAT_FAILURE_KEY,
    FORMAT_FAILURE_SPAN_KEY,
    GroupOutcome,
    GroupStatus,
    read_outcome,
    read_plan,
    stamp_outcome,
)
from miles.rollout.feedback_sampling.tracker import TaskOutcomeTracker
from miles.rollout.inference_rollout.inference_rollout_common import GenerateState
from miles.rollout.reward_shaping import PRECOMPUTED_ADVANTAGE_KEY
from miles.rollout.submission_scheduler import SampleBackfillSubmission
from miles.utils.async_utils import run
from miles.utils.output_store.plan import StorePlanError
from miles.utils.types import Sample

_SCRIPTS = {
    "mixed": [0, 1],
    "always": [1],
    "never": [0],
    "partial": [0.05],
    # base four fail, the first extension succeeds
    "late": [0, 0, 0, 0, 1, 0.5],
    "format": ["format"],
    "format_mixed": ["format", 1],
    "flaky": ["raise", 0, 1],
    "fatal": ["fatal"],
    # four quick scores with contrast, then attempts slow enough to still be running when the pool resolves
    "tail": [0, 1, 0, 1] + ["slow"] * 8,
}
_ALTERNATING = {"mixed", "format_mixed"}
# the runner's GenerateState, so a script can signal the step's abort mid-scoring
_current: dict[str, GenerateState] = {}
_calls: dict[str, int] = defaultdict(int)
_finished: dict[str, int] = defaultdict(int)


async def scripted_reward(args, sample: Sample, **kwargs) -> float:
    """``slow:<label>`` runs <label>'s script 0.3 s late; ``base_fail`` fails its base slots late and passes extras."""
    label = sample.label.removeprefix("slow:")
    if label != sample.label:
        await asyncio.sleep(0.3)
    call = _calls[label]
    _calls[label] += 1
    if label in ("abort_flat_full", "abort_flat_partial"):
        # the abort lands while the capped pool scores; a partial pool also loses attempts to it
        _current["state"].aborted = True
        _finished[label] += 1
        if label == "abort_flat_partial" and call >= G:
            raise RuntimeError("sandbox torn down by the abort")
        return 0
    if label == "abort_mid":
        # two attempts score at once; the other two are still scoring when the step aborts
        if call >= 2:
            _current["state"].aborted = True
            await asyncio.sleep(0.1)
        _finished[label] += 1
        return call % 2
    if label == "base_fail":
        # extra attempts carry a negative temporary index until kept
        if sample.index >= 0:
            await asyncio.sleep(0.3)
        _finished[label] += 1
        return 0 if sample.index >= 0 else 1
    script = _SCRIPTS[label]
    step = script[call % len(script)] if label in _ALTERNATING else script[min(call, len(script) - 1)]
    if step == "slow":
        await asyncio.sleep(2.0)
        step = 1
    _finished[label] += 1
    if step == "raise":
        raise RuntimeError("sandbox lost")
    if step == "fatal":
        raise StorePlanError("the request asked for routed_experts, but the response's output store ref has none")
    if step == "format":
        sample.metadata[FORMAT_FAILURE_KEY] = True
        sample.metadata[FORMAT_FAILURE_SPAN_KEY] = [1, 3]
        return 0
    return step


@pytest.fixture(autouse=True)
def _reset_scripts():
    _calls.clear()
    _finished.clear()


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


def _run_one_group(env, *, scheduler=None, kappa=None):
    state = GenerateState(_compute_rollout_function_config(env.args, env.args.rollout_function_path))
    _current["state"] = state
    if kappa is not None:
        env.data_source.tracker.multipliers["0"] = kappa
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


@pytest.mark.parametrize("rollout_env", [pytest.param(_env("partial"), id="partial")], indirect=True)
def test_flat_partial_credit_is_not_mastery(rollout_env):
    _, _, outcome = _run_one_group(rollout_env)

    assert outcome.status == GroupStatus.EXHAUSTED
    assert len(outcome.pool_rewards) == 3 * G


@pytest.mark.parametrize("rollout_env", [pytest.param(_env("base_fail"), id="base_fail")], indirect=True)
def test_extra_attempts_finishing_first_cannot_master_the_task_for_its_base_attempts(rollout_env):
    _, _, outcome = _run_one_group(rollout_env, kappa=3.0)

    assert outcome.status == GroupStatus.READY
    assert 0 in outcome.pool_rewards


@pytest.mark.parametrize("rollout_env", [pytest.param(_env("tail"), id="tail")], indirect=True)
def test_attempts_still_running_when_the_pool_resolves_are_cancelled(rollout_env):
    scheduler = SampleBackfillSubmission(G)
    start = time.monotonic()

    group, kept, outcome = _run_one_group(rollout_env, scheduler=scheduler, kappa=3.0)

    assert read_plan(group).initial_launch == 3 * G
    assert outcome.status == GroupStatus.READY
    assert len(outcome.pool_rewards) == _finished["tail"] == G
    assert time.monotonic() - start < 2.0
    assert scheduler.samples_in_flight == 0


@pytest.mark.parametrize("rollout_env", [pytest.param(_env("tail"), id="tail")], indirect=True)
def test_a_pool_that_resolved_before_the_step_aborted_keeps_its_outcome(rollout_env, monkeypatch):
    cancel_pending = _PoolRunner.cancel_pending

    async def abort_while_cancelling(runner):
        runner.state.aborted = True
        await cancel_pending(runner)

    monkeypatch.setattr(_PoolRunner, "cancel_pending", abort_while_cancelling)

    _, _, outcome = _run_one_group(rollout_env, kappa=3.0)

    assert outcome is not None and outcome.status == GroupStatus.READY


@pytest.mark.parametrize("rollout_env", [pytest.param(_env("format_mixed"), id="format_mixed")], indirect=True)
def test_a_kept_format_failure_trains_only_its_failing_turn_in_a_mixed_pool(rollout_env):
    _, kept, outcome = _run_one_group(rollout_env)

    assert outcome.status == GroupStatus.READY
    failures = [sample for sample in kept if sample.metadata.get(FORMAT_FAILURE_KEY)]
    assert failures
    assert all(sample.loss_mask == [0, 1, 1, 0, 0] for sample in failures)
    assert all(sample.loss_mask is None for sample in kept if sample not in failures)


@pytest.mark.parametrize("rollout_env", [pytest.param(_env("fatal"), id="fatal")], indirect=True)
def test_a_non_retryable_error_stops_the_group_instead_of_being_retried(rollout_env):
    with pytest.raises(StorePlanError):
        _run_one_group(rollout_env)

    # retried, the group would score up to G * (1 + --feedback-adaptive-max-retries) attempts
    assert _calls["fatal"] <= G


@pytest.mark.parametrize(
    "rollout_env",
    [
        pytest.param(
            _env(
                "never",
                "slow:mixed",
                "always",
                "slow:late",
                extra=[
                    "--rollout-batch-size",
                    "2",
                    "--over-sampling-batch-size",
                    "4",
                    "--feedback-probe-unseen-tasks",
                ],
            ),
            id="loop",
        )
    ],
    indirect=True,
)
def test_the_loop_trains_only_ready_groups_and_updates_each_multiplier(rollout_env):
    """All four tasks are probed in one draw; the two flat ones resolve while the slow ready ones still score."""
    env = rollout_env

    out = load_and_call_train(env.args, env.data_source)

    assert sorted(group[0].label for group in out.samples) == ["slow:late", "slow:mixed"]
    assert all(len(group) == G for group in out.samples)
    assert {read_outcome(group).status for group in out.samples} == {GroupStatus.READY}
    multiplier = env.data_source.tracker.multiplier
    assert multiplier("0") == 3.0
    assert multiplier("1") == pytest.approx(0.2 + 0.8 * 1)
    assert multiplier("2") == 1.0


@pytest.mark.parametrize(
    "rollout_env",
    [pytest.param(_env("never", extra=["--feedback-adaptive-max-consecutive-drops", "3"]), id="flat_catalog")],
    indirect=True,
)
def test_a_catalog_with_no_contrast_left_fails_the_step_once_nothing_is_in_flight(rollout_env):
    with pytest.raises(RuntimeError, match="drew no more groups with 0 of 1 kept"):
        load_and_call_train(rollout_env.args, rollout_env.data_source)


def test_a_checkpoint_from_before_adaptive_groups_loads_with_every_multiplier_at_one():
    tracker = TaskOutcomeTracker(alpha=0.2, initial_pass_rate=0.5)

    tracker.load_state_dict({"pass_rates": {"0": 0.25}, "visits": {"0": 1}})

    assert tracker.pass_rate("0") == 0.25 and tracker.multiplier("0") == 1.0


@pytest.mark.parametrize("rollout_env", [pytest.param(_env("abort_mid"), id="abort_mid")], indirect=True)
def test_attempts_that_finish_scoring_after_the_abort_still_resolve_the_pool(rollout_env):
    _, _, outcome = _run_one_group(rollout_env)

    assert outcome is not None and outcome.status == GroupStatus.READY
    assert sorted(outcome.pool_rewards) == [0, 0, 1, 1]


@pytest.mark.parametrize("rollout_env", [pytest.param(_env("abort_flat_full"), id="abort_flat_full")], indirect=True)
def test_a_capped_flat_pool_fully_scored_during_the_abort_is_exhausted(rollout_env):
    _, _, outcome = _run_one_group(rollout_env, kappa=3.0)

    assert outcome is not None and outcome.status == GroupStatus.EXHAUSTED
    assert len(outcome.pool_rewards) == 3 * G


@pytest.mark.parametrize(
    "rollout_env", [pytest.param(_env("abort_flat_partial"), id="abort_flat_partial")], indirect=True
)
def test_a_capped_flat_pool_that_lost_attempts_to_the_abort_is_cut_short_not_exhausted(rollout_env):
    _, kept, outcome = _run_one_group(rollout_env, kappa=3.0)

    assert outcome is None
    assert all(sample.reward is None for sample in kept)


@pytest.mark.parametrize(
    "rollout_env",
    [
        pytest.param(
            _env(
                "never",
                "slow:mixed",
                extra=[
                    "--rollout-batch-size",
                    "2",
                    "--over-sampling-batch-size",
                    "2",
                    "--feedback-probe-unseen-tasks",
                    "--feedback-adaptive-max-consecutive-drops",
                    "1",
                ],
            ),
            id="drop_limit",
        )
    ],
    indirect=True,
)
def test_reaching_the_drop_limit_waits_for_groups_in_flight_before_failing(rollout_env):
    """The flat task drops first; the ready task still in flight fills the batch, twice."""
    out = load_and_call_train(rollout_env.args, rollout_env.data_source)

    assert [group[0].label for group in out.samples] == ["slow:mixed", "slow:mixed"]


@pytest.mark.parametrize(
    "rollout_env",
    [pytest.param(_env("never", "mixed", extra=["--feedback-adaptive-max-consecutive-drops", "1"]), id="drained")],
    indirect=True,
)
def test_groups_drained_after_a_ready_one_do_not_count_against_the_next_step(rollout_env):
    source = rollout_env.data_source
    ready, drained = source.get_samples(2)
    stamp_outcome(ready, GroupOutcome(status=GroupStatus.READY, pool_rewards=[0, 1, 0, 1]))
    stamp_outcome(drained, GroupOutcome(status=GroupStatus.EXHAUSTED, pool_rewards=[0] * 12))

    source.record_group(ready)
    source.record_group(drained)

    assert len(source.get_samples(1)) == 1


async def two_turn_generate(input: GenerateFnInput) -> GenerateFnOutput:
    """Two rows per attempt, each a copy of the input as the session server's collect makes them."""
    rows = []
    for _ in range(2):
        row = copy.deepcopy(input.sample)
        row.response, row.response_length = "\\boxed{8}", 5
        row.tokens = input.sample.tokens + [59, 79075, 90, 23, 92]
        row.status = Sample.Status.COMPLETED
        rows.append(row)
    return GenerateFnOutput(samples=rows)


async def two_turn_reward(args, samples: list[Sample], **kwargs) -> list[float]:
    """Even attempts break the format on their second turn; odd attempts solve the task."""
    failed = samples[0].index % 2 == 0
    if failed:
        samples[1].metadata[FORMAT_FAILURE_KEY] = True
        samples[1].metadata[FORMAT_FAILURE_SPAN_KEY] = [1, 3]
    return [0 if failed else 1] * len(samples)


@pytest.mark.parametrize(
    "rollout_env",
    [
        pytest.param(
            integration_env_config(
                [
                    *_ADAPTIVE[:-1],
                    f"{__name__}.two_turn_reward",
                    "--custom-generate-function-path",
                    f"{__name__}.two_turn_generate",
                ],
                data_rows=[{"input": "What is 1+7?", "label": "two_turn"}],
            ),
            id="two_turn",
        )
    ],
    indirect=True,
)
def test_the_trainer_sees_the_pool_advantages_and_only_the_failing_turn(rollout_env):
    env = rollout_env
    out = load_and_call_train(env.args, env.data_source)
    rows = [row for group in out.samples for trajectory in group for row in trajectory]

    train_data = convert_samples_to_train_data(env.args, rows, {}, None, None)

    by_trajectory = {}
    for row, mask, reward in zip(rows, train_data["loss_masks"], train_data["rewards"], strict=True):
        by_trajectory.setdefault(row.index, []).append((row.reward, mask, reward))
    assert len(by_trajectory) == G
    for turns in by_trajectory.values():
        raw = turns[0][0]
        # pool rewards [0, 1, 0, 1]: mean 0.5, population std 0.5
        assert all(reward == pytest.approx((raw - 0.5) / (0.5 + 1e-6)) for _, _, reward in turns)
        masks = [mask for _, mask, _ in turns]
        assert masks == ([[0] * 5, [0, 1, 1, 0, 0]] if raw == 0 else [[1] * 5, [1] * 5])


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
        pytest.param(
            dict(custom_convert_samples_to_train_data_path="x.y"),
            "--custom-convert-samples-to-train-data-path",
            id="custom_conversion",
        ),
        pytest.param(dict(normalize_advantages=True), "--normalize-advantages", id="whitening"),
        pytest.param(dict(feedback_adaptive_max_consecutive_drops=0), "consecutive-drops", id="no_drops"),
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
        custom_convert_samples_to_train_data_path=None,
        normalize_advantages=False,
        feedback_adaptive_max_consecutive_drops=32,
        feedback_adaptive_chunk_size=8,
        feedback_adaptive_max_multiple=3,
        feedback_adaptive_max_retries=2,
    )

    with pytest.raises(ValueError, match=message):
        _check_adaptive_args(SimpleNamespace(**(settings | overrides)))


@pytest.mark.parametrize(
    "rollout_env",
    [
        pytest.param(
            _env(
                "never",
                "slow:mixed",
                extra=[
                    "--rollout-batch-size",
                    "2",
                    "--over-sampling-batch-size",
                    "2",
                    "--rollout-submission-granularity",
                    "sample",
                    "--feedback-probe-unseen-tasks",
                    "--feedback-adaptive-max-consecutive-drops",
                    "1",
                ],
            ),
            id="sample_granularity",
        )
    ],
    indirect=True,
)
def test_an_empty_draw_waits_for_a_group_instead_of_polling_the_source(rollout_env):
    source = rollout_env.data_source
    draw = source.get_samples
    empty_draws = []

    def counting_draw(num_samples):
        groups = draw(num_samples)
        if not groups:
            empty_draws.append(num_samples)
        return groups

    source.get_samples = counting_draw

    out = load_and_call_train(rollout_env.args, source)

    assert [group[0].label for group in out.samples] == ["slow:mixed", "slow:mixed"]
    # one empty draw per dropped flat group at most; polling would retry it on every freed sample slot
    assert 1 <= len(empty_draws) <= 4
