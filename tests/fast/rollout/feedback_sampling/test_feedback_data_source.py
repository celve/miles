import asyncio
from types import SimpleNamespace

import pytest
from tests.fast.fixtures.rollout_fixtures import make_data_source
from tests.fast.rollout.inference_rollout.integration.utils import (
    MIXED_DATA_ROWS,
    filter_by_reward,
    integration_env_config,
    load_and_call_train,
)

from miles.rollout.data_source import RolloutDataResumeMismatch, RolloutDataSource
from miles.rollout.feedback_sampling.data_source import TASK_ID_KEY, _check_args
from miles.rollout.inference_rollout import inference_rollout_train
from miles.utils.args.custom_function import CustomFunctionConfig
from miles.utils.function_registry import function_registry
from miles.utils.types import Sample

_FEEDBACK = ["--data-source-path", "miles.rollout.feedback_sampling.data_source.FeedbackDataSource"]
# MIXED_DATA_ROWS row 2 has a wrong label, so every attempt at it scores 0; the mock server solves the rest.
_FAILING_TASK = "2"


def _feedback_env(*extra: str, rows=MIXED_DATA_ROWS):
    return integration_env_config(
        [*_FEEDBACK, "--n-samples-per-prompt", "2", "--rollout-batch-size", "3", *extra], data_rows=rows
    )


@pytest.mark.parametrize(
    "rollout_env",
    [pytest.param(_feedback_env("--dynamic-sampling-filter-path", "test:filter_by_reward"), id="filtered")],
    indirect=True,
)
def test_groups_the_dynamic_filter_drops_still_update_their_task(rollout_env):
    env = rollout_env

    with function_registry.temporary("test:filter_by_reward", filter_by_reward):
        out = load_and_call_train(env.args, env.data_source)

    assert {group[0].reward for group in out.samples} == {1}
    tracker = env.data_source.tracker
    assert tracker.visited(_FAILING_TASK)
    assert tracker.pass_rate(_FAILING_TASK) < 0.5
    assert all(tracker.pass_rate(task) > 0.5 for task in tracker.visits if task != _FAILING_TASK)


@pytest.mark.parametrize(
    "rollout_env",
    [pytest.param(_feedback_env("--feedback-task-selector", "frontier", "--feedback-probe-unseen-tasks"), id="probe")],
    indirect=True,
)
def test_probe_visits_every_task_before_selecting_by_weight(rollout_env):
    env = rollout_env
    source = env.data_source

    probed = source.get_samples(4)

    assert sorted(_task_ids(probed)) == ["0", "1", "2", "3"]
    assert all(len(group) == 2 for group in source.get_samples(2))


@pytest.mark.parametrize(
    "rollout_env",
    [pytest.param(_feedback_env("--feedback-task-selector", "frontier", "--feedback-probe-unseen-tasks"), id="probe")],
    indirect=True,
)
def test_a_probe_that_comes_back_unscored_is_probed_again(rollout_env):
    source = rollout_env.data_source
    lost, *others = source.get_samples(4)
    for sample in lost:
        sample.status = Sample.Status.ABORTED

    source.record_group(lost)

    assert _task_ids(source.get_samples(1)) == _task_ids([lost])


async def slow_reward(args, sample, **kwargs):
    if sample.label == "boom":
        await asyncio.sleep(0.15)
        raise RuntimeError("boom")
    if sample.label == "slow":
        await asyncio.sleep(0.3)
    return 1


async def _slow_worker_urls(args):
    await asyncio.sleep(1.0)
    return []


@pytest.mark.parametrize(
    "rollout_env",
    [
        pytest.param(
            integration_env_config(
                [
                    *_FEEDBACK,
                    "--n-samples-per-prompt",
                    "2",
                    "--over-sampling-batch-size",
                    "2",
                    "--custom-rm-path",
                    f"{__name__}.slow_reward",
                ],
                data_rows=[{"input": "What is 1+7?", "label": "fast"}, {"input": "What is 1+8?", "label": "slow"}],
            ),
            id="drain",
        )
    ],
    indirect=True,
)
def test_a_group_that_finishes_while_the_step_aborts_still_updates_its_task(rollout_env, monkeypatch):
    """The batch fills with the fast task; the slow one finishes scoring during the abort's own awaits."""
    env = rollout_env
    monkeypatch.setattr(inference_rollout_train, "get_worker_urls", _slow_worker_urls)

    out = load_and_call_train(env.args, env.data_source)

    assert [group[0].label for group in out.samples] == ["fast"]
    assert sorted(env.data_source.tracker.visits) == ["0", "1"]


@pytest.mark.parametrize("rollout_env", [pytest.param(_feedback_env(), id="gaussian")], indirect=True)
def test_resume_restores_estimates_and_the_draws_that_follow(rollout_env, tmp_path):
    env = rollout_env
    source = env.data_source
    load_and_call_train(env.args, source)
    assert source.tracker.visits
    source.save(tmp_path)

    resumed = make_data_source(env.args)
    resumed.load(tmp_path)

    assert resumed.tracker == source.tracker
    assert _task_ids(resumed.get_samples(8)) == _task_ids(source.get_samples(8))


@pytest.mark.parametrize("rollout_env", [pytest.param(_feedback_env(), id="gaussian")], indirect=True)
def test_a_checkpoint_without_feedback_state_is_a_resume_mismatch(rollout_env, tmp_path):
    env = rollout_env
    RolloutDataSource(env.args).save(tmp_path)

    with pytest.raises(RolloutDataResumeMismatch, match="no feedback-sampling state"):
        env.data_source.load(tmp_path)


def _settings(**overrides):
    defaults = dict(
        rollout_global_dataset=True,
        rollout_function_path=CustomFunctionConfig(
            path="miles.rollout.inference_rollout.inference_rollout_common.InferenceRolloutFn"
        ),
        feedback_frontier_range=[0.0, 1.0],
        feedback_gaussian_sigma=0.25,
        feedback_frontier_explore_fraction=0.2,
        feedback_frontier_shortlist_factor=3,
        partial_rollout=False,
        feedback_adaptive_group=False,
    )
    return SimpleNamespace(**(defaults | overrides))


@pytest.mark.parametrize(
    "overrides,message",
    [
        pytest.param(dict(feedback_frontier_range=[0.9, 0.1]), "--feedback-frontier-range", id="inverted_range"),
        pytest.param(dict(feedback_gaussian_sigma=0.0), "--feedback-gaussian-sigma", id="zero_sigma"),
        pytest.param(dict(rollout_global_dataset=False), "--disable-rollout-global-dataset", id="no_dataset"),
        pytest.param(dict(partial_rollout=True), "--partial-rollout", id="partial_rollout"),
        pytest.param(
            dict(rollout_function_path=CustomFunctionConfig(path="miles.rollout.sglang_rollout.generate_rollout")),
            "InferenceRolloutFn",
            id="loop_without_the_hook",
        ),
        pytest.param(
            dict(
                rollout_function_path=CustomFunctionConfig(
                    path="miles.rollout.fully_async_rollout.FullyAsyncRolloutFn"
                )
            ),
            "InferenceRolloutFn",
            id="fully_async",
        ),
    ],
)
def test_rejects_settings_it_cannot_honor(overrides, message):
    with pytest.raises(ValueError, match=message):
        _check_args(_settings(**overrides))


def _task_ids(groups):
    return [group[0].metadata[TASK_ID_KEY] for group in groups]


@pytest.mark.parametrize(
    "rollout_env",
    [
        pytest.param(
            integration_env_config(
                [
                    *_FEEDBACK,
                    "--n-samples-per-prompt",
                    "2",
                    "--over-sampling-batch-size",
                    "3",
                    "--custom-rm-path",
                    f"{__name__}.slow_reward",
                ],
                data_rows=[
                    {"input": "What is 1+7?", "label": "fast"},
                    {"input": "What is 1+8?", "label": "boom"},
                    {"input": "What is 1+9?", "label": "slow"},
                ],
            ),
            id="drain_with_error",
        )
    ],
    indirect=True,
)
def test_a_group_failing_during_the_drain_does_not_hide_the_ones_settling_after_it(rollout_env, monkeypatch):
    env = rollout_env
    monkeypatch.setattr(inference_rollout_train, "get_worker_urls", _slow_worker_urls)

    with pytest.raises(RuntimeError, match="boom"):
        load_and_call_train(env.args, env.data_source)

    assert sorted(env.data_source.tracker.visits) == ["0", "2"]
