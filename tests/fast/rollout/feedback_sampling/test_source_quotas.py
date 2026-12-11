import random
from collections import Counter

import pytest
from tests.fast.fixtures.rollout_fixtures import make_data_source
from tests.fast.rollout.inference_rollout.integration.utils import integration_env_config

from miles.rollout.feedback_sampling import data_source
from miles.rollout.feedback_sampling.data_source import TASK_ID_KEY, FeedbackDataSource
from miles.rollout.feedback_sampling.quotas import apportion, parse_source_quotas
from miles.utils.args.custom_view import ImmutableNamespace
from miles.utils.types import Sample

PLAN_QUOTAS = {"scalecua": 7, "hybridcua": 7, "webharbor": 12, "mobilegym": 6}
_QUOTA_ARGS = ["--feedback-source-quotas", *(f"{source}={count}" for source, count in PLAN_QUOTAS.items())]
# pool sizes far apart, as in the catalog (WebHarbor 2,771 vs MobileGym 129), and pass rates far apart too
POOL = {"scalecua": 40, "hybridcua": 50, "webharbor": 200, "mobilegym": 8}
PASS_PROBABILITY = {"scalecua": 0.9, "hybridcua": 0.5, "webharbor": 0.05, "mobilegym": 0.4}


def _rows(pool):
    rows = []
    for source, size in pool.items():
        for i in range(size):
            metadata = {"id": f"{source}:t{i}"}
            if source == "mobilegym":
                metadata["reset"] = {"task_id": f"app.T{i}", "task_seed": 1000 + i if i else None}
            rows.append({"input": f"{source} task {i}", "label": "x", "metadata": metadata})
    return rows


def _env(*extra, pool=POOL):
    return integration_env_config(
        [
            "--data-source-path",
            "miles.rollout.feedback_sampling.data_source.FeedbackDataSource",
            "--n-samples-per-prompt",
            "4",
            "--rollout-batch-size",
            "32",
            "--feedback-task-id-key",
            "id",
            *extra,
        ],
        data_rows=_rows(pool),
    )


def _source(group):
    return group[0].metadata[TASK_ID_KEY].partition(":")[0]


def _score(groups, source, rng):
    """Every attempt succeeds with its source's pass probability."""
    for group in groups:
        for sample in group:
            sample.reward = float(rng.random() < PASS_PROBABILITY[_source(group)])
            sample.status = Sample.Status.COMPLETED
        source.record_group(group)


@pytest.mark.parametrize("rollout_env", [pytest.param(_env(*_QUOTA_ARGS), id="quotas")], indirect=True)
def test_each_round_holds_the_quotas_while_each_source_tracks_its_own_pass_rate(rollout_env):
    source = rollout_env.data_source
    rng = random.Random(0)

    for _ in range(30):
        groups = source.get_samples(32)
        assert Counter(_source(group) for group in groups) == PLAN_QUOTAS
        _score(groups, source, rng)

    stats = source.source_stats()
    assert {name: stats[name]["drawn"] for name in PLAN_QUOTAS} == {k: 30 * v for k, v in PLAN_QUOTAS.items()}
    rates = {name: stats[name]["mean_pass_rate"] for name in PLAN_QUOTAS}
    assert rates["webharbor"] < rates["mobilegym"] < rates["hybridcua"] < rates["scalecua"]
    assert stats["mobilegym"]["visited"] == POOL["mobilegym"]


@pytest.mark.parametrize(
    "rollout_env,ema,min_weight",
    [
        pytest.param(_env(*_QUOTA_ARGS), 0.2, 0.1, id="quotas"),
        pytest.param(_env(), 0.1, 0.0, id="global"),
        pytest.param(
            _env(*_QUOTA_ARGS, "--feedback-pass-rate-ema", "0.3", "--feedback-min-weight", "0"), 0.3, 0.0, id="set"
        ),
    ],
    indirect=["rollout_env"],
)
def test_quotas_default_to_the_mixed_recipes_ema_and_min_weight(rollout_env, ema, min_weight, monkeypatch):
    weights = []
    real = data_source.gaussian_select
    monkeypatch.setattr(
        data_source, "gaussian_select", lambda *a, **kw: weights.append(kw["min_weight"]) or real(*a, **kw)
    )

    rollout_env.data_source.get_samples(32)

    assert rollout_env.data_source.tracker.alpha == ema
    assert set(weights) == {min_weight}


@pytest.mark.parametrize(
    "rollout_env",
    [pytest.param(_env(*_QUOTA_ARGS, "--feedback-frontier-range", "0.1", "0.9"), id="range")],
    indirect=True,
)
def test_the_per_source_frontier_counts_visited_tasks_inside_the_range(rollout_env):
    source = rollout_env.data_source
    for task_id, rate in {"webharbor:t0": 0.05, "webharbor:t1": 0.1, "webharbor:t2": 0.5, "scalecua:t0": 0.95}.items():
        source.tracker.pass_rates[task_id] = rate
        source.tracker.visits[task_id] = 1

    stats = source.source_stats()

    assert [stats[name]["frontier"] for name in ("webharbor", "scalecua", "mobilegym")] == [2, 0, 0]
    assert stats["webharbor"]["visited"] == 3


@pytest.mark.parametrize("rollout_env", [pytest.param(_env(), id="global")], indirect=True)
def test_without_quotas_the_global_selector_lets_the_mix_drift(rollout_env):
    """The behaviour quotas correct: one global Gaussian favours whichever source sits near 50%."""
    source = rollout_env.data_source
    rng = random.Random(0)
    for _ in range(30):
        groups = source.get_samples(32)
        _score(groups, source, rng)

    late = Counter(_source(group) for group in source.get_samples(320))
    assert late["webharbor"] > 1.5 * PLAN_QUOTAS["webharbor"] * 10
    assert late["mobilegym"] < PLAN_QUOTAS["mobilegym"] * 10 / 2
    assert source.source_stats() == {}


@pytest.mark.parametrize(
    "rollout_env",
    [pytest.param(_env(*_QUOTA_ARGS, pool={**POOL, "mobilegym": 2}), id="short_mobilegym")],
    indirect=True,
)
def test_a_source_short_of_tasks_hands_its_slots_to_the_others(rollout_env):
    groups = rollout_env.data_source.get_samples(32)

    counts = Counter(_source(group) for group in groups)
    assert counts["mobilegym"] == 2
    assert sum(counts.values()) == 32
    assert all(counts[name] > PLAN_QUOTAS[name] for name in ("scalecua", "hybridcua", "webharbor"))


@pytest.mark.parametrize(
    "rollout_env",
    [pytest.param(_env(*_QUOTA_ARGS, "--feedback-resample-seed-sources", "mobilegym"), id="reseed")],
    indirect=True,
)
def test_mobilegym_draws_get_a_fresh_seed_shared_by_the_group(rollout_env):
    source = rollout_env.data_source
    seeds: dict[str, set] = {}
    for _ in range(10):
        for group in source.get_samples(32):
            resets = [sample.metadata.get("reset") for sample in group]
            assert all(reset == resets[0] for reset in resets)
            if _source(group) == "mobilegym":
                seeds.setdefault(resets[0]["task_id"], set()).add(resets[0]["task_seed"])
            else:
                assert resets[0] is None

    assert seeds["app.T0"] == {None}
    assert all(len(drawn) > 1 for task, drawn in seeds.items() if task != "app.T0")
    origin = [s.metadata["reset"] for s in source.dataset.origin_samples if "reset" in s.metadata]
    assert [reset["task_seed"] for reset in origin] == [None, *range(1001, 1000 + POOL["mobilegym"])]


@pytest.mark.parametrize(
    "rollout_env",
    [pytest.param(_env(*_QUOTA_ARGS, "--feedback-resample-seed-sources", "mobilegym"), id="reseed")],
    indirect=True,
)
def test_resume_continues_the_quota_counts_and_the_seed_stream(rollout_env, tmp_path):
    source = rollout_env.data_source
    _score(source.get_samples(13), source, random.Random(0))
    source.save(tmp_path)

    resumed = make_data_source(rollout_env.args)
    resumed.load(tmp_path)

    assert resumed.source_drawn == source.source_drawn
    expected, actual = source.get_samples(13), resumed.get_samples(13)
    assert [g[0].metadata for g in actual] == [g[0].metadata for g in expected]


def test_a_draw_of_the_quota_total_gives_each_source_its_quota_whatever_came_before():
    drawn = Counter({"scalecua": 3, "webharbor": 40})
    capacity = dict.fromkeys(PLAN_QUOTAS, 100)

    assert apportion(PLAN_QUOTAS, 32, drawn=drawn, capacity=capacity) == PLAN_QUOTAS
    assert apportion(PLAN_QUOTAS, 64, drawn=drawn, capacity=capacity) == {k: 2 * v for k, v in PLAN_QUOTAS.items()}


def test_small_draws_add_up_to_the_quotas():
    drawn: Counter[str] = Counter()
    capacity = dict.fromkeys(PLAN_QUOTAS, 100)
    for k in [1, 3, 5, 2, 1, 4, 7, 9]:
        drawn.update(apportion(PLAN_QUOTAS, k, drawn=drawn, capacity=capacity))

    assert drawn == PLAN_QUOTAS


def test_slots_go_past_capacity_only_once_every_source_is_full():
    capacity = {"scalecua": 2, "hybridcua": 0, "webharbor": 3, "mobilegym": 1}

    assert apportion(PLAN_QUOTAS, 6, drawn={}, capacity=capacity) == {
        "scalecua": 2,
        "hybridcua": 0,
        "webharbor": 3,
        "mobilegym": 1,
    }
    assert sum(apportion(PLAN_QUOTAS, 20, drawn={}, capacity=capacity).values()) == 20
    with pytest.raises(ValueError, match="no source"):
        apportion(PLAN_QUOTAS, 4, drawn={}, capacity=dict.fromkeys(PLAN_QUOTAS, 0))


@pytest.mark.parametrize(
    "entries,message",
    [
        pytest.param(["webharbor=12", "mobilegym=3"], "under the floor of 4", id="under_floor"),
        pytest.param(["webharbor"], "SOURCE=COUNT", id="no_count"),
        pytest.param(["webharbor=12", "webharbor=6"], "distinct", id="duplicate"),
        pytest.param(["webharbor=many"], "integer", id="not_a_number"),
    ],
)
def test_rejects_malformed_quotas(entries, message):
    with pytest.raises(ValueError, match=message):
        parse_source_quotas(entries, min_quota=4)


@pytest.mark.parametrize("rollout_env", [pytest.param(_env(*_QUOTA_ARGS), id="quotas")], indirect=True)
def test_a_source_in_the_data_without_a_quota_is_refused(rollout_env):
    args = {
        **dict(rollout_env.data_source.args),
        "feedback_source_quotas": ["scalecua=7", "hybridcua=7", "webharbor=12"],
    }

    with pytest.raises(ValueError, match="mobilegym, which --feedback-source-quotas omits"):
        FeedbackDataSource(ImmutableNamespace.model_validate(args))
