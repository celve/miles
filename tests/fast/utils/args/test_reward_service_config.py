"""--reward-service-config, read and checked at startup against the pools and models its scorers name."""

import pytest
import yaml
from tests.fast.fixtures.args_fixtures import parse_fsdp_test_config

from miles.rollout.rm_hub.vlm_judge import JudgeRubric, ScoreField

RUBRIC = JudgeRubric(instructions="Rate it.", fields={"adherence": ScoreField(1, 10)})
NOT_A_RUBRIC = "Rate it."
_POOL = dict(name="hpsv3", scorer_path="unused.Scorer", num_workers=1, uses_gpu=True, batch_size=4)
_HPSV3 = dict(name="hpsv3", pool="hpsv3", zero_on_failure=False, timeout_secs=60)
_JUDGE = dict(
    name="judge", model="judge", clip_rubric_path=f"{__name__}.RUBRIC", zero_on_failure=True, timeout_secs=300
)
_POLICY = "  - name: policy\n    server_groups:\n      - {worker_type: regular, num_gpus: 1}\n"


def _model(*, name: str = "judge", role: str | None = "reward", kind: str = "text") -> str:
    return (
        f"  - name: {name}\n    model_path: /models/{name}\n    update_weights: false\n"
        + (f"    role: {role}\n" if role is not None else "")
        + f"    server_groups:\n      - {{worker_type: regular, num_gpus: 1, engine_kind: {kind}}}\n"
    )


def _parse(tmp_path, scorers: list[dict], *, models: str | None = None, pools: bool = True, argv=()):
    (tmp_path / "service.yaml").write_text(yaml.safe_dump(scorers))
    (tmp_path / "pools.yaml").write_text(yaml.safe_dump([_POOL]))
    (tmp_path / "sglang.yaml").write_text("sglang:\n" + _POLICY + (_model() if models is None else models))
    pool_argv = ("--reward-pool-config", str(tmp_path / "pools.yaml")) if pools else ()
    return parse_fsdp_test_config(
        "--reward-service-config",
        str(tmp_path / "service.yaml"),
        *pool_argv,
        "--sglang-config",
        str(tmp_path / "sglang.yaml"),
        "--rollout-num-gpus",
        "2",
        "--num-gpus-per-node",
        "4",
        *argv,
    )


def test_a_pool_and_a_judge_share_one_list_of_names(tmp_path):
    hpsv3, judge = _parse(tmp_path, [_HPSV3, _JUDGE]).reward_service

    assert (hpsv3.name, hpsv3.pool, hpsv3.model, hpsv3.zero_on_failure, hpsv3.max_retries) == (
        "hpsv3",
        "hpsv3",
        None,
        False,
        3,
    )
    assert (judge.model, judge.rubric_paths, judge.timeout_secs) == ("judge", {"clip": f"{__name__}.RUBRIC"}, 300)


def test_a_run_without_the_flag_has_no_scorers():
    assert parse_fsdp_test_config().reward_service == []


@pytest.mark.parametrize(
    ("scorers", "models", "rule"),
    [
        pytest.param(
            [_HPSV3, _JUDGE | dict(name="hpsv3")], None, r"unique, but \['hpsv3'\] repeat", id="repeated-name"
        ),
        pytest.param([_HPSV3 | dict(model="judge")], None, "exactly one of pool and model", id="pool-and-model"),
        pytest.param([dict(_HPSV3, pool=None)], None, "exactly one of pool and model", id="neither"),
        pytest.param(
            [_HPSV3 | dict(pool="pick")], None, "pool 'pick', not in --reward-pool-config", id="unknown-pool"
        ),
        pytest.param(
            [_HPSV3 | dict(clip_rubric_path=f"{__name__}.RUBRIC")], None, "judge-only", id="pool-with-a-rubric"
        ),
        pytest.param([_HPSV3 | dict(max_concurrency=4)], None, "judge-only", id="pool-with-max-concurrency"),
        pytest.param([_HPSV3 | dict(max_retries=0)], None, "a pool makes one attempt", id="pool-with-max-retries"),
        pytest.param(
            [_HPSV3 | dict(retry_initial_delay_secs=1.0)], None, "a pool makes one attempt", id="pool-with-retry-delay"
        ),
        pytest.param(
            [_JUDGE | dict(model="jugde")], None, "model 'jugde', not in --sglang-config", id="unknown-model"
        ),
        pytest.param([_JUDGE], _model(role=None), "must have role: reward", id="not-a-reward-model"),
        pytest.param([_JUDGE | dict(clip_rubric_path=None)], None, "needs image_rubric_path", id="no-rubric"),
        pytest.param(
            [_JUDGE | dict(image_rubric_path=f"{__name__}.NOT_A_RUBRIC")],
            None,
            "is not a JudgeRubric",
            id="not-a-rubric",
        ),
    ],
)
def test_each_broken_rule_is_named(tmp_path, scorers, models, rule):
    with pytest.raises(ValueError, match=f"--reward-service-config breaks these rules: .*{rule}"):
        _parse(tmp_path, scorers, models=models)


def test_a_diffusion_model_is_no_judge(tmp_path):
    models = _model(name="generator", role=None, kind="diffusion")
    with pytest.raises(ValueError, match="judge model 'generator' must have role: reward"):
        _parse(tmp_path, [_JUDGE | dict(model="generator")], models=models, argv=("--router", "miles"))


def test_the_v1_rollout_cannot_reach_the_service(tmp_path, monkeypatch):
    monkeypatch.setenv("MILES_USE_LEGACY_ROLLOUT_V1", "1")
    class_based = "miles.rollout.inference_rollout.inference_rollout_common.InferenceRolloutFn"
    argv = ("--rollout-function-path", class_based, "--eval-function-path", class_based)
    with pytest.raises(ValueError, match="needs the v2 rollout"):
        _parse(tmp_path, [_JUDGE], pools=False, argv=argv)


@pytest.mark.parametrize("flag", ["--rollout-function-path", "--eval-function-path"])
def test_a_plain_rollout_function_cannot_reach_the_service(tmp_path, flag):
    with pytest.raises(ValueError, match="class-based rollout and eval functions"):
        _parse(tmp_path, [_JUDGE], pools=False, argv=(flag, "miles.rollout.sglang_rollout.generate_rollout"))
