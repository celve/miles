import pydantic
import yaml

from miles.backends.sglang_utils.sglang_config import EngineKind, SglangConfig
from miles.utils.args.configs.reward_pool import RewardPoolConfig, _plain_rollout_functions
from miles.utils.environ import use_legacy_rollout_v1
from miles.utils.file_arg_utils import resolve_file_arg
from miles.utils.function_registry import load_function
from miles.utils.pydantic_utils import FrozenStrictBaseModel


class RewardScorerConfig(FrozenStrictBaseModel):
    """One scorer a reward function names in `reward_service.score`: a reward `pool` or a detached text `model` judge.

    An item that fails gets 0.0 with `zero_on_failure`, else None, which drops its group. A judge retries a failed
    attempt `max_retries` times; a pool makes one attempt, so a pool scorer sets neither retry field. A judge scores the media it has a rubric for: a `JudgeRubric` at `image_rubric_path` or
    `clip_rubric_path`.
    """

    name: str
    pool: str | None = None
    model: str | None = None
    image_rubric_path: str | None = None
    clip_rubric_path: str | None = None
    zero_on_failure: bool
    timeout_secs: float = pydantic.Field(gt=0)
    max_retries: int = pydantic.Field(default=3, ge=0)
    retry_initial_delay_secs: float = pydantic.Field(default=1.0, ge=0)
    max_concurrency: int | None = pydantic.Field(default=None, ge=1)

    @property
    def rubric_paths(self) -> dict[str, str]:
        paths = {"image": self.image_rubric_path, "clip": self.clip_rubric_path}
        return {medium: path for medium, path in paths.items() if path is not None}


def compute_reward_service(args, *, sglang: SglangConfig, pools: list[RewardPoolConfig]) -> list[RewardScorerConfig]:
    """The run's scorers from `--reward-service-config`, each checked against the pools and models it names."""
    if args.reward_service_config is None:
        return []
    entries = yaml.safe_load(resolve_file_arg(args.reward_service_config)) or []
    assert isinstance(
        entries, list
    ), f"--reward-service-config must hold a list of scorers, got {type(entries).__name__}"
    scorers = [RewardScorerConfig(**entry) for entry in entries]
    if problems := _broken_rules(args, scorers, sglang=sglang, pools=pools):
        raise ValueError(f"--reward-service-config breaks these rules: {'; '.join(problems)}")
    return scorers


def _broken_rules(args, scorers: list[RewardScorerConfig], *, sglang: SglangConfig, pools) -> list[str]:
    problems = []
    names = [scorer.name for scorer in scorers]
    if duplicates := sorted({name for name in names if names.count(name) > 1}):
        problems.append(f"scorer names must be unique, but {duplicates} repeat")
    pool_names = {pool.name for pool in pools}
    models = {model.name: model for model in sglang.models}
    for scorer in scorers:
        if (scorer.pool is None) == (scorer.model is None):
            problems.append(f"scorer {scorer.name!r} must name exactly one of pool and model")
        elif scorer.pool is not None:
            if scorer.pool not in pool_names:
                problems.append(f"scorer {scorer.name!r} names pool {scorer.pool!r}, not in --reward-pool-config")
            if scorer.rubric_paths or scorer.max_concurrency is not None:
                problems.append(f"pool scorer {scorer.name!r} sets judge-only rubric paths or max_concurrency")
            if retry_fields := sorted({"max_retries", "retry_initial_delay_secs"} & scorer.model_fields_set):
                problems.append(f"pool scorer {scorer.name!r} sets {retry_fields}, but a pool makes one attempt")
        else:
            problems.extend(_judge_problems(scorer, models.get(scorer.model)))
    if scorers and (use_legacy_rollout_v1() or _plain_rollout_functions(args)):
        # Only the v2 rollout's class-based functions build the keyword arguments the service rides in.
        problems.append("the service needs the v2 rollout and class-based rollout and eval functions")
    return problems


def _judge_problems(scorer: RewardScorerConfig, model) -> list[str]:
    # Local: rm_hub imports the argument configs this module belongs to.
    from miles.rollout.rm_hub.vlm_judge import JudgeRubric

    if model is None:
        return [f"scorer {scorer.name!r} names model {scorer.model!r}, not in --sglang-config"]
    problems = []
    if not model.detached or model.update_weights:
        problems.append(f"judge model {model.name!r} must be detached with update_weights: false")
    if any(group.engine_kind != EngineKind.TEXT for group in model.server_groups):
        problems.append(f"judge model {model.name!r} must be a text model")
    if not scorer.rubric_paths:
        problems.append(f"judge scorer {scorer.name!r} needs image_rubric_path or clip_rubric_path")
    for medium, path in scorer.rubric_paths.items():
        if not isinstance(load_function(path), JudgeRubric):
            problems.append(f"judge scorer {scorer.name!r}'s {medium}_rubric_path {path!r} is not a JudgeRubric")
    return problems
