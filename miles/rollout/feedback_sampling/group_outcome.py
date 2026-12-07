"""What a WildAWM adaptive group carries between the data source, its runner, the filters and the tracker.

Kept free of rollout imports, so the filters and the reward normalizer can read it without an import cycle.
"""

import math
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

from miles.rollout.filter_hub.base_types import FilterOutput, iter_samples
from miles.utils.types import Sample

PLAN_KEY = "adaptive_group_plan"
OUTCOME_KEY = "adaptive_group_outcome"
# A generate or reward function sets this on the row (turn) whose output broke the required format.
FORMAT_FAILURE_KEY = "format_failure"
# Optional [start, end) of that turn in the row's response tokens, for a row that holds several turns.
FORMAT_FAILURE_SPAN_KEY = "format_failure_token_span"


class GroupStatus(str, Enum):
    READY = "ready"
    MASTERED = "mastered"
    EXHAUSTED = "exhausted"
    # too few attempts survived infrastructure failures to fill the group
    FAILED = "failed"


@dataclass(frozen=True)
class AdaptiveGroupPlan:
    initial_launch: int
    chunk_size: int
    max_launch: int
    max_retries: int
    success_threshold: float

    @classmethod
    def for_multiplier(
        cls,
        kappa: float,
        *,
        group_size: int,
        chunk_size: int,
        max_multiple: int,
        max_retries: int,
        success_threshold: float,
    ) -> "AdaptiveGroupPlan":
        """WildAWM Eq. 5: launch min(cap, G + C (round(kappa) - 1)) up front."""
        max_launch = max_multiple * group_size
        rounded = math.floor(kappa + 0.5)
        return cls(
            initial_launch=min(max_launch, group_size + chunk_size * max(rounded - 1, 0)),
            chunk_size=chunk_size,
            max_launch=max_launch,
            max_retries=max_retries,
            success_threshold=success_threshold,
        )


@dataclass(frozen=True)
class GroupOutcome:
    status: GroupStatus
    pool_rewards: list[float]


def stamp_plan(group: list[Sample], plan: AdaptiveGroupPlan) -> None:
    for sample in group:
        sample.metadata[PLAN_KEY] = asdict(plan)


def read_plan(group: list[Sample]) -> AdaptiveGroupPlan | None:
    if (plan := group[0].metadata.get(PLAN_KEY)) is None:
        return None
    return AdaptiveGroupPlan(**plan)


def stamp_outcome(group: list[Sample | list[Sample]], outcome: GroupOutcome) -> None:
    for sample in iter_samples(group):
        sample.metadata[OUTCOME_KEY] = {"status": outcome.status.value, "pool_rewards": list(outcome.pool_rewards)}


def read_outcome(group: list[Sample | list[Sample]]) -> GroupOutcome | None:
    if (outcome := next(iter_samples(group)).metadata.get(OUTCOME_KEY)) is None:
        return None
    return GroupOutcome(status=GroupStatus(outcome["status"]), pool_rewards=outcome["pool_rewards"])


def apply_adaptive_group_filter(args: Any, group: list[Sample | list[Sample]], **kwargs) -> FilterOutput:
    """A mastered, exhausted or failed adaptive group has no reward contrast to train on this step."""
    outcome = read_outcome(group)
    if outcome is None or outcome.status == GroupStatus.READY:
        return FilterOutput(keep=True)
    return FilterOutput(keep=False, reason=f"adaptive_group_{outcome.status.value}")
