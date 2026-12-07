"""Per-task outcome record that feedback-driven task selection reads and checkpoints."""

import math
from dataclasses import dataclass, field
from typing import Any

from miles.rollout.feedback_sampling.group_outcome import GroupStatus


@dataclass
class TaskOutcomeTracker:
    """An exponential moving average of each task's pass rate, keyed by a stable task id.

    ``replace_on_first_visit`` follows ScaleCUA: its catalog probe sets the estimate outright, and only
    later visits blend in with weight ``alpha``. OS-Helix instead blends every visit into ``initial_pass_rate``.
    """

    alpha: float
    initial_pass_rate: float
    replace_on_first_visit: bool = False
    pass_rates: dict[str, float] = field(default_factory=dict)
    visits: dict[str, int] = field(default_factory=dict)
    # WildAWM's rollout multiplier: roughly how many groups' worth of attempts the task needed last time
    multipliers: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0 < self.alpha <= 1:
            raise ValueError(f"the pass-rate EMA weight must be in (0, 1], got {self.alpha}")
        if not 0 <= self.initial_pass_rate <= 1:
            raise ValueError(f"the initial pass rate must be in [0, 1], got {self.initial_pass_rate}")

    def pass_rate(self, task_id: str) -> float:
        return self.pass_rates.get(task_id, self.initial_pass_rate)

    def visited(self, task_id: str) -> bool:
        return task_id in self.visits

    def record(self, task_id: str, successes: list[bool]) -> None:
        """Fold one visit's successful fraction into the estimate; a visit with no scored attempt is no evidence."""
        if not successes:
            return
        fraction = sum(successes) / len(successes)
        if self.replace_on_first_visit and not self.visited(task_id):
            self.pass_rates[task_id] = fraction
        else:
            self.pass_rates[task_id] = (1 - self.alpha) * self.pass_rate(task_id) + self.alpha * fraction
        self.visits[task_id] = self.visits.get(task_id, 0) + 1

    def multiplier(self, task_id: str) -> float:
        return self.multipliers.get(task_id, 1.0)

    def record_adaptive_group(
        self, task_id: str, *, status: GroupStatus, pool_size: int, group_size: int, max_multiple: int
    ) -> None:
        """WildAWM Eq. 6: a ready pool of K attempts moves kappa toward ceil(K / G)."""
        if status == GroupStatus.READY:
            self.multipliers[task_id] = 0.2 * self.multiplier(task_id) + 0.8 * math.ceil(pool_size / group_size)
        elif status == GroupStatus.MASTERED:
            self.multipliers[task_id] = 1.0
        elif status == GroupStatus.EXHAUSTED:
            self.multipliers[task_id] = float(max_multiple)

    def state_dict(self) -> dict[str, Any]:
        return {
            "pass_rates": dict(self.pass_rates),
            "visits": dict(self.visits),
            "multipliers": dict(self.multipliers),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.pass_rates = dict(state["pass_rates"])
        self.visits = dict(state["visits"])
        # a checkpoint from before adaptive groups starts every task at kappa = 1
        self.multipliers = dict(state.get("multipliers", {}))
