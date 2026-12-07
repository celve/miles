"""Per-task outcome record that feedback-driven task selection reads and checkpoints."""

from dataclasses import dataclass, field
from typing import Any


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

    def state_dict(self) -> dict[str, Any]:
        return {"pass_rates": dict(self.pass_rates), "visits": dict(self.visits)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.pass_rates = dict(state["pass_rates"])
        self.visits = dict(state["visits"])
