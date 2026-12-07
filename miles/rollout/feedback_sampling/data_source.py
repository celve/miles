"""A rollout data source that chooses tasks by how the policy did on them before.

Select it with ``--data-source-path miles.rollout.feedback_sampling.data_source.FeedbackDataSource``.
The rollout loop reports every completed group through ``record_group``, dynamically filtered ones
included, and the source folds each group's successful fraction into that task's pass-rate estimate.
See docs/advanced/algorithms/feedback-task-sampling.md for the ScaleCUA and OS-Helix settings.
"""

import inspect
import logging
import random
from pathlib import Path
from typing import Literal

from miles.rollout.data_source import RolloutDataResumeMismatch, RolloutDataSource
from miles.rollout.feedback_sampling.selection import frontier_select, gaussian_select
from miles.rollout.feedback_sampling.tracker import TaskOutcomeTracker
from miles.rollout.inference_rollout.inference_rollout_common import InferenceRolloutFn
from miles.utils.args.schema import A, Arg, BaseConfig
from miles.utils.function_registry import load_function
from miles.utils.simple_checkpointer import has_simple_checkpoint, load_simple_checkpoint, save_simple_checkpoint
from miles.utils.types import Sample

logger = logging.getLogger(__name__)

TASK_ID_KEY = "feedback_task_id"
_STATE_DIRNAME = "feedback_sampling"


class FeedbackSamplingConfig(BaseConfig):
    feedback_task_selector: A[
        Literal["frontier", "gaussian"],
        Arg(
            type_parser=str,
            choices=["frontier", "gaussian"],
            help=(
                "`frontier` (ScaleCUA): draw most of the batch by Gaussian weight from a shortlist of the "
                "highest-weight eligible tasks and the rest uniformly from the other eligible tasks. "
                "`gaussian` (OS-Helix): draw every task by its Gaussian weight."
            ),
        ),
    ] = "gaussian"
    feedback_pass_rate_ema: A[
        float,
        Arg(help="Weight of a visit's successful fraction in the pass-rate update (ScaleCUA 0.2, OS-Helix 0.1)."),
    ] = 0.1
    feedback_initial_pass_rate: A[float, Arg(help="Pass-rate estimate of a task never visited.")] = 0.5
    feedback_probe_unseen_tasks: A[
        bool,
        Arg(
            help=(
                "Visit every task once, in seeded random order, before selecting by weight, and let that first "
                "visit set the task's estimate outright (ScaleCUA's catalog probe)."
            )
        ),
    ] = False
    feedback_gaussian_sigma: A[
        float, Arg(help="Width of the weight exp(-(p - 0.5)^2 / (2 sigma^2)) (OSWorld 0.25, ScienceBoard 0.15).")
    ] = 0.25
    feedback_min_weight: A[float, Arg(help="Floor on a task's Gaussian weight (OS-Helix 0.1).")] = 0.0
    feedback_frontier_range: A[
        list[float],
        Arg(
            type_parser=float,
            nargs=2,
            help="`frontier`: pass-rate range [low, high] a task must be in to be drawn (ScaleCUA's §3.3 example: 0.1 0.9).",
        ),
    ] = [0.0, 1.0]
    feedback_frontier_shortlist_factor: A[
        int, Arg(help="`frontier`: the shortlist holds this many times the requested number of tasks.")
    ] = 3
    feedback_frontier_explore_fraction: A[
        float, Arg(help="`frontier`: share of each draw taken uniformly from eligible tasks outside the shortlist.")
    ] = 0.2
    feedback_success_threshold: A[float, Arg(help="An attempt succeeds when its reward is above this value.")] = 0.0
    feedback_task_id_key: A[
        str | None,
        Arg(
            help=(
                "Metadata key holding a task's stable id, so the estimates survive a reordered or extended "
                "dataset. Unset, a task is its row number in --prompt-data."
            )
        ),
    ] = None


class FeedbackDataSource(RolloutDataSource):
    config_class = FeedbackSamplingConfig

    def __init__(self, args):
        _check_args(args)
        super().__init__(args)
        self.tracker = TaskOutcomeTracker(
            alpha=args.feedback_pass_rate_ema,
            initial_pass_rate=args.feedback_initial_pass_rate,
            replace_on_first_visit=args.feedback_probe_unseen_tasks,
        )
        self.rows = list(range(len(self.dataset.origin_samples)))
        self.task_ids = [
            _task_id(sample, row, args.feedback_task_id_key) for row, sample in enumerate(self.dataset.origin_samples)
        ]
        for sample, task_id in zip(self.dataset.origin_samples, self.task_ids, strict=True):
            sample.metadata[TASK_ID_KEY] = task_id
        self.probe_order = random.Random(args.rollout_seed + 1).sample(self.rows, len(self.rows))
        # probed tasks whose outcome has not come back; not checkpointed, so a resume probes them again
        self.probing: set[str] = set()
        self.rng = random.Random(args.rollout_seed)

    def get_samples(self, num_samples: int) -> list[list[Sample]]:
        rows = self._next_probe_rows(num_samples) if self.args.feedback_probe_unseen_tasks else []
        rows += self._select_rows(num_samples - len(rows))
        return [self._make_group(self.dataset.origin_samples[row]) for row in rows]

    def record_group(self, group: list[Sample | list[Sample]]) -> None:
        task_id = _first_sample(group).metadata[TASK_ID_KEY]
        self.probing.discard(task_id)
        successes = [
            reward > self.args.feedback_success_threshold
            for trajectory in group
            if (reward := _scored_reward(self.args, trajectory)) is not None
        ]
        self.tracker.record(task_id, successes)

    def save(self, directory: Path) -> None:
        super().save(directory)
        state = {
            "tracker": self.tracker.state_dict(),
            "rng": self.rng.getstate(),
        }
        save_simple_checkpoint(directory=directory / _STATE_DIRNAME, data=state)

    def load(self, directory: Path) -> None:
        super().load(directory)
        if not has_simple_checkpoint(directory / _STATE_DIRNAME):
            raise RolloutDataResumeMismatch(
                "the checkpoint holds no feedback-sampling state, so every task starts unvisited"
            )
        state = load_simple_checkpoint(directory=directory / _STATE_DIRNAME)
        self.tracker.load_state_dict(state["tracker"])
        self.rng.setstate(state["rng"])

    def _next_probe_rows(self, num_samples: int) -> list[int]:
        """Unvisited tasks not already out for a probe; one whose probe came back unscored is probed again."""
        rows: list[int] = []
        for row in self.probe_order:
            if len(rows) == num_samples:
                break
            task_id = self.task_ids[row]
            if not self.tracker.visited(task_id) and task_id not in self.probing:
                self.probing.add(task_id)
                rows.append(row)
        return rows

    def _select_rows(self, num_samples: int) -> list[int]:
        if num_samples == 0:
            return []
        args = self.args
        pass_rate = lambda row: self.tracker.pass_rate(self.task_ids[row])  # noqa: E731
        weighting = dict(sigma=args.feedback_gaussian_sigma, min_weight=args.feedback_min_weight, rng=self.rng)
        if args.feedback_task_selector == "gaussian":
            return gaussian_select(self.rows, pass_rate, num_samples, **weighting)
        return frontier_select(
            self.rows,
            pass_rate,
            num_samples,
            eligible_range=tuple(args.feedback_frontier_range),
            shortlist_factor=args.feedback_frontier_shortlist_factor,
            explore_fraction=args.feedback_frontier_explore_fraction,
            **weighting,
        )


def _check_args(args) -> None:
    if args.partial_rollout:
        raise ValueError("FeedbackDataSource keeps no buffer for --partial-rollout's aborted groups")
    if not args.rollout_global_dataset:
        raise ValueError(
            "FeedbackDataSource selects from the --prompt-data dataset; drop --disable-rollout-global-dataset"
        )
    rollout_fn = load_function(args.rollout_function_path.path)
    # Only InferenceRolloutFn's loop reports completed groups; under any other the estimates would never move.
    if not (inspect.isclass(rollout_fn) and issubclass(rollout_fn, InferenceRolloutFn)):
        raise ValueError(
            f"FeedbackDataSource needs a rollout function built on InferenceRolloutFn, got {args.rollout_function_path.path}"
        )
    low, high = args.feedback_frontier_range
    if not 0 <= low <= high <= 1:
        raise ValueError(f"--feedback-frontier-range must satisfy 0 <= low <= high <= 1, got {low} {high}")
    if args.feedback_gaussian_sigma <= 0:
        raise ValueError("--feedback-gaussian-sigma must be positive")
    if not 0 <= args.feedback_frontier_explore_fraction <= 1:
        raise ValueError("--feedback-frontier-explore-fraction must be in [0, 1]")
    if args.feedback_frontier_shortlist_factor < 1:
        raise ValueError("--feedback-frontier-shortlist-factor must be at least 1")


def _task_id(sample: Sample, row: int, key: str | None) -> str:
    if key is None:
        return str(row)
    if (task_id := sample.metadata.get(key)) is None:
        raise ValueError(f"--prompt-data row {row} has no metadata[{key!r}] for --feedback-task-id-key")
    return str(task_id)


def _first_sample(group: list[Sample | list[Sample]]) -> Sample:
    first = group[0]
    return first[0] if isinstance(first, list) else first


def _scored_reward(args, trajectory: Sample | list[Sample]) -> float | None:
    """The trajectory's reward, or None for an attempt the infrastructure lost (aborted or unscored)."""
    rows = trajectory if isinstance(trajectory, list) else [trajectory]
    if any(row.status == Sample.Status.ABORTED or row.reward is None for row in rows):
        return None
    return rows[0].get_reward_value(args)
