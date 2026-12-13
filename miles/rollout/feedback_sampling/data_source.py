"""A rollout data source that chooses tasks by how the policy did on them before.

Select it with ``--data-source-path miles.rollout.feedback_sampling.data_source.FeedbackDataSource``.
The rollout loop reports every completed group through ``record_group``, dynamically filtered ones
included, and the source folds each group's successful fraction into that task's pass-rate estimate.
See docs/advanced/algorithms/feedback-task-sampling.md for the ScaleCUA and OS-Helix settings.
"""

import inspect
import logging
import random
from collections import Counter
from pathlib import Path
from typing import Literal

from miles.rollout.data_source import RolloutDataResumeMismatch, RolloutDataSource
from miles.rollout.feedback_sampling.group_outcome import AdaptiveGroupPlan, GroupStatus, read_outcome, stamp_plan
from miles.rollout.feedback_sampling.quotas import apportion, parse_source_quotas, source_of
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
        float | None,
        Arg(
            help=(
                "Weight of a visit's successful fraction in the pass-rate update (ScaleCUA 0.2, OS-Helix 0.1). "
                "Unset: 0.1, or 0.2 with --feedback-source-quotas."
            )
        ),
    ] = None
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
    feedback_min_weight: A[
        float | None,
        Arg(help="Floor on a task's Gaussian weight (OS-Helix 0.1). Unset: 0, or 0.1 with --feedback-source-quotas."),
    ] = None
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
    feedback_adaptive_group: A[
        bool,
        Arg(
            help=(
                "WildAWM: size each task's pool of attempts by its reward contrast, keep --n-samples-per-prompt "
                "of a pool whose rewards differ, with advantages over the whole pool, and drop mastered and "
                "exhausted tasks for the step."
            )
        ),
    ] = False
    feedback_adaptive_chunk_size: A[
        int, Arg(help="Attempts added each time an adaptive pool has no reward contrast yet (WildAWM C=8).")
    ] = 8
    feedback_adaptive_max_multiple: A[
        int, Arg(help="An adaptive pool holds at most this many times --n-samples-per-prompt attempts (WildAWM 3).")
    ] = 3
    feedback_adaptive_max_retries: A[
        int, Arg(help="Retries of an adaptive attempt that the sandbox or engine lost before it is left out.")
    ] = 2
    feedback_adaptive_mastery_reward: A[
        float,
        Arg(
            help=(
                "An adaptive task is mastered when all --n-samples-per-prompt base attempts score at least this; "
                "partial credit below it is not a solve."
            )
        ),
    ] = 1.0
    feedback_adaptive_max_consecutive_drops: A[
        int,
        Arg(
            help=(
                "Stop drawing once this many adaptive groups issued since the last ready one were mastered, "
                "exhausted or lost. The groups still in flight settle; if the batch is still short, the step "
                "fails, as the catalog has no task with reward contrast left to fill it."
            )
        ),
    ] = 32
    feedback_source_quotas: A[
        list[str] | None,
        Arg(
            type_parser=str,
            nargs="+",
            help=(
                "SOURCE=COUNT per source, e.g. scalecua=7 hybridcua=7 webharbor=12 mobilegym=6: each draw takes "
                "tasks from each source in these proportions (exactly these counts for a draw of their total), and "
                "the selector picks within each source. A source with fewer tasks than its slots hands the rest "
                "to the others. Every source in --prompt-data needs a quota. Unset, tasks are drawn from one pool."
            ),
        ),
    ] = None
    feedback_source_min_quota: A[int, Arg(help="Floor on each --feedback-source-quotas count.")] = 4
    feedback_source_key: A[
        str,
        Arg(
            help=(
                "Metadata key holding the id whose prefix before the first ':' names a task's source, as in the "
                "runtime catalog's `mobilegym:<task>`. Read only with --feedback-source-quotas or "
                "--feedback-resample-seed-sources."
            )
        ),
    ] = "id"
    feedback_resample_seed_sources: A[
        list[str],
        Arg(
            type_parser=str,
            nargs="+",
            help=(
                "Sources whose tasks get a fresh task_seed on every draw, in metadata[--feedback-seed-reset-key], "
                "where the task has an integer one (MobileGym). The rollout must take the instruction its reset "
                "renders at that seed, not the row's prompt."
            ),
        ),
    ] = []
    feedback_seed_reset_key: A[
        str, Arg(help="Metadata key of the reset dict whose task_seed --feedback-resample-seed-sources rewrites.")
    ] = "reset"


class FeedbackDataSource(RolloutDataSource):
    config_class = FeedbackSamplingConfig

    def __init__(self, args):
        _check_args(args)
        super().__init__(args)
        self.tracker = TaskOutcomeTracker(
            alpha=_quota_default(args.feedback_pass_rate_ema, args, plain=0.1, with_quotas=0.2),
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
        self.consecutive_drops = 0
        self.counted_from_group = 0
        self.rng = random.Random(args.rollout_seed)
        self.sources = self._row_sources()
        self.quotas = (
            parse_source_quotas(args.feedback_source_quotas, min_quota=args.feedback_source_min_quota)
            if args.feedback_source_quotas
            else None
        )
        self.source_rows = self._group_rows_by_source()
        self.source_drawn: Counter[str] = Counter()
        self.seed_rng = random.Random(args.rollout_seed + 2)

    def get_samples(self, num_samples: int) -> list[list[Sample]]:
        if self.consecutive_drops >= self.args.feedback_adaptive_max_consecutive_drops:
            logger.warning(
                f"drawing nothing: the last {self.consecutive_drops} adaptive groups were mastered, exhausted or "
                "lost (--feedback-adaptive-max-consecutive-drops)"
            )
            return []
        if self.quotas is None:
            rows = self._draw_rows(num_samples, self.rows)
        else:
            rows = self._draw_rows_by_source(num_samples)
        groups = [self._make_group(self.dataset.origin_samples[row]) for row in rows]
        for row, group in zip(rows, groups, strict=True):
            if self.sources[row] in self.args.feedback_resample_seed_sources:
                self._resample_seed(group)
        if self.args.feedback_adaptive_group:
            for group in groups:
                stamp_plan(group, self._adaptive_plan(group[0].metadata[TASK_ID_KEY]))
        return groups

    def _draw_rows(self, num_samples: int, rows: list[int]) -> list[int]:
        drawn = self._next_probe_rows(num_samples, rows) if self.args.feedback_probe_unseen_tasks else []
        return drawn + self._select_rows(num_samples - len(drawn), rows)

    def _draw_rows_by_source(self, num_samples: int) -> list[int]:
        slots = apportion(
            self.quotas,
            num_samples,
            drawn=self.source_drawn,
            capacity={source: len(rows) for source, rows in self.source_rows.items()},
        )
        self.source_drawn.update(slots)
        rows = [row for source, count in slots.items() for row in self._draw_rows(count, self.source_rows[source])]
        logger.info(f"feedback sampling: slots {slots}; per source {self.source_stats()}")
        return rows

    def _resample_seed(self, group: list[Sample]) -> None:
        key = self.args.feedback_seed_reset_key
        reset = group[0].metadata.get(key)
        if not isinstance(reset, dict) or not isinstance(reset.get("task_seed"), int):
            return
        seed = self.seed_rng.getrandbits(32)
        for sample in group:
            sample.metadata[key] = {**sample.metadata[key], "task_seed": seed}

    def source_stats(self) -> dict[str, dict[str, float]]:
        """Per source: tasks, visited tasks, their mean pass rate, how many are in --feedback-frontier-range
        (endpoints included, as the frontier selector counts them), and draws."""
        low, high = self.args.feedback_frontier_range
        stats = {}
        for source, rows in self.source_rows.items():
            visited = [self.task_ids[row] for row in rows if self.tracker.visited(self.task_ids[row])]
            rates = [self.tracker.pass_rate(task_id) for task_id in visited]
            stats[source] = {
                "tasks": len(rows),
                "visited": len(rates),
                "mean_pass_rate": sum(rates) / len(rates) if rates else float("nan"),
                "frontier": sum(low <= rate <= high for rate in rates),
                "drawn": self.source_drawn[source],
            }
        return stats

    def _row_sources(self) -> list[str | None]:
        args = self.args
        if not args.feedback_source_quotas and not args.feedback_resample_seed_sources:
            return [None] * len(self.rows)
        sources = []
        for row, sample in enumerate(self.dataset.origin_samples):
            if (key := sample.metadata.get(args.feedback_source_key)) is None:
                raise ValueError(
                    f"--prompt-data row {row} has no metadata[{args.feedback_source_key!r}] (--feedback-source-key)"
                )
            sources.append(source_of(str(key)))
        return sources

    def _group_rows_by_source(self) -> dict[str, list[int]]:
        if self.quotas is None:
            return {}
        by_source: dict[str, list[int]] = {source: [] for source in self.quotas}
        for row, source in zip(self.rows, self.sources, strict=True):
            if source not in by_source:
                raise ValueError(f"--prompt-data row {row} is from {source}, which --feedback-source-quotas omits")
            by_source[source].append(row)
        if empty := [source for source, rows in by_source.items() if not rows]:
            logger.warning(
                f"--feedback-source-quotas: --prompt-data has no task from {empty}; others take their slots"
            )
        return by_source

    def record_group(self, group: list[Sample | list[Sample]]) -> None:
        task_id = _first_sample(group).metadata[TASK_ID_KEY]
        self.probing.discard(task_id)
        if (outcome := read_outcome(group)) is not None:
            self._count_drop(_first_sample(group).group_index, ready=outcome.status == GroupStatus.READY)
            rewards = outcome.pool_rewards
            self.tracker.record_adaptive_group(
                task_id,
                status=outcome.status,
                pool_size=len(rewards),
                group_size=self.args.n_samples_per_prompt,
                max_multiple=self.args.feedback_adaptive_max_multiple,
            )
        else:
            rewards = [reward for trajectory in group if (reward := _scored_reward(self.args, trajectory)) is not None]
        self.tracker.record(task_id, [reward > self.args.feedback_success_threshold for reward in rewards])

    def _count_drop(self, group_index: int, *, ready: bool) -> None:
        """Count drops of groups issued after the last ready one came back.

        Groups the loop drains after a batch filled were issued before the ready group that filled it, so
        they never count against the next step.
        """
        if ready:
            self.consecutive_drops = 0
            self.counted_from_group = self.sample_group_index
        elif group_index >= self.counted_from_group:
            self.consecutive_drops += 1

    def _adaptive_plan(self, task_id: str) -> AdaptiveGroupPlan:
        return AdaptiveGroupPlan.for_multiplier(
            self.tracker.multiplier(task_id),
            group_size=self.args.n_samples_per_prompt,
            chunk_size=self.args.feedback_adaptive_chunk_size,
            max_multiple=self.args.feedback_adaptive_max_multiple,
            max_retries=self.args.feedback_adaptive_max_retries,
            mastery_reward=self.args.feedback_adaptive_mastery_reward,
        )

    def save(self, directory: Path) -> None:
        super().save(directory)
        state = {
            "tracker": self.tracker.state_dict(),
            "rng": self.rng.getstate(),
            "source_drawn": dict(self.source_drawn),
            "seed_rng": self.seed_rng.getstate(),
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
        # a checkpoint from before per-source quotas starts the counts and the seed stream afresh
        self.source_drawn = Counter(state.get("source_drawn", {}))
        if "seed_rng" in state:
            self.seed_rng.setstate(state["seed_rng"])

    def _next_probe_rows(self, num_samples: int, among: list[int]) -> list[int]:
        """Unvisited tasks of ``among`` not out for a probe; one whose probe came back unscored is probed again."""
        rows: list[int] = []
        candidates = set(among)
        for row in self.probe_order:
            if row not in candidates:
                continue
            if len(rows) == num_samples:
                break
            task_id = self.task_ids[row]
            if not self.tracker.visited(task_id) and task_id not in self.probing:
                self.probing.add(task_id)
                rows.append(row)
        return rows

    def _select_rows(self, num_samples: int, rows: list[int]) -> list[int]:
        if num_samples == 0:
            return []
        args = self.args
        pass_rate = lambda row: self.tracker.pass_rate(self.task_ids[row])  # noqa: E731
        min_weight = _quota_default(args.feedback_min_weight, args, plain=0.0, with_quotas=0.1)
        weighting = dict(sigma=args.feedback_gaussian_sigma, min_weight=min_weight, rng=self.rng)
        if args.feedback_task_selector == "gaussian":
            return gaussian_select(rows, pass_rate, num_samples, **weighting)
        return frontier_select(
            rows,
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
    if args.feedback_adaptive_group:
        _check_adaptive_args(args)


def _check_adaptive_args(args) -> None:
    """The pool's advantages reach training only through the default GRPO/GSPO reward normalization."""
    if args.n_samples_per_prompt < 2:
        raise ValueError("--feedback-adaptive-group needs --n-samples-per-prompt of at least 2")
    if args.advantage_estimator not in ("grpo", "gspo") or not args.rewards_normalization:
        raise ValueError(
            "--feedback-adaptive-group needs --advantage-estimator grpo or gspo with reward normalization"
        )
    conflicts = {
        "--custom-reward-post-process-path": args.custom_reward_post_process_path is not None,
        "--length-penalty-coeff": args.length_penalty_coeff > 0,
        "--group-rm": args.group_rm,
        # both rewrite advantages after the pool's are set: a custom conversion skips them, whitening rescales them
        "--custom-convert-samples-to-train-data-path": args.custom_convert_samples_to_train_data_path is not None,
        "--normalize-advantages": args.normalize_advantages,
    }
    if clashing := [flag for flag, set_ in conflicts.items() if set_]:
        raise ValueError(f"--feedback-adaptive-group cannot be combined with {', '.join(clashing)}")
    if args.feedback_adaptive_chunk_size < 1 or args.feedback_adaptive_max_multiple < 1:
        raise ValueError("--feedback-adaptive-chunk-size and --feedback-adaptive-max-multiple must be at least 1")
    if args.feedback_adaptive_max_retries < 0:
        raise ValueError("--feedback-adaptive-max-retries must be non-negative")
    if args.feedback_adaptive_max_consecutive_drops < 1:
        raise ValueError("--feedback-adaptive-max-consecutive-drops must be at least 1")


def _quota_default(value: float | None, args, *, plain: float, with_quotas: float) -> float:
    """An unset flag takes the mixed-catalog recipe's value when quotas are on, and the earlier default otherwise."""
    if value is not None:
        return value
    return with_quotas if args.feedback_source_quotas else plain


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
