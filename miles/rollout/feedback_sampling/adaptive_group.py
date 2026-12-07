"""WildAWM's adaptive group: size one task's pool of attempts by its reward contrast, then keep G of it.

The runner launches the plan's initial attempts, classifies the pool after each completion, extends it
chunk by chunk up to the cap while every finished attempt scores the same, and cancels the rest once the
task resolves. A ready pool keeps G attempts carrying advantages computed over the whole pool, so the
loop's ``n_samples_per_prompt`` contract holds while the trainer sees the full pool's statistics.
"""

import asyncio
import copy
import dataclasses
import logging
import math
import random
import statistics
import uuid
from collections.abc import Callable
from typing import Any

from miles.rollout.feedback_sampling.group_outcome import (
    FORMAT_FAILURE_KEY,
    FORMAT_FAILURE_SPAN_KEY,
    GroupOutcome,
    GroupStatus,
    read_plan,
    stamp_outcome,
)
from miles.rollout.generate_utils.generate_endpoint_utils import router_routes_by_key
from miles.rollout.inference_rollout.inference_rollout_common import GenerateState, generate_and_rm
from miles.rollout.reward_shaping import PRECOMPUTED_ADVANTAGE_KEY
from miles.utils.output_store.dropped import record_dropped_samples
from miles.utils.retry_utils import NonRetryableError
from miles.utils.types import Sample

logger = logging.getLogger(__name__)

Trajectory = Sample | list[Sample]
_MAX_CONTRAST_REDRAWS = 16


@dataclasses.dataclass
class _Attempt:
    slot: int
    retries_left: int


async def generate_and_rm_adaptive_group(
    state: GenerateState,
    group: list[Sample],
    sampling_params: dict[str, Any],
    *,
    sample_done_callback: Callable[[], None] | None = None,
    extra_samples_callback: Callable[[int], None] | None = None,
) -> list[Trajectory]:
    """Run one task's adaptive pool and return ``len(group)`` trajectories, stamped with the pool's outcome.

    ``sample_done_callback`` fires once per launched attempt; ``extra_samples_callback(n)`` announces each
    launch beyond the ``len(group)`` the scheduler already counted, so in-flight accounting balances.
    """
    plan = read_plan(group)
    assert plan is not None, "an adaptive group needs the plan its data source stamps"
    runner = _PoolRunner(state, group, plan, sampling_params, sample_done_callback, extra_samples_callback)
    try:
        status = await runner.run()
    finally:
        await runner.cancel_pending()
    # a pool that resolved before the step aborted keeps its outcome; only one cut short is discarded
    if status is None:
        record_dropped_samples(runner.pool)
        return group
    return _finish(state.args, group, status, runner.pool)


class _PoolRunner:
    def __init__(self, state, group, plan, sampling_params, sample_done_callback, extra_samples_callback):
        self.state = state
        self.group = group
        self.plan = plan
        self.sampling_params = sampling_params
        self.sample_done_callback = sample_done_callback
        self.extra_samples_callback = extra_samples_callback
        self.pending: dict[asyncio.Task, _Attempt] = {}
        self.pool: list[Trajectory] = []
        # rewards of the first G slots, which alone decide mastery, whichever attempts finish first
        self.base_rewards: dict[int, float] = {}
        self.next_slot = 0
        self.launches = 0
        # an attempt left unscored after the abort: the pool lost work it would otherwise have had
        self.cut_short = False

    async def run(self) -> GroupStatus | None:
        """The pool's resolution, or None when the step aborted before it resolved.

        After an abort nothing new is launched, but attempts already running still settle and count: one
        that was scoring when the abort came can be the one that resolves the pool.
        """
        self._launch_new(self.plan.initial_launch)
        while self.pending:
            done, _ = await asyncio.wait(self.pending, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                self._collect(task, self.pending.pop(task))
            status = _classify(
                self.state.args,
                self.pool,
                self.base_rewards,
                group_size=len(self.group),
                mastery_reward=self.plan.mastery_reward,
            )
            if status is not None:
                return status
            if not self.pending and not self.state.aborted:
                self._launch_new(min(self.plan.chunk_size, self.plan.max_launch - self.next_slot))
        # aborted, only a pool whose every capped attempt was scored is a real exhaustion
        if self.state.aborted and (self.cut_short or self.next_slot < self.plan.max_launch):
            return None
        return GroupStatus.EXHAUSTED if len(self.pool) >= len(self.group) else GroupStatus.FAILED

    async def cancel_pending(self) -> None:
        tasks = list(self.pending)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        record_dropped_samples([task.result() for task in tasks if not task.cancelled() and task.exception() is None])
        self.pending.clear()

    def _launch_new(self, count: int) -> None:
        for _ in range(count):
            self._launch(_Attempt(slot=self.next_slot, retries_left=self.plan.max_retries))
            self.next_slot += 1

    def _launch(self, attempt: _Attempt) -> None:
        if self.launches >= len(self.group) and self.extra_samples_callback is not None:
            self.extra_samples_callback(1)
        self.launches += 1
        sample = self._attempt_sample(attempt)
        params = self.sampling_params.copy()
        if self.state.args.sglang.common_value("enable_deterministic_inference"):
            params["sampling_seed"] = self.state.args.rollout_seed + attempt.slot
        task = asyncio.create_task(generate_and_rm(self.state, sample, params))
        if self.sample_done_callback is not None:
            task.add_done_callback(lambda _task: self.sample_done_callback())
        self.pending[task] = attempt

    def _attempt_sample(self, attempt: _Attempt) -> Sample:
        """A fresh copy of the prompt; attempts past the issued group get a temporary index until kept."""
        template = self.group[0]
        sample = copy.deepcopy(self.group[attempt.slot] if attempt.slot < len(self.group) else template)
        if attempt.slot >= len(self.group):
            sample.index = _temporary_index(template, attempt.slot, self.plan.max_launch)
        if router_routes_by_key(self.state.args):
            sample.routing_key = str(uuid.uuid4())
        return sample

    def _collect(self, task: asyncio.Task, attempt: _Attempt) -> None:
        error = None if task.cancelled() else task.exception()
        if isinstance(error, NonRetryableError):
            # a broken contract fails every attempt the same way; the loop stops on it, as for a plain group
            raise error
        trajectory = None if task.cancelled() or error is not None else task.result()
        if trajectory is not None and _scored(trajectory):
            self.pool.append(trajectory)
            if attempt.slot < len(self.group):
                self.base_rewards[attempt.slot] = _reward(self.state.args, trajectory)
            return
        if error is not None:
            logger.warning(f"[adaptive group {self.group[0].group_index}] attempt failed: {error!r}")
        if trajectory is not None:
            record_dropped_samples([trajectory])
        # sandbox and engine failures are retried in the same slot, and left out of the pool if retries run out
        if self.state.aborted:
            self.cut_short = True
        elif attempt.retries_left > 0:
            self._launch(_Attempt(slot=attempt.slot, retries_left=attempt.retries_left - 1))


def _classify(
    args, pool: list[Trajectory], base_rewards: dict[int, float], *, group_size: int, mastery_reward: float
) -> GroupStatus | None:
    """WildAWM's resolution rule; None while the pool needs more attempts."""
    if len(pool) < group_size:
        return None
    rewards = [_reward(args, trajectory) for trajectory in pool]
    if len(set(rewards)) >= 2 or all(_is_format_failure(trajectory) for trajectory in pool):
        return GroupStatus.READY
    if len(base_rewards) == group_size and all(reward >= mastery_reward for reward in base_rewards.values()):
        return GroupStatus.MASTERED
    return None


def _finish(args, group: list[Sample], status: GroupStatus, pool: list[Trajectory]) -> list[Trajectory]:
    rewards = [_reward(args, trajectory) for trajectory in pool]
    if status == GroupStatus.FAILED:
        record_dropped_samples(pool)
        for sample in group:
            sample.status = Sample.Status.ABORTED
        kept: list[Trajectory] = list(group)
    else:
        kept = _select_ready(args, group, pool) if status == GroupStatus.READY else pool[: len(group)]
        record_dropped_samples([trajectory for trajectory in pool if not any(trajectory is k for k in kept)])
        for trajectory, issued in zip(kept, group, strict=True):
            _take_slot_identity(trajectory, issued)
    stamp_outcome(kept, GroupOutcome(status=status, pool_rewards=rewards))
    return kept


def _select_ready(args, group: list[Sample], pool: list[Trajectory]) -> list[Trajectory]:
    """Keep G attempts and give them advantages computed over all K completed ones."""
    group_size = len(group)
    rng = random.Random(f"{args.rollout_seed}:{group[0].group_index}")
    if all(_is_format_failure(trajectory) for trajectory in pool):
        kept = rng.sample(pool, group_size)
        for trajectory in kept:
            _mask_to_failing_turn(trajectory)
        _stamp_advantages(kept, [-1 / math.sqrt(len(pool))] * group_size)
        return kept
    kept = _draw_with_contrast(args, pool, group_size, rng)
    for trajectory in kept:
        if _is_format_failure(trajectory):
            _mask_to_failing_turn(trajectory)
    rewards = [_reward(args, trajectory) for trajectory in pool]
    mean = statistics.fmean(rewards)
    advantages = [_reward(args, trajectory) - mean for trajectory in kept]
    if args.grpo_std_normalization and (std := statistics.pstdev(rewards)) > 0:
        advantages = [advantage / (std + 1e-6) for advantage in advantages]
    _stamp_advantages(kept, advantages)
    return kept


def _draw_with_contrast(args, pool: list[Trajectory], group_size: int, rng: random.Random) -> list[Trajectory]:
    """Half of G from each half of the reward-sorted pool, redrawn until the kept rewards differ."""
    reward = lambda trajectory: _reward(args, trajectory)  # noqa: E731
    ranked = sorted(pool, key=reward)
    lower, upper = ranked[: len(ranked) // 2], ranked[len(ranked) // 2 :]
    for _ in range(_MAX_CONTRAST_REDRAWS):
        kept = rng.sample(lower, group_size // 2) + rng.sample(upper, group_size - group_size // 2)
        if len({reward(trajectory) for trajectory in kept}) >= 2:
            return kept
    # every redraw came back flat; the pool is not, so its lowest or highest reward differs from the kept one
    swap_in = ranked[-1] if reward(kept[0]) == reward(ranked[0]) else ranked[0]
    return [swap_in] + kept[1:]


def _stamp_advantages(kept: list[Trajectory], advantages: list[float]) -> None:
    for trajectory, advantage in zip(kept, advantages, strict=True):
        for row in _rows(trajectory):
            row.metadata[PRECOMPUTED_ADVANTAGE_KEY] = advantage


def _mask_to_failing_turn(trajectory: Trajectory) -> None:
    """Leave only the turn that broke the format in the loss: other rows are removed, a span narrows the row."""
    for row in _rows(trajectory):
        if not row.metadata.get(FORMAT_FAILURE_KEY):
            row.remove_sample = True
            continue
        if (span := row.metadata.get(FORMAT_FAILURE_SPAN_KEY)) is not None:
            start, end = span
            mask = row.loss_mask if row.loss_mask is not None else [1] * row.response_length
            row.loss_mask = [value if start <= position < end else 0 for position, value in enumerate(mask)]


def _take_slot_identity(trajectory: Trajectory, issued: Sample) -> None:
    """A kept attempt answers for one issued sample, so sample ownership sees one outcome per issued index."""
    for row in _rows(trajectory):
        previous = row.lineage.source_sample_index if row.lineage is not None else row.index
        if row.lineage is not None:
            row.lineage = dataclasses.replace(row.lineage, source_sample_index=issued.index)
        if row.index == previous:
            row.index = issued.index
        if row.rollout_id == previous:
            row.rollout_id = issued.index


def _temporary_index(template: Sample, slot: int, max_launch: int) -> int:
    # negative, so it can never collide with an index the data source issues
    return -(template.group_index * max_launch + slot + 1)


def _rows(trajectory: Trajectory) -> list[Sample]:
    return trajectory if isinstance(trajectory, list) else [trajectory]


def _scored(trajectory: Trajectory) -> bool:
    return all(row.status != Sample.Status.ABORTED and row.reward is not None for row in _rows(trajectory))


def _reward(args, trajectory: Trajectory) -> float:
    return _rows(trajectory)[0].get_reward_value(args)


def _is_format_failure(trajectory: Trajectory) -> bool:
    return any(row.metadata.get(FORMAT_FAILURE_KEY) for row in _rows(trajectory))
