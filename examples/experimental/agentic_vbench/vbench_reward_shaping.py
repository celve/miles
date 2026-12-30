"""Training-only DAPO-style soft context-budget reward shaping for AgenticVBench GRPO."""

from __future__ import annotations

import logging
import math
from argparse import Namespace

import torch

from miles.ray.rollout.train_data_conversion import _normalize_rewards_by_rollout
from miles.rollout.filter_hub.sample_filters import is_cut_off
from miles.rollout.reward_shaping import reward_group_segments, rollout_segments
from miles.utils.types import Sample

logger = logging.getLogger(__name__)

DEFAULT_SOFT_START_TOKENS = 45_000
DEFAULT_MAX_TAPER = 0.30
DEFAULT_TRUNC_CAP = 0.65


def overlong_multiplier(
    total_tokens: int,
    *,
    truncated: bool,
    max_seq_len: int = 65_536,
    soft_start: int = DEFAULT_SOFT_START_TOKENS,
    max_taper: float = DEFAULT_MAX_TAPER,
    trunc_cap: float = DEFAULT_TRUNC_CAP,
) -> float:
    """Return a bounded multiplier in (0, 1] tapering rewards near max_seq_len and capping cut-off trajectories."""
    if total_tokens <= soft_start or max_seq_len <= soft_start:
        mult = 1.0
    else:
        frac = min(1.0, max(0.0, (total_tokens - soft_start) / (max_seq_len - soft_start)))
        mult = 1.0 - max_taper * frac
    if truncated:
        mult = min(mult, trunc_cap)
    return max(0.0, min(1.0, mult))


def post_process_overlong_rewards(args: Namespace, samples: list[Sample]) -> tuple[list[float], list[float]]:
    """Shape training rewards with a soft context-budget penalty, preserving unshaped raw_rewards for logging."""
    if not samples:
        return [], []

    raw_rewards = [float(sample.get_reward_value(args)) for sample in samples]
    max_seq_len = int(getattr(args, "max_seq_len", None) or 65_536)
    soft_start = int(getattr(args, "overlong_soft_start", DEFAULT_SOFT_START_TOKENS))
    max_taper = float(getattr(args, "overlong_max_taper", DEFAULT_MAX_TAPER))
    trunc_cap = float(getattr(args, "overlong_trunc_cap", DEFAULT_TRUNC_CAP))

    shaped_rewards = list(raw_rewards)
    groups = reward_group_segments(args, samples, None)
    n_rollouts = 0
    n_tapered = 0
    n_capped = 0
    # Apply one shared multiplier per rollout so multi-branch siblings satisfy Miles's shared-reward invariant.
    for rows in groups:
        for siblings in rollout_segments(samples, rows):
            n_rollouts += 1
            r0 = raw_rewards[siblings[0]]
            if any(abs(raw_rewards[idx] - r0) > 1e-12 for idx in siblings[1:]):
                raise ValueError(f"All sibling samples in a rollout must share one reward: {[raw_rewards[i] for i in siblings]}")
            if r0 <= 0.0:
                continue
            rollout_tokens = max(len(samples[idx].tokens) for idx in siblings)
            rollout_cut_off = any(is_cut_off(samples[idx]) for idx in siblings)
            mult = overlong_multiplier(
                rollout_tokens,
                truncated=rollout_cut_off,
                max_seq_len=max_seq_len,
                soft_start=soft_start,
                max_taper=max_taper,
                trunc_cap=trunc_cap,
            )
            if mult < 1.0:
                n_tapered += 1
            if rollout_cut_off:
                n_capped += 1
            shaped_val = r0 * mult
            for idx in siblings:
                shaped_rewards[idx] = shaped_val

    logger.info(
        "Overlong reward shaping: samples=%d rollouts=%d tapered=%d truncated_capped=%d mean_raw=%.4f mean_shaped=%.4f",
        len(samples),
        n_rollouts,
        n_tapered,
        n_capped,
        sum(raw_rewards) / len(raw_rewards),
        sum(shaped_rewards) / len(shaped_rewards),
    )

    if args.advantage_estimator in ["grpo", "gspo", "reinforce_plus_plus_baseline"] and args.rewards_normalization:
        normalized = _normalize_groups_preserving_equal_raw(args, samples, raw_rewards, shaped_rewards, groups)
        return raw_rewards, normalized
    return raw_rewards, shaped_rewards


def _normalize_groups_preserving_equal_raw(
    args: Namespace,
    samples: list[Sample],
    raw_rewards: list[float],
    shaped_rewards: list[float],
    groups: list[list[int]],
) -> list[float]:
    """Normalize per group like Miles GRPO, skipping std division when raw rewards are tied so length alone never amplifies."""
    out = _normalize_rewards_by_rollout(args, samples, shaped_rewards, None, unshaped_rewards=raw_rewards)
    for rows in groups:
        raw_vals = [raw_rewards[i] for i in rows]
        if max(raw_vals) - min(raw_vals) <= 1e-9 and raw_vals[0] > 0.0:
            rollout_groups = rollout_segments(samples, rows)
            shared = torch.tensor([shaped_rewards[sibs[0]] for sibs in rollout_groups], dtype=torch.float)
            centered = (shared - shared.mean()).tolist()
            for sibs, val in zip(rollout_groups, centered, strict=True):
                if not math.isfinite(val):
                    val = 0.0
                for idx in sibs:
                    out[idx] = val
    return out
