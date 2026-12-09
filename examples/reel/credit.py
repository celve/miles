"""REEL's per-shot credit for multi-shot windows: ``--custom-reward-post-process-path examples.reel.credit.post_process``.

``reward.window_rewards`` gives each sample its shot's return. REEL's GRPO groups a window's shots by prompt and shot
position (``uid = <row>:shot:<position>``, ``online_agent_loop.py:2709-2722``), so a return is standardized against the
same position's returns of the prompt's other windows only. A single-shot sample is position 0. Run it with
``--session-rollout-id-per-sample``, so each shot is also its own loss unit.

Each window's credit, recomputable from its rows, goes to ``<trajectory>.credit.json`` beside its trajectory.
"""

import json
import logging
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import torch

from examples.reel.reward import CREDIT_KEY
from miles.utils.types import Sample

logger = logging.getLogger(__name__)

CREDIT_FILE = "credit.json"
_NORMALIZED_ESTIMATORS = ("grpo", "gspo", "reinforce_plus_plus_baseline")


def post_process(args, samples: list[Sample]) -> tuple[list[float], list[float]]:
    """Each sample's raw return, and its advantage: the return less its (prompt, shot position) group's mean,
    divided by the group's standard deviation under GRPO's std normalization, as Miles' own GRPO does."""
    raw = [float(sample.get_reward_value(args)) for sample in samples]
    if not (args.advantage_estimator in _NORMALIZED_ESTIMATORS and args.rewards_normalization):
        return raw, raw
    groups: dict[tuple[int, int], list[int]] = defaultdict(list)
    for row, sample in enumerate(samples):
        if sample.group_index is None:
            raise ValueError(f"sample {sample.index} has no group_index, so its prompt group is unknown")
        groups[(sample.group_index, _position(sample))].append(row)
    advantages = [0.0] * len(samples)
    stats: dict[int, dict] = {}
    for rows in groups.values():
        values = torch.tensor([raw[row] for row in rows], dtype=torch.float)
        centered = values - values.mean()
        std = values.std() if len(rows) > 1 else torch.tensor(0.0)
        scale = args.advantage_estimator in ("grpo", "gspo") and args.grpo_std_normalization and std > 0
        normalized = centered / (std + 1e-6) if scale else centered
        for row, value in zip(rows, normalized.tolist(), strict=True):
            advantages[row] = value
            stats[row] = {"group_size": len(rows), "group_mean": values.mean().item(), "group_std": std.item()}
    _write_credit(samples, raw, advantages, stats)
    return raw, advantages


def _position(sample: Sample) -> int:
    credit = (sample.metadata or {}).get(CREDIT_KEY)
    return 0 if credit is None else int(credit["episode_position"])


def _write_credit(samples: list[Sample], raw: list[float], advantages: list[float], stats: dict[int, dict]) -> None:
    by_trajectory: dict[str, list[dict]] = defaultdict(list)
    for row, sample in enumerate(samples):
        credit = (sample.metadata or {}).get(CREDIT_KEY)
        if credit is None:
            continue
        by_trajectory[credit["trajectory_path"]].append(
            {"sample_index": sample.index, "group_index": sample.group_index, **credit}
            | {"raw_reward": raw[row], "advantage": advantages[row], **stats[row]}
        )
    for path, rows in by_trajectory.items():
        target = Path(path).with_name(f"{Path(path).stem}.{CREDIT_FILE}")
        with tempfile.NamedTemporaryFile("w", dir=target.parent, prefix=f".{target.name}.", delete=False) as out:
            json.dump(rows, out, sort_keys=True, indent=2, allow_nan=False)
        os.replace(out.name, target)
    if by_trajectory:
        logger.info(f"REEL credit: {sum(map(len, by_trajectory.values()))} samples of {len(by_trajectory)} windows")
