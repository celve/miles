"""Task selection rules that weight tasks by their estimated pass rate.

Both rules use the bell-shaped weight around a 50% pass rate, where a group of attempts is most likely to
mix successes and failures, so GRPO's group-centred reward is least likely to be all zeros.
"""

import math
import random
from collections.abc import Callable, Sequence


def gaussian_weight(pass_rate: float, *, sigma: float, min_weight: float = 0.0) -> float:
    return max(min_weight, math.exp(-((pass_rate - 0.5) ** 2) / (2 * sigma**2)))


def weighted_sample(items: Sequence[int], weights: Sequence[float], k: int, rng: random.Random) -> list[int]:
    """Draw ``k`` items in proportion to their weights, without replacement until every item is used.

    Efraimidis–Spirakis keys; zero-weight items come last, in random order, so they fill a draw only when
    the positive-weight items run out.
    """
    if not items:
        raise ValueError("cannot draw from an empty set of tasks")
    drawn: list[int] = []
    while len(drawn) < k:
        keyed = [(_weighted_key(weight, rng), item) for item, weight in zip(items, weights, strict=True)]
        keyed.sort(key=lambda pair: pair[0], reverse=True)
        drawn += [item for _, item in keyed[: k - len(drawn)]]
    return drawn


def _weighted_key(weight: float, rng: random.Random) -> tuple[bool, float]:
    if weight < 0:
        raise ValueError(f"task weights must be non-negative, got {weight}")
    u = rng.random()
    # log(u) / w orders like u ** (1 / w) without underflowing for small weights
    return (True, math.log(max(u, 1e-300)) / weight) if weight > 0 else (False, u)


def gaussian_select(
    tasks: Sequence[int],
    pass_rate: Callable[[int], float],
    k: int,
    *,
    sigma: float,
    min_weight: float,
    rng: random.Random,
) -> list[int]:
    """OS-Helix: draw every task in proportion to its Gaussian weight."""
    weights = [gaussian_weight(pass_rate(task), sigma=sigma, min_weight=min_weight) for task in tasks]
    return weighted_sample(tasks, weights, k, rng)


def frontier_select(
    tasks: Sequence[int],
    pass_rate: Callable[[int], float],
    k: int,
    *,
    sigma: float,
    min_weight: float,
    eligible_range: tuple[float, float],
    shortlist_factor: int,
    explore_fraction: float,
    rng: random.Random,
) -> list[int]:
    """ScaleCUA: rank eligible tasks by weight, draw ``1 - explore_fraction`` of the batch by weight from the
    top ``shortlist_factor * k`` and the rest uniformly from the remaining eligible tasks.

    With no task inside the eligible range, every task is eligible, so the batch never comes back short.
    """
    low, high = eligible_range
    eligible = [task for task in tasks if low <= pass_rate(task) <= high] or list(tasks)
    # shuffled before the stable sort, so tied tasks (e.g. all unseen) do not reach the shortlist in file order
    eligible = rng.sample(eligible, len(eligible))
    weight = {task: gaussian_weight(pass_rate(task), sigma=sigma, min_weight=min_weight) for task in eligible}
    ranked = sorted(eligible, key=lambda task: weight[task], reverse=True)
    shortlist, rest = ranked[: shortlist_factor * k], ranked[shortlist_factor * k :]

    num_explore = min(round(explore_fraction * k), len(rest))
    explored = rng.sample(rest, num_explore)
    exploited = weighted_sample(shortlist, [weight[task] for task in shortlist], k - num_explore, rng)
    return exploited + explored
