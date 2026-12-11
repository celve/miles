"""Per-source quotas: how many of a draw's tasks each source of a mixed catalog supplies.

A task's source is the part of its id before the first ``:``, as in the runtime catalog's ``mobilegym:<task>``.
"""

import math
from collections.abc import Mapping, Sequence


def parse_source_quotas(entries: Sequence[str], *, min_quota: int) -> dict[str, int]:
    quotas: dict[str, int] = {}
    for entry in entries:
        source, sep, count = entry.partition("=")
        if not sep or not source or source in quotas:
            raise ValueError(f"--feedback-source-quotas takes distinct SOURCE=COUNT entries, got {entry!r}")
        try:
            quotas[source] = int(count)
        except ValueError:
            raise ValueError(f"--feedback-source-quotas: {entry!r} has no integer count") from None
        if quotas[source] < max(min_quota, 1):
            raise ValueError(
                f"--feedback-source-quotas gives {source} {quotas[source]}, under the floor of {max(min_quota, 1)} (--feedback-source-min-quota)"
            )
    return quotas


def source_of(task_key: str) -> str:
    return task_key.partition(":")[0]


def apportion(
    quotas: Mapping[str, int], k: int, *, drawn: Mapping[str, int], capacity: Mapping[str, int]
) -> dict[str, int]:
    """Split ``k`` slots among sources in proportion to their quotas.

    A draw as large as the quotas' total gives each source exactly its quota. Rounding a smaller draw favours the
    sources furthest behind their share of everything ``drawn`` so far, so repeated small draws keep the mix. A
    source holds at most ``capacity`` slots (its distinct tasks) and hands the rest to sources with room; only when
    every source is full do slots go beyond capacity, as repeats.
    """
    open_ = {source: quota for source, quota in quotas.items() if capacity.get(source, 0) > 0}
    if not open_:
        raise ValueError("no source with a quota has any task to draw")
    slots = dict.fromkeys(quotas, 0)
    remaining = k
    while remaining:
        with_room = {source: quota for source, quota in open_.items() if slots[source] < capacity[source]}
        pool = with_room or open_
        share = _largest_remainder(pool, remaining, drawn=drawn)
        for source, count in share.items():
            take = count if not with_room else min(count, capacity[source] - slots[source])
            slots[source] += take
            remaining -= take
    return slots


def _largest_remainder(quotas: Mapping[str, int], k: int, *, drawn: Mapping[str, int]) -> dict[str, int]:
    total_quota = sum(quotas.values())
    total_drawn = sum(drawn.get(source, 0) for source in quotas)
    share = {source: math.floor(k * quota / total_quota) for source, quota in quotas.items()}

    def behind(source: str) -> tuple[float, str]:
        return ((total_drawn + k) * quotas[source] / total_quota - drawn.get(source, 0) - share[source], source)

    ranked = sorted(quotas, key=behind, reverse=True)
    for source in ranked[: k - sum(share.values())]:
        share[source] += 1
    return share
