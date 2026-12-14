"""The incidental-field step: fields the judge's completed successes change differently, allowed after S4 (design §3 S3,
Manager's pick A5).

A pure function, no model call, run by S5 before any repair. It compares the explorer's end with every rollout end the
judge called completed, leaving out the reserved held-out positive and negative, and allows a field only where such a
success changed it to something the explorer's end does not hold, the field is not required, and no probe or negative
targets it. Required entries are untouched, so they stay exact. A row a rollout added is never allowed this way: its
identity is generated afresh each run.

    spec, added = incidental_step(spec, start, explorer_end, {"r1": end1, ...}, held_out={"r3"}, masks=masks)
"""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Mapping
from typing import Any

from examples.experimental.cua_synth.v2.bundle import Bundle
from examples.experimental.cua_synth.v2.diff import Change, Masks, diff, material
from examples.experimental.cua_synth.v2.spec import Entry, Spec, allowed_changes, bench_path, compile_spec

_COUNTED = re.compile(r"\[\+\d+\]$")


def incidental_step(
    spec: Spec,
    start: Bundle,
    explorer_end: Bundle,
    completed: Mapping[str, Bundle],
    *,
    held_out: Collection[str],
    masks: Masks,
    protected: Collection[str] = (),
) -> tuple[Spec, list[str]]:
    """``spec`` with an incidental entry per field the step allows, and those fields' bench_env change paths.

    ``completed`` maps rollout ids to the end bundles the judge called completed; ``protected`` holds the change paths
    the probes (``gate.Probe.targets``) and the independent negative target."""
    allowed = [p for p in compile_spec(spec, start)["expected_changes"] if not _COUNTED.search(p)]
    required = [p for e in spec.required() for p in allowed_changes(e, start) if not p.endswith("._relative_order")]
    required += [bench_path(e.source, e.path) for e in spec.required() if e.entity in ("new_row", "member")]
    explorer = {(c.source, c.keys): _canonical(c.after) for c in material(diff(start, explorer_end), masks)}
    added: dict[str, Entry] = {}
    for rollout_id, end in sorted(completed.items()):
        if rollout_id in held_out:
            continue
        for change in material(diff(start, end), masks):
            path = bench_path(change.source, change.path) if change.resolvable else None
            if (
                path is None
                or _new_row(change)
                or explorer.get((change.source, change.keys)) == _canonical(change.after)
                or (change.source == "apps" and change.keys[0] != spec.app)
                or any(_overlap(path, p) for p in [*required, *protected])
                or any(_under(path, p) for p in allowed)
            ):
                continue
            added.setdefault(path, Entry(cls="incidental", source=change.source, path=change.path))
    if not added:
        return spec, []
    return spec.model_copy(update={"entries": [*spec.entries, *added.values()]}), list(added)


def _new_row(change: Change) -> bool:
    return change.kind == "added" and bool(change.keys) and isinstance(change.keys[-1], tuple)


def _under(path: str, allowed: str) -> bool:
    return path == allowed or path.startswith(allowed + ".") or path.startswith(allowed + "[")


def _overlap(path: str, other: str) -> bool:
    return _under(path, other) or _under(other, path)


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
