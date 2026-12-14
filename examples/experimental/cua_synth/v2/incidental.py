"""The incidental-field step: fields the judge's completed successes change differently, allowed after S4 (design §3 S3,
Manager's pick A5).

A pure function, no model call, run by S5 before any repair. It compares the explorer's end with every rollout end the
judge called completed, leaving out the reserved held-out positive and negative, and allows a field only where such a
success changed it to something the explorer's end does not hold, no entry of the spec speaks for it already (so a
required field stays exact and an explicitly forbidden one stays forbidden), and no probe or the negative targets it.
A row a rollout added and a container changed in place are never allowed this way: the first's identity is generated
afresh each run, and the second would allow every field beneath it.

    spec, added = incidental_step(spec, start, explorer_end, {"r1": end1, ...}, held_out={"r3"}, masks=masks)
"""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping
from typing import Any

from examples.experimental.cua_synth.v2 import desktop_spec
from examples.experimental.cua_synth.v2.bundle import Bundle
from examples.experimental.cua_synth.v2.diff import Change, Masks, diff, material
from examples.experimental.cua_synth.v2.spec import (
    DesktopEntry,
    Entry,
    Spec,
    SpecError,
    bench_path,
    compile_spec,
    entry_scope,
    under,
)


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
    compile_spec(spec, start, explorer_end)
    scope = _scope(start.family)
    spoken = [desktop_spec.entry_scope(e) if scope else entry_scope(e, start, spec.actor) for e in spec.entries]
    explorer = {(c.source, c.keys): _canonical(c.after) for c in material(diff(start, explorer_end), masks)}
    added: dict[str, Entry] = {}
    for rollout_id, end in sorted(completed.items()):
        if rollout_id in held_out:
            continue
        for change in material(diff(start, end), masks):
            path = scope(change) if scope else bench_path(change.source, change.path) if change.resolvable else None
            if (
                path is None
                or _new_row(change)
                or _in_place_container(change)
                or explorer.get((change.source, change.keys)) == _canonical(change.after)
                or (change.source == "apps" and change.keys[0] != spec.app)
                or any(under(path, p) or under(p, path) for p in [*spoken, *protected, *added])
            ):
                continue
            entry = (DesktopEntry if scope else Entry)(cls="incidental", source=change.source, path=change.path)
            if _compiles(spec, [*added.values(), entry], start, explorer_end):
                added[path] = entry
    if not added:
        return spec, []
    return _with(spec, list(added.values())), list(added)


def _scope(family: str):
    """A desktop change's location as ``desktop_spec.scope_path`` writes it; None for MobileGym's ``bench_path``."""
    return (lambda c: desktop_spec.scope_path(c.source, c.keys)) if family == "desktop" else None


def _with(spec: Spec, entries: list[Entry]) -> Spec:
    return spec.model_copy(update={"entries": [*spec.entries, *entries]})


def _compiles(spec: Spec, entries: list[Entry], start: Bundle, explorer_end: Bundle) -> bool:
    """Whether the spec with ``entries`` still compiles: an entry the compiler refuses, such as a removed subtree the
    explorer's end keeps, is left out rather than returned."""
    try:
        compile_spec(_with(spec, entries), start, explorer_end)
    except SpecError:
        return False
    return True


def _new_row(change: Change) -> bool:
    return change.kind == "added" and bool(change.keys) and isinstance(change.keys[-1], tuple)


def _in_place_container(change: Change) -> bool:
    return (
        change.kind == "changed" and isinstance(change.before, (dict, list)) and isinstance(change.after, (dict, list))
    )


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
