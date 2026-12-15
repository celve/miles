"""The incidental-field step: fields the judge's completed successes change differently, allowed after S4 (design §3 S3,
Manager's pick A5).

A pure function, no model call, run by S5 before any repair. It diffs every rollout the judge called completed against
its own start, since each episode ran from its own reset, leaving out the reserved held-out positive and negative, and
allows a field only where such an episode changed it to something the explorer's own change does not hold, no entry of
the spec speaks for it already (so a required field stays exact and an explicitly forbidden one stays forbidden), no
probe or the negative targets it, and no considered rollout's reset seeded it differently from the explorer's. Such a
field, like a directory id stamped from the clock, is reset noise for the whole candidate: never allowed, whichever
rollout changed it, and logged by rollout. A row a
rollout added and a container changed in place are never allowed this way: the first's identity is generated afresh
each run, and the second would allow every field beneath it.

    spec, added, noise = incidental_step(spec, start, explorer_end, {"r1": (start1, end1), ...}, held_out={"r3"},
                                         masks=masks)
"""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from examples.experimental.cua_synth.v2 import desktop_spec
from examples.experimental.cua_synth.v2.bundle import Bundle
from examples.experimental.cua_synth.v2.diff import Change, Key, Masks, diff, material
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
    completed: Mapping[str, tuple[Bundle, Bundle]],
    *,
    held_out: Collection[str],
    masks: Masks,
    protected: Collection[str] = (),
    during: Sequence[Bundle] = (),
) -> tuple[Spec, list[str], dict[str, list[str]]]:
    """``spec`` with an incidental entry per field the step allows, those fields' bench_env change paths, and per rollout
    the changed paths refused as reset noise.

    ``completed`` maps rollout ids to the ``(start, end)`` bundles of the episodes the judge called completed;
    ``protected`` holds the change paths the probes (``gate.Probe.targets``) and the independent negative target."""
    compile_spec(spec, start, explorer_end, during)
    scope = _scope(start.family)
    spoken = [desktop_spec.entry_scope(e) if scope else entry_scope(e, start, spec.actor) for e in spec.entries]
    explorer = {(c.source, c.keys): _canonical(c.after) for c in material(diff(start, explorer_end), masks)}
    considered = {rid: pair for rid, pair in sorted(completed.items()) if rid not in held_out}
    seeded = {(c.source, c.keys) for own_start, _ in considered.values() for c in diff(start, own_start)}
    added: dict[str, Entry] = {}
    noise: dict[str, list[str]] = {}
    for rollout_id, (own_start, end) in considered.items():
        for change in material(diff(own_start, end), masks):
            path = scope(change) if scope else bench_path(change.source, change.path) if change.resolvable else None
            if any(source == change.source and _overlap(keys, change.keys) for source, keys in seeded):
                noise.setdefault(rollout_id, []).append(path or f"{change.source}:{change.path}")
                continue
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
            if _compiles(spec, [*added.values(), entry], start, explorer_end, during):
                added[path] = entry
    if not added:
        return spec, [], noise
    return _with(spec, list(added.values())), list(added), noise


def _scope(family: str):
    """A desktop change's location as ``desktop_spec.scope_path`` writes it; None for MobileGym's ``bench_path``."""
    return (lambda c: desktop_spec.scope_path(c.source, c.keys)) if family == "desktop" else None


def _with(spec: Spec, entries: list[Entry]) -> Spec:
    return spec.model_copy(update={"entries": [*spec.entries, *entries]})


def _compiles(spec: Spec, entries: list[Entry], start: Bundle, explorer_end: Bundle, during: Sequence[Bundle]) -> bool:
    """Whether the spec with ``entries`` still compiles: an entry the compiler refuses, such as a removed subtree the
    explorer's end keeps, is left out rather than returned."""
    try:
        compile_spec(_with(spec, entries), start, explorer_end, during)
    except SpecError:
        return False
    return True


def _overlap(a: tuple[Key, ...], b: tuple[Key, ...]) -> bool:
    return a[: len(b)] == b[: len(a)]


def _new_row(change: Change) -> bool:
    return change.kind == "added" and bool(change.keys) and isinstance(change.keys[-1], tuple)


def _in_place_container(change: Change) -> bool:
    return (
        change.kind == "changed" and isinstance(change.before, (dict, list)) and isinstance(change.after, (dict, list))
    )


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
