"""S3.4: the offline gate a compiled verifier passes on saved bundles before any rollout, and the static rules.

Every score here is state success (D3): the verifier's ``is_correct`` under a completed episode, so the stop reason
never decides it. The gate needs no sandbox:

- ``verify(start, start) = 0`` and ``verify(start, explorer_end) = 1``;
- each probe, a mutated copy of the explorer's end bundle, scores 0: per required entry a value no match admits, the
  same value on another record, and the entry undone with the rest kept (partial); then one forbidden edit beside the
  change (inside a changed list where there is one), one to each new row's pinned fields and one setting a field it lacks, and one to a field the spec
  forbids. A wrong string is replaced whole, never suffixed, so it reads as another value rather than the right one
  with an artifact. The far forbidden edit goes to a field a user sets: never an identity or a field the masks or
  navigation hide, a settings flag outside the changed container first. A probe that does not apply is reported with its
  reason; one that applies but cannot be built fails;
- each malformed copy of the end bundle scores 0 without raising.

What counts as forbidden comes from the spec's own compilation, never from the verifier under test. The static rules
read the trace and its frame texts: every discovered value is shown whole on a screenshot, every seeded item is shown,
and the trimmed trajectory takes at most 70% of the family's turn cap.

    report = await offline_gate(spec, record, trace.start, trace.last, during=trace.steps)
    checks = static_rules(spec, trace, load_frames(trace_dir), seeded=texts)
"""

from __future__ import annotations

import copy
import dataclasses
import itertools
import json
import math
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from examples.experimental.browser_page.recipes.mobilegym.mobilegym_synth import path_steps, resolve
from examples.experimental.cua_synth.v2 import desktop_spec
from examples.experimental.cua_synth.v2 import verify as offline
from examples.experimental.cua_synth.v2.bundle import Bundle, Episode, Trace
from examples.experimental.cua_synth.v2.diff import NAVIGATION, Change, Masks, diff, material, render, taken, trim
from examples.experimental.cua_synth.v2.frames import Frame, shown_on
from examples.experimental.cua_synth.v2.spec import (
    BENCH_ID_FIELDS,
    BOOKKEEPING,
    Entry,
    Spec,
    SpecError,
    admitted,
    bench_path,
    compile_spec,
    discovered_texts,
    frozen_fields,
    group_of,
    identity,
    keyed_map,
    new_row_groups,
    new_rows_in,
    row_fields,
    row_of,
    table,
    unset_fields,
    value_of,
)
from examples.experimental.pillar1.x11 import TURN_CAPS

MAX_TRAJECTORY_SHARE = 0.7
SETTINGS = re.compile(r"\.(\w*settings?|\w*preferences?|\w*config)\b", re.IGNORECASE)
NA = "n/a: "


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str = ""


@dataclass(frozen=True)
class GateReport:
    checks: tuple[Check, ...]

    @property
    def passed(self) -> bool:
        return all(c.ok for c in self.checks)

    def failed(self) -> list[Check]:
        return [c for c in self.checks if not c.ok]

    def to_dict(self) -> dict:
        return {"passed": self.passed, "checks": [dataclasses.asdict(c) for c in self.checks]}


@dataclass(frozen=True)
class Probe:
    """A mutated end bundle, or None with why: ``n/a: ...`` when the probe does not apply, else why it was not built."""

    name: str
    bundle: Bundle | None
    targets: tuple[str, ...] = ()  # the bench_env change paths it mutated, which the incidental step leaves alone
    missing: str = ""
    values: tuple[tuple[str, Any, Any], ...] = ()  # each mutated path with its end value and the probe's

    @property
    def applies(self) -> bool:
        return not self.missing.startswith(NA)


@dataclass(frozen=True)
class _Context:
    spec: Spec
    start: Bundle
    end: Bundle
    forbidden: Callable[[str, Any], bool]
    masks: Masks = Masks()


# ---- the offline gate -----------------------------------------------------------------------------------------


async def state_score(record: dict, start: Bundle, end: Bundle, *, mobilegym_root=None) -> float:
    """1.0 when ``end`` satisfies ``record`` from ``start``, whatever stop reason the episode had; a desktop verifier
    that errs raises, as a MobileGym one does."""
    report = await offline.verify(record, start, end, Episode("COMPLETE", end.step), mobilegym_root=mobilegym_root)
    if end.family == "desktop":
        if report["error"] is not None:
            raise RuntimeError(f"the desktop verifier failed: {report['error']}")
        return 1.0 if report["success"] else 0.0
    return 1.0 if report["is_correct"] else 0.0


async def offline_gate(
    spec: Spec,
    record: dict,
    start: Bundle,
    end: Bundle,
    *,
    mobilegym_root=None,
    during: Sequence[Bundle] = (),
    masks: Masks | None = None,
) -> GateReport:
    built = probes(spec, start, end, mobilegym_root=mobilegym_root, during=during, masks=masks)
    # a desktop end is scored only as the settle step took it, so nothing done is the start's state on the end's capture
    unchanged = dataclasses.replace(end, sources=start.sources) if end.family == "desktop" else start
    cases = [("start_start", unchanged, 0.0, ""), ("start_end", end, 1.0, "")]
    cases += [(f"probe:{p.name}", p.bundle, 0.0, p.missing) for p in built]
    cases += [(f"malformed:{p.name}", p.bundle, 0.0, "") for p in malformed(spec, start, end)]
    checks = []
    for name, bundle, want, missing in cases:
        if bundle is None:
            checks.append(Check(name, missing.startswith(NA), missing))
            continue
        try:
            got = await state_score(record, start, bundle, mobilegym_root=mobilegym_root)
            checks.append(Check(name, got == want, f"scored {got}, wants {want}"))
        except Exception as e:  # a verifier that raises on a saved state fails the gate, it does not stop it
            checks.append(Check(name, False, f"raised {type(e).__name__}: {e}"[:500]))
    return GateReport(tuple(checks))


# ---- probes -------------------------------------------------------------------------------------------------


def probes(
    spec: Spec,
    start: Bundle,
    end: Bundle,
    *,
    mobilegym_root=None,
    during: Sequence[Bundle] = (),
    masks: Masks | None = None,
) -> list[Probe]:
    """Every probe of the spec, built on ``end`` or reported missing; ``during`` as ``compile_spec`` takes it, and
    ``masks`` the app's volatile and reset masks, whose fields the far forbidden edit never picks."""
    if end.family == "desktop":
        return [_probe(name, end, mutate) for name, mutate in desktop_spec.probe_mutations(spec, start, end)]
    expected = compile_spec(spec, start, end, during)["expected_changes"]
    ctx = _Context(spec, start, end, _unexpected_filter(expected, mobilegym_root), masks or Masks())
    out = []
    for i, entry in enumerate(spec.required()):
        for kind, mutate in (("wrong_value", _wrong_value), ("wrong_record", _wrong_record), ("partial", _partial)):
            out.append(_probe(f"{kind}:{i}", end, lambda s, e=entry, m=mutate: m(e, ctx, s)))
        if entry.entity == "removed_row" and keyed_map(start.sources.get(entry.source), entry.path):
            out.append(_probe(f"key_kept:{i}", end, lambda s, e=entry: _key_kept(e, ctx, s)))
    collateral = _probe("collateral", end, lambda s: _collateral(ctx, s))
    out.append(collateral)
    for i, group in enumerate(new_row_groups(spec)):
        out.append(_probe(f"collateral_new_row:{i}", end, lambda s, g=group: _new_row_field(g, ctx, s)))
        out.append(_probe(f"unset_new_row:{i}", end, lambda s, g=group: _unset_field(g, ctx, s)))
    out.append(_probe("forbidden", end, lambda s: _forbidden(ctx, s, avoid=set(collateral.targets))))
    return out


def _probe(name: str, end: Bundle, mutate: Callable[[dict], str | None]) -> Probe:
    sources = copy.deepcopy(dict(end.sources))
    missing = mutate(sources)
    if missing is None and _canonical(sources) == _canonical(end.sources):
        missing = "the mutation left the end unchanged"
    if missing is not None:
        return Probe(name, None, missing=missing)
    bundle = dataclasses.replace(end, sources=sources, meta={**end.meta, "probe": name})
    changes = diff(end, bundle)
    if end.family == "desktop":
        paths = [desktop_spec.scope_path(c.source, c.keys) for c in changes]
        return Probe(
            name,
            bundle,
            tuple(paths),
            values=tuple((p, c.before, c.after) for p, c in zip(paths, changes, strict=True)),
        )
    kept = [c for c in changes if c.resolvable]
    paths = [bench_path(c.source, c.path) for c in kept]
    return Probe(
        name, bundle, tuple(paths), values=tuple((p, c.before, c.after) for p, c in zip(paths, kept, strict=True))
    )


def _wrong_value(entry: Entry, ctx: _Context, sources: dict) -> str | None:
    if entry.entity == "removed_row":
        return NA + "a removed row has no value to get wrong"
    values = admitted(entry, ctx.start)
    if entry.entity == "member":
        if entry.change == "removed":
            return NA + "a removed member has no value to get wrong"
        members = resolve(sources[entry.source], entry.path)
        if not isinstance(members, list) or values[0] not in members:
            return "the end lacks the added member"
        head = path_steps(entry.path)[0]
        state = ctx.start.sources[entry.source].get(head[0] if isinstance(head, tuple) else head)
        members[members.index(values[0])] = _same_form(values, members, values[0], state)
        return None
    holder, key = _slot(entry, ctx, sources)
    if holder is None:
        return "the end lacks the entry's record"
    wrong = _outside(values, holder.get(key))
    if wrong is None:
        return NA + "a boolean whose both values are admitted"
    holder[key] = wrong
    return None


def _wrong_record(entry: Entry, ctx: _Context, sources: dict) -> str | None:
    """The entry's value written to another row of the same list, its own row as it started (or never added); for a
    removed row, the row kept and another row of the list removed instead."""
    if entry.entity == "removed_row":
        rows = resolve(sources[entry.source], entry.path)
        others = [r for r in table(rows) or [] if isinstance(r, dict) and identity(r) is not None]
        if not others:
            return NA + "the list holds no other record"
        _put_back(entry, ctx, rows)
        _drop(rows, others[0])
        return None
    if entry.entity not in ("row", "new_row"):
        return NA + "a field or member names no record"
    rows = resolve(sources[entry.source], entry.path)
    holder, key = _slot(entry, ctx, sources)
    if holder is None or table(rows) is None:
        return "the end lacks the entry's record"
    others = [r for r in table(rows) if isinstance(r, dict) and r is not holder and identity(r) is not None]
    if not others:
        return NA + "the list holds no other record"
    value = copy.deepcopy(holder.get(key))
    if entry.entity == "new_row":
        _drop(rows, holder)
    else:
        _restore(holder, key, row_of(entry, ctx.start, ctx.spec.actor)[0])
    others[0][key] = value
    return None


def _partial(entry: Entry, ctx: _Context, sources: dict) -> str | None:
    """This entry undone, every other change kept."""
    if entry.entity == "member":
        members = resolve(sources[entry.source], entry.path)
        value = value_of(entry, ctx.start)
        if not isinstance(members, list):
            return "the end lacks the member list"
        if entry.change == "added":
            members[:] = [m for m in members if m != value]
        else:
            members.append(value)
        return None
    if entry.entity == "removed_row":
        rows = resolve(sources[entry.source], entry.path)
        if table(rows) is None:
            return "the end lacks the list"
        _put_back(entry, ctx, rows)
        return None
    holder, key = _slot(entry, ctx, sources)
    if holder is None:
        return "the end lacks the entry's record"
    if entry.entity == "new_row":
        rows = table(resolve(ctx.start.sources[entry.source], entry.path)) or []
        empty = _emptied(holder.get(key), rows, key)
        if empty is _NONE or empty in admitted(entry, ctx.start):
            return NA + "the new row's field is already empty, admits empty, or has no empty value the app holds"
        holder[key] = empty
    elif entry.entity == "row":
        _restore(holder, key, row_of(entry, ctx.start, ctx.spec.actor)[0])
    else:
        parent = resolve(ctx.start.sources[entry.source], _parent_path(entry.path))
        _restore(holder, key, parent if isinstance(parent, dict) else {})
    return None


def _key_kept(entry: Entry, ctx: _Context, sources: dict) -> str | None:
    """The removed row's key still held, by the row under another id: a map names its row by key, so nothing was removed."""
    rows = resolve(sources[entry.source], entry.path)
    if not isinstance(rows, dict):
        return "the end lacks the map"
    row, _ = row_of(entry, ctx.start, ctx.spec.actor)
    field = next(f for f in BENCH_ID_FIELDS if f in row)
    rows[str(row[field])] = {**copy.deepcopy(row), field: _outside([row[field]], row[field])}
    return None


_NONE = object()


def _emptied(value: Any, rows: list, key: str) -> Any:
    """``value``'s kind left empty, as a row the app holds without the stated content: ``_NONE`` when it is already
    empty, has no kind, or is a list or object no row of the start holds empty."""
    if not isinstance(value, (bool, int, float, str, list, dict)):
        return _NONE
    empty = type(value)()
    held = any(isinstance(r, dict) and type(r.get(key)) is type(empty) and r.get(key) == empty for r in rows)
    if value == empty or (isinstance(value, (list, dict)) and not held):
        return _NONE
    return empty


def _collateral(ctx: _Context, sources: dict) -> str | None:
    """One forbidden edit beside the change: another member, a field of another row of a changed list, or a sibling
    field; never an identity or a field the masks or navigation hide, and a settings flag first, live data last."""
    for entry in ctx.spec.required():
        path = entry.path if entry.entity != "field" else _parent_path(entry.path)
        container = resolve(sources[entry.source], path)
        if entry.entity == "member" and isinstance(container, list):
            container.append(_outside(container, container[0] if container else "collateral"))
            if material(diff(ctx.end, dataclasses.replace(ctx.end, sources=sources)), ctx.masks):
                return None
            container.pop()
            continue
        keys = _diff_keys(sources[entry.source], path)
        if entry.entity in ("row", "new_row", "removed_row") and table(container) is not None:
            holder, _ = _slot(entry, ctx, sources)
            base = bench_path(entry.source, path)
            rows = [r for r in table(container) if isinstance(r, dict) and r is not holder and identity(r) is not None]
            # bench_env names a list's row by a selector and a map's by its key, as diff keys them
            mapped = isinstance(container, dict)
            leaves = (
                leaf
                for r in rows
                for name, value in [identity(r).split("=", 1)]
                for leaf in _leaves(
                    r, base + (f".{value}" if mapped else f"[{name}={value}]"),
                    keys=(*keys, value if mapped else (name, value)),
                )
            )  # fmt: skip
        elif entry.entity == "field" and isinstance(container, dict):
            leaves = _leaves(container, bench_path(entry.source, path), keys=keys)
        else:
            continue
        shown = [
            leaf
            for leaf in leaves
            if leaf[2] not in BENCH_ID_FIELDS
            and ctx.forbidden(leaf[0], leaf[1][leaf[2]])
            and not any(m.covers(Change(entry.source, leaf[3], "changed")) for m in (ctx.masks, NAVIGATION))
        ]
        # masked or navigation fields are passed over by path; the chosen edit must still show in the diff
        for _, holder, key, _ in sorted(shown, key=lambda leaf: _rank(leaf, "")):
            before = holder[key]
            holder[key] = _outside([before], before)
            if material(diff(ctx.end, dataclasses.replace(ctx.end, sources=sources)), ctx.masks):
                return None
            holder[key] = before
    return NA + "no forbidden field beside the change"


def _diff_keys(root: Any, path: str) -> tuple:
    """``path``'s ``diff`` keys from its source's root: a list's row by its identity, a map's by its key."""
    keys, current = [], root
    for step in path_steps(path):
        if not isinstance(step, tuple):
            keys.append(str(step))
            current = current.get(step) if isinstance(current, dict) else None
            continue
        field, key, value = step
        rows = current.get(field) if isinstance(current, dict) else None
        current = next((r for r in table(rows) or [] if isinstance(r, dict) and str(r.get(key)) == str(value)), None)
        ident = identity(current) if current is not None else None
        if ident is None:
            return (*keys, field)
        name, row_id = ident.split("=", 1)
        keys += [field, row_id if isinstance(rows, dict) else (name, row_id)]
    return tuple(keys)


def _new_row_field(group: list[Entry], ctx: _Context, sources: dict) -> str | None:
    """A new row's unlisted field changed: the row is added with content the instruction never asked for."""
    rows = resolve(sources[group[0].source], group[0].path)
    found = new_rows_in(group, ctx.start, rows)
    if len(found) != 1:
        return "the end lacks the new row"
    frozen = frozen_fields(group, ctx.start, ctx.end)
    free = [k for k in sorted(frozen) if k in found[0] and _is_scalar(found[0][k])]
    if not free:
        return NA + "the new row has no unlisted field"
    found[0][free[0]] = _outside([found[0][free[0]]], found[0][free[0]])
    return None


def _unset_field(group: list[Entry], ctx: _Context, sources: dict) -> str | None:
    """A field the explorer's new row lacks set on the row, as the app's UI may (Notes pins a note by adding it)."""
    found = new_rows_in(group, ctx.start, resolve(sources[group[0].source], group[0].path))
    if len(found) != 1:
        return "the end lacks the new row"
    unset = unset_fields(group, ctx.start, ctx.end)
    if not unset:
        return NA + "the new row holds every field its list declares"
    kind = row_fields(group)[unset[0]]
    found[0][unset[0]] = True if kind == "boolean" else 1 if kind == "number" else "x"
    return None


def _forbidden(ctx: _Context, sources: dict, avoid: set[str] = frozenset()) -> str | None:
    """A change the spec does not allow to a field of the task's own state that a user sets: never an identity or a
    field the masks or navigation hide; a flag among the app's settings outside the changed container first, then
    one inside it, then any settings field, before the app's other state (view and playback flags, live data). A
    field in ``avoid``, the collateral probe's, comes last, so the two probes are distinct states where they can be."""
    entry = ctx.spec.required()[0]
    head = path_steps(entry.path)[0]
    head = head[0] if isinstance(head, tuple) else head
    # a row the episode added, with an identity or not, is diffed whole as one addition: a field of it is never a
    # forbidden edit
    changes = diff(ctx.start, ctx.end)
    added = {_canonical(c.after) for c in changes if c.kind == "added"}
    added |= {_canonical(row) for c in changes for row in c.added}
    leaves = _leaves(sources[entry.source].get(head), f"{entry.source}.{head}", skip=added, keys=(head,))
    allowed = [leaf for leaf in leaves if ctx.forbidden(leaf[0], leaf[1][leaf[2]])]
    if not allowed:
        return "no field of the task's state is forbidden"
    near = bench_path(entry.source, entry.path if entry.entity != "field" else _parent_path(entry.path))
    # masked or navigation fields are passed over by path, so only a chosen field costs a whole-state diff
    shown = [
        leaf
        for leaf in allowed
        if leaf[2] not in BENCH_ID_FIELDS
        and not any(m.covers(Change(entry.source, leaf[3], "changed")) for m in (ctx.masks, NAVIGATION))
    ]
    order = sorted(shown, key=lambda leaf: (leaf[0] in avoid, _rank(leaf, near)))
    for _, holder, key, _ in order:
        before = holder[key]
        holder[key] = _outside([before], before)
        if material(diff(ctx.end, dataclasses.replace(ctx.end, sources=sources)), ctx.masks):
            return None
        holder[key] = before
    return NA + "every forbidden field of the task's state is an identity or one the masks or navigation hide"


def _rank(leaf: tuple[str, Any, Any, tuple], near: str) -> int:
    path, holder, key, _ = leaf
    flag, setting = isinstance(holder[key], bool), bool(SETTINGS.search(path))
    if setting:
        return (0 if not _under_path(path, near) else 1) if flag else 2
    return 3 if flag else 4


def _under_path(path: str, prefix: str) -> bool:
    return path == prefix or path.startswith((f"{prefix}.", f"{prefix}["))


# ---- malformed end bundles -----------------------------------------------------------------------------------


def malformed(spec: Spec, start: Bundle, end: Bundle) -> list[Probe]:
    """About ten broken copies of the end state, each of which a verifier scores 0 without raising."""
    if end.family == "desktop":
        cases = desktop_spec.malformed_mutations(spec)
        return [p for name, mutate in cases if (p := _probe(name, end, mutate)).bundle is not None]
    entry = spec.required()[0]
    container = entry.path if entry.entity != "field" else _parent_path(entry.path)

    def at(path: str, make: Callable[[Any], Any]) -> Callable[[dict], str | None]:
        return lambda sources: None if _replace(sources[entry.source], path, make) else "no such container"

    def top(key: str, value: Any) -> Callable[[dict], None]:
        return lambda sources: _put(sources, key, value)

    def app(value: Any) -> Callable[[dict], None]:
        return lambda sources: _put(sources["apps"], spec.app, value)

    nest: Any = "x"
    for _ in range(64):
        nest = [nest]
    cases = {
        "no_apps": top("apps", {}),
        "no_os": top("os", {}),
        "apps_a_list": top("apps", []),
        "os_a_list": top("os", []),
        "app_missing": lambda s: _put(s, "apps", {k: v for k, v in s["apps"].items() if k != spec.app}),
        "app_null": app(None),
        "app_a_string": app("corrupt"),
        "app_deep_junk": app({"junk": nest}),
        "container_null": at(container, lambda v: None),
        "container_retyped": at(container, lambda v: {"0": v} if isinstance(v, list) else [v]),
        "values_wrapped": at(container, _wrap_values),
        "added_row_wrapped": lambda sources: _wrap_added(spec, start, sources),
    }
    return [p for name, mutate in cases.items() if (p := _probe(name, end, mutate)).bundle is not None]


def _wrap_added(spec: Spec, start: Bundle, sources: dict) -> str | None:
    """Each new row the spec names wrapped in a list where it stands, the list's other rows left as they are."""
    groups = new_row_groups(spec)
    for group in groups:
        rows = resolve(sources[group[0].source], group[0].path)
        found = new_rows_in(group, start, rows)
        if isinstance(rows, list):
            rows[:] = [[r] if any(r is f for f in found) else r for r in rows]
        elif isinstance(rows, dict):
            rows.update({k: [r] for k, r in rows.items() if any(r is f for f in found)})
    return None if groups else "no new row"


def _put(holder: dict, key: str, value: Any) -> None:
    holder[key] = value


def _wrap_values(value: Any) -> Any:
    if isinstance(value, list):
        return [[v] for v in value]
    if isinstance(value, dict):
        return {k: [v] for k, v in value.items()}
    return [value]


# ---- static rules ---------------------------------------------------------------------------------------------


def visibility(
    spec: Spec,
    start: Bundle,
    end: Bundle,
    frames: list[Frame],
    fronts: Mapping[int, str | None] | None = None,
    during: Sequence[Bundle] = (),
) -> Check:
    """Each discovered value, each label and each literal naming an existing record is shown whole on some screenshot;
    a value discovered in an app's state counts only on a frame where no other app is known to be in front."""
    fronts = fronts or {}
    missing = [
        texts for texts, app in discovered_texts(spec, start, end, during)
        if all(shown_on([f for f in frames if app is None or fronts.get(f.frame) in (None, app)], d) is None for d in texts)
    ]  # fmt: skip
    return Check("rule:visibility", not missing, f"not shown on any frame: {missing}" if missing else "")


def foreground(trace: Trace) -> dict[int, str | None]:
    """The app MobileGym had in front at each frame of the trace, as its OS state recorded it."""
    bundles = [trace.start, *trace.steps, *([trace.end] if trace.end else [])]
    return {b.frame: (b.sources.get("os") or {}).get("activeAppId") for b in bundles if b.frame is not None}


def seeded_shown(texts: list[str], frames: list[Frame]) -> Check:
    missing = [t for t in texts if shown_on(frames, t) is None]
    return Check("rule:seeded_shown", not missing, f"seeded items never shown: {missing}" if missing else "")


def trajectory(steps: int, family: str = "mobilegym") -> Check:
    cap = TURN_CAPS[family]
    limit = math.floor(cap * MAX_TRAJECTORY_SHARE)
    return Check("rule:trajectory", steps <= limit, f"{steps} steps, at most {limit} of the {family} cap {cap}")


def seed_texts(patches: list) -> list[str]:
    """What a seeded patch must show: each seeded row's first string value of two characters or more, and each
    seeded string field or integer."""
    texts = []
    for patch in patches or []:
        for app_state in (patch.get("apps") or {}).values():
            texts += _seed_strings(app_state)
    return list(dict.fromkeys(texts))


def static_rules(
    spec: Spec, trace: Trace, frames: list[Frame], *, masks: Masks | None = None, seeded: list[str] | None = None
) -> list[Check]:
    steps = trim(trace, masks) if masks is not None else None
    steps = taken(trace) if steps is None else steps
    texts = seed_texts(trace.record.get("patches") or []) if seeded is None else seeded
    try:
        seen = visibility(spec, trace.start, trace.last, frames, foreground(trace), trace.steps)
    except SpecError as e:  # a spec saved before check_spec refused it (a discovered value the start lacks)
        seen = Check("rule:visibility", False, f"{type(e).__name__}: {e}")
    return [
        seen,
        seeded_shown(texts, frames),
        trajectory(steps, trace.family),
    ]


def _seed_strings(value: Any) -> list[str]:
    if isinstance(value, dict):
        return [s for v in value.values() for s in _seed_strings(v)]
    if isinstance(value, list):
        out = []
        for row in value:
            if isinstance(row, dict):
                named = [v for k, v in row.items() if isinstance(v, str) and len(v) >= 2 and k not in BOOKKEEPING]
                out += named[:1]
            else:
                out += _seed_strings(row)
        return out
    if isinstance(value, int) and not isinstance(value, bool):
        return [str(value)]
    return [value] if isinstance(value, str) and len(value) >= 2 else []


# ---- state paths ---------------------------------------------------------------------------------------------


def _slot(entry: Entry, ctx: _Context, sources: dict) -> tuple[Any, Any]:
    """The container in ``sources`` holding the entry's value and its key there, found as the compiled verifier finds
    it: a row by its identity at the start, a new row by the values its match admits; (None, None) when it is gone."""
    root = sources[entry.source]
    if entry.entity == "field":
        parent, last = resolve(root, _parent_path(entry.path)), path_steps(entry.path)[-1]
        return (parent, last) if isinstance(parent, dict) and isinstance(last, str) else (None, None)
    rows = table(resolve(root, entry.path))
    if rows is None:
        return None, None
    if entry.entity == "removed_row":
        return None, None
    if entry.entity == "row":
        want = identity(row_of(entry, ctx.start, ctx.spec.actor)[0])
        hit = [r for r in rows if isinstance(r, dict) and identity(r) == want]
    else:
        hit = new_rows_in(group_of(ctx.spec, entry), ctx.start, rows)
    return (hit[0], entry.field) if len(hit) == 1 else (None, None)


def _put_back(entry: Entry, ctx: _Context, rows: list | dict) -> None:
    """The removed row back in ``rows`` where it stood at the start, or under its key in a map."""
    row, before = row_of(entry, ctx.start, ctx.spec.actor)
    if isinstance(rows, dict):
        rows[identity(row).split("=", 1)[1]] = copy.deepcopy(row)
    else:
        rows.insert(min(before.index(row), len(rows)), copy.deepcopy(row))


def _drop(rows: list | dict, row: dict) -> None:
    if isinstance(rows, dict):
        del rows[next(k for k, r in rows.items() if r is row)]
    else:
        rows.remove(row)


def _restore(holder: dict, key: str, original: dict) -> None:
    if key in original:
        holder[key] = copy.deepcopy(original[key])
    else:
        holder.pop(key, None)


def _parent_path(path: str) -> str:
    keys = []
    for step in path_steps(path)[:-1]:
        keys += [step[0], (step[1], step[2])] if isinstance(step, tuple) else [step]
    return render(keys)


def _replace(root: Any, path: str, make: Callable[[Any], Any]) -> bool:
    steps = path_steps(path)
    if not steps or not isinstance(root, dict):
        return False
    parent = resolve(root, _parent_path(path)) if len(steps) > 1 else root
    last = steps[-1]
    if not isinstance(parent, dict) or not isinstance(last, str) or last not in parent:
        return False
    parent[last] = make(parent[last])
    return True


def _leaves(
    value: Any, path: str, skip: set[str] = frozenset(), keys: tuple = ()
) -> Iterator[tuple[str, Any, Any, tuple]]:
    """Each scalar under ``value``: its bench_env change path, rows named by their identity, its holder and key, and
    its ``diff`` keys below ``keys`` (a row without an identity as its whole list); a row whose canonical form is in
    ``skip`` is passed over."""
    if isinstance(value, dict):
        for key in sorted(value, key=str):
            child = value[key]
            if str(key).startswith("_") or (isinstance(child, dict) and _canonical(child) in skip):
                continue
            if _is_scalar(child):
                yield f"{path}.{key}", value, key, (*keys, str(key))
            else:
                yield from _leaves(child, f"{path}.{key}", skip, (*keys, str(key)))
    elif isinstance(value, list):
        for i, row in enumerate(value):
            if isinstance(row, dict) and _canonical(row) not in skip:
                ident = identity(row)
                row_keys = (*keys, tuple(ident.split("=", 1))) if ident else keys
                yield from _leaves(row, f"{path}[{ident or i}]", skip, row_keys)


def _unexpected_filter(expected_changes: list[str], mobilegym_root) -> Callable[[str, Any], bool]:
    """Whether bench_env's side-effect diff would flag an edit at a path, given the spec's expected changes."""
    offline.load_adapter(mobilegym_root)._mobilegym()  # puts bench_env on the path
    from bench_env.task.base import BaseTask
    from bench_env.task.judge import StateComparator

    expected = list(expected_changes) + list(BaseTask.always_ignore)

    def unexpected(path: str, value: Any) -> bool:
        edit = {"path": path, "init": value, "curr": _outside([value], value)}
        return bool(StateComparator.filter_unexpected_changes([edit], expected))

    return unexpected


def _is_scalar(value: Any) -> bool:
    return isinstance(value, (bool, int, float, str))


def _outside(admitted_values: list, current: Any) -> Any:
    """A value of ``current``'s kind that no admitted value equals; None only for a boolean that admits both."""
    if isinstance(current, bool):
        return next((c for c in (not current, current) if c not in admitted_values), None)
    if isinstance(current, (int, float)):
        candidates = (current + n for n in itertools.count(1))
    elif isinstance(current, str):
        # never ``current`` with a suffix, which reads as the same value with an artifact
        candidates = (f"other{n or ''}" for n in itertools.count() if f"other{n or ''}" != current)
    elif isinstance(current, list):
        candidates = ([*current, f"x{n}"] for n in itertools.count())
    elif isinstance(current, dict):
        candidates = ({**current, "_probe": n} for n in itertools.count())
    else:
        candidates = (f"x{n}" for n in itertools.count())
    return next(c for c in candidates if c not in admitted_values)


def _same_form(admitted_values: list, members: list, current: Any, state: Any) -> Any:
    """Another id of ``current``'s form (``r/AskReddit``: ``r/...``), one the app's start ``state`` holds first, else
    ``r/other``: a bare ``other`` reads as an opaque id that may be the right one."""
    cut = max(current.rfind("/"), current.rfind(":")) + 1 if isinstance(current, str) else 0
    if not 0 < cut < len(current):
        return _outside(admitted_values, current)
    held = sorted({s for s in _strings(state) if s.startswith(current[:cut]) and len(s) > cut})
    named = (f"{current[:cut]}other{n or ''}" for n in itertools.count())
    return next(c for c in itertools.chain(held, named) if c not in admitted_values and c not in members)


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        for v in value:
            yield from _strings(v)
    elif isinstance(value, str):
        yield value


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
