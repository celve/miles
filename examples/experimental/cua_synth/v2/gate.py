"""S3.4: the offline gate a compiled verifier passes on saved bundles before any rollout, and the static rules.

Every score here is state success (D3): the verifier's ``is_correct`` under a completed episode, so the stop reason
never decides it. The gate needs no sandbox:

- ``verify(start, start) = 0`` and ``verify(start, explorer_end) = 1``;
- each probe, a mutated copy of the explorer's end bundle, scores 0: per required entry a wrong value, the same value
  on the wrong record and the entry undone with the rest kept (partial), then one collateral edit inside a changed list
  and one change to a field the spec forbids;
- each malformed copy of the end bundle scores 0 without raising.

The static rules read the trace and its frame texts: every discovered value is shown whole on a screenshot, every
seeded item is shown, and the trimmed trajectory takes at most 70% of the family's turn cap.

    report = await offline_gate(spec, record, trace.start, trace.last)
    checks = static_rules(spec, trace, load_frames(trace_dir), seeded=texts)
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from examples.experimental.browser_page.recipes.mobilegym.mobilegym_synth import path_steps, resolve
from examples.experimental.cua_synth.v2 import verify as offline
from examples.experimental.cua_synth.v2.bundle import Bundle, Episode, Trace
from examples.experimental.cua_synth.v2.diff import Masks, diff, render, trim
from examples.experimental.cua_synth.v2.frames import Frame, shown_on
from examples.experimental.cua_synth.v2.spec import (
    BENCH_ID_FIELDS,
    Entry,
    Spec,
    bench_path,
    compile_spec,
    discovered_texts,
    row_of,
    value_of,
)
from examples.experimental.pillar1.x11 import TURN_CAPS

MAX_TRAJECTORY_SHARE = 0.7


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
    name: str
    bundle: Bundle
    targets: tuple[str, ...] = ()  # the bench_env change paths it mutated, which the incidental step leaves alone


# ---- the offline gate -----------------------------------------------------------------------------------------


async def state_score(record: dict, start: Bundle, end: Bundle, *, mobilegym_root=None) -> float:
    """1.0 when ``end`` satisfies ``record`` from ``start``, whatever stop reason the episode had."""
    report = await offline.verify(record, start, end, Episode("COMPLETE", end.step), mobilegym_root=mobilegym_root)
    return 1.0 if report["is_correct"] else 0.0


async def offline_gate(spec: Spec, record: dict, start: Bundle, end: Bundle, *, mobilegym_root=None) -> GateReport:
    cases = [("start_start", start, 0.0), ("start_end", end, 1.0)]
    built = probes(spec, start, end, mobilegym_root)
    cases += [(f"probe:{p.name}", p.bundle, 0.0) for p in built]
    cases += [(f"malformed:{p.name}", p.bundle, 0.0) for p in malformed(spec, start, end)]
    # every state has a field the spec forbids; finding none means the spec allows everything the probe could touch
    checks = (
        [] if any(p.name == "forbidden" for p in built) else [Check("probe:forbidden", False, "no field forbidden")]
    )
    for name, bundle, want in cases:
        try:
            got = await state_score(record, start, bundle, mobilegym_root=mobilegym_root)
            checks.append(Check(name, got == want, f"scored {got}, wants {want}"))
        except Exception as e:  # a verifier that raises on a saved state fails the gate, it does not stop it
            checks.append(Check(name, False, f"raised {type(e).__name__}: {e}"[:500]))
    return GateReport(tuple(checks))


# ---- probes -------------------------------------------------------------------------------------------------


def probes(spec: Spec, start: Bundle, end: Bundle, mobilegym_root=None) -> list[Probe]:
    """The mutated end bundles a sound verifier scores 0; a mutation that leaves the end unchanged is skipped. What
    counts as forbidden comes from the spec, never from the verifier under test."""
    forbidden = _unexpected_filter(compile_spec(spec, start)["expected_changes"], mobilegym_root)
    out = []
    for i, entry in enumerate(spec.required()):
        for kind, mutate in (("wrong_value", _wrong_value), ("wrong_record", _wrong_record), ("partial", _partial)):
            out.append(_probe(f"{kind}:{i}", end, lambda s, e=entry, m=mutate: m(e, spec, start, s)))
    out.append(_probe("collateral", end, lambda s: _collateral(spec, start, s, forbidden)))
    out.append(_probe("forbidden", end, lambda s: _forbidden(spec, s, forbidden)))
    return [dataclasses.replace(p, targets=_targets(end, p.bundle)) for p in out if p is not None]


def _targets(end: Bundle, probe: Bundle) -> tuple[str, ...]:
    return tuple(bench_path(c.source, c.path) for c in diff(end, probe) if c.resolvable)


def _probe(name: str, end: Bundle, mutate: Callable[[dict], bool]) -> Probe | None:
    sources = copy.deepcopy(dict(end.sources))
    if not mutate(sources) or _canonical(sources) == _canonical(end.sources):
        return None
    return Probe(name, dataclasses.replace(end, sources=sources, meta={**end.meta, "probe": name}))


def _wrong_value(entry: Entry, spec: Spec, start: Bundle, sources: dict) -> bool:
    if entry.entity == "member":
        members = resolve(sources[entry.source], entry.path)
        value = value_of(entry, start)
        if entry.change == "removed" or not isinstance(members, list) or value not in members:
            return False
        members[members.index(value)] = _other(value)
        return True
    holder, key = _slot(entry, spec, start, sources)
    if holder is None:
        return False
    holder[key] = _other(holder.get(key) if isinstance(holder, dict) else holder[key])
    return True


def _wrong_record(entry: Entry, spec: Spec, start: Bundle, sources: dict) -> bool:
    """The entry's value written to another row of the same list, its own row left as it started."""
    if entry.entity not in ("row", "new_row"):
        return False
    rows = resolve(sources[entry.source], entry.path)
    holder, key = _slot(entry, spec, start, sources)
    if holder is None or not isinstance(rows, list):
        return False
    value = holder.get(key)
    other = next((r for r in rows if isinstance(r, dict) and r is not holder and r.get(key) != value), None)
    if other is None:
        return False
    if entry.entity == "new_row":
        rows.remove(holder)
    else:
        _restore(holder, key, row_of(entry, start)[0])
    other[key] = value
    return True


def _partial(entry: Entry, spec: Spec, start: Bundle, sources: dict) -> bool:
    """This entry undone, every other change kept."""
    if entry.entity == "member":
        members = resolve(sources[entry.source], entry.path)
        value = value_of(entry, start)
        if not isinstance(members, list):
            return False
        if entry.change == "added" and value in members:
            members.remove(value)
        elif entry.change == "removed":
            members.append(value)
        return True
    holder, key = _slot(entry, spec, start, sources)
    if holder is None:
        return False
    if entry.entity == "new_row":
        holder.pop(key, None)
    elif entry.entity == "row":
        _restore(holder, key, row_of(entry, start)[0])
    else:
        parent = resolve(start.sources[entry.source], _parent_path(entry.path))
        _restore(holder, key, parent if isinstance(parent, dict) else {})
    return True


def _collateral(spec: Spec, start: Bundle, sources: dict, forbidden: Callable[[str, Any], bool]) -> bool:
    """One forbidden edit beside the change: another member, a field of another row of a changed list, or a sibling
    field."""
    for entry in spec.required():
        path = entry.path if entry.entity != "field" else _parent_path(entry.path)
        container = resolve(sources[entry.source], path)
        if entry.entity == "member" and isinstance(container, list):
            container.append(_other(container[0] if container else "collateral"))
            return True
        if entry.entity in ("row", "new_row") and isinstance(container, list):
            holder, _ = _slot(entry, spec, start, sources)
            rows = [r for r in container if isinstance(r, dict) and r is not holder and _identity(r) is not None]
            leaves = (leaf for r in rows for leaf in _leaves(r, f"{bench_path(entry.source, path)}[{_identity(r)}]"))
        elif entry.entity == "field" and isinstance(container, dict):
            leaves = _leaves(container, bench_path(entry.source, path))
        else:
            continue
        if _mutate_first(sources, leaves, forbidden):
            return True
    return False


def _forbidden(spec: Spec, sources: dict, forbidden: Callable[[str, Any], bool]) -> bool:
    """A change to the first field of the task's own state that the spec does not allow."""
    entry = spec.required()[0]
    head = path_steps(entry.path)[0]
    head = head[0] if isinstance(head, tuple) else head
    return _mutate_first(sources, _leaves(sources[entry.source].get(head), f"{entry.source}.{head}"), forbidden)


def _mutate_first(sources: dict, leaves: Iterator[tuple[str, Any]], forbidden: Callable[[str, Any], bool]) -> bool:
    for path, value in leaves:
        if forbidden(path, value):
            _set_bench(sources, path, _other(value))
            return True
    return False


# ---- malformed end bundles -----------------------------------------------------------------------------------


def malformed(spec: Spec, start: Bundle, end: Bundle) -> list[Probe]:
    """About ten broken copies of the end state, each of which a verifier scores 0 without raising."""
    entry = spec.required()[0]
    container = entry.path if entry.entity != "field" else _parent_path(entry.path)

    def at(path: str, make: Callable[[Any], Any]) -> Callable[[dict], bool]:
        def mutate(sources: dict) -> bool:
            return _replace(sources[entry.source], path, make)

        return mutate

    def top(key: str, value: Any) -> Callable[[dict], bool]:
        return lambda sources: _put(sources, key, value)

    def app(value: Any) -> Callable[[dict], bool]:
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
    }
    return [p for name, mutate in cases.items() if (p := _probe(name, end, mutate)) is not None]


def _put(holder: dict, key: str, value: Any) -> bool:
    holder[key] = value
    return True


def _wrap_values(value: Any) -> Any:
    if isinstance(value, list):
        return [[v] for v in value]
    if isinstance(value, dict):
        return {k: [v] for k, v in value.items()}
    return [value]


# ---- static rules ---------------------------------------------------------------------------------------------


def visibility(spec: Spec, start: Bundle, frames: list[Frame]) -> Check:
    """Each discovered value, and each literal naming an existing record, is shown whole on some screenshot."""
    missing = [t for t in discovered_texts(spec, start) if shown_on(frames, t) is None]
    return Check("rule:visibility", not missing, f"not shown on any frame: {missing}" if missing else "")


def seeded_shown(texts: list[str], frames: list[Frame]) -> Check:
    missing = [t for t in texts if shown_on(frames, t) is None]
    return Check("rule:seeded_shown", not missing, f"seeded items never shown: {missing}" if missing else "")


def trajectory(steps: int, family: str = "mobilegym") -> Check:
    cap = TURN_CAPS[family]
    limit = math.floor(cap * MAX_TRAJECTORY_SHARE)
    return Check("rule:trajectory", steps <= limit, f"{steps} steps, at most {limit} of the {family} cap {cap}")


def seed_texts(patches: list) -> list[str]:
    """What a seeded patch must show: each seeded row's first string value of two characters or more, and each
    seeded string field."""
    texts = []
    for patch in patches or []:
        for app_state in (patch.get("apps") or {}).values():
            texts += _seed_strings(app_state)
    return list(dict.fromkeys(texts))


def static_rules(
    spec: Spec, trace: Trace, frames: list[Frame], *, masks: Masks | None = None, seeded: list[str] | None = None
) -> list[Check]:
    steps = trim(trace, masks) if masks is not None else len(trace.steps)
    steps = len(trace.steps) if steps is None else steps
    texts = seed_texts(trace.record.get("patches") or []) if seeded is None else seeded
    return [visibility(spec, trace.start, frames), seeded_shown(texts, frames), trajectory(steps, trace.family)]


def _seed_strings(value: Any) -> list[str]:
    if isinstance(value, dict):
        return [s for v in value.values() for s in _seed_strings(v)]
    if isinstance(value, list):
        out = []
        for row in value:
            if isinstance(row, dict):
                named = [v for k, v in row.items() if isinstance(v, str) and len(v) >= 2 and k not in BENCH_ID_FIELDS]
                out += named[:1]
            else:
                out += _seed_strings(row)
        return out
    return [value] if isinstance(value, str) and len(value) >= 2 else []


# ---- state paths ---------------------------------------------------------------------------------------------


def _slot(entry: Entry, spec: Spec, start: Bundle, sources: dict) -> tuple[Any, Any]:
    """The container in ``sources`` holding the entry's value, and its key there; (None, None) when it is gone."""
    root = sources[entry.source]
    if entry.entity == "field":
        steps = path_steps(entry.path)
        parent = resolve(root, _parent_path(entry.path))
        last = steps[-1]
        return (parent, last) if isinstance(parent, dict) and isinstance(last, str) else (None, None)
    rows = resolve(root, entry.path)
    if not isinstance(rows, list):
        return None, None
    if entry.entity == "row":
        hit = [r for r in rows if isinstance(r, dict) and all(r.get(k) == v for k, v in entry.key.items())]
        return (hit[0], entry.field) if len(hit) == 1 else (None, None)
    group = [
        e
        for e in spec.entries
        if e.entity == "new_row" and (e.source, e.path, e.row) == (entry.source, entry.path, entry.row)
    ]
    want = {e.field: value_of(e, start) for e in group if e.cls == "required"}
    before = _identities(resolve(start.sources[entry.source], entry.path))
    for row in rows:
        if isinstance(row, dict) and _identity(row) not in before and all(row.get(k) == v for k, v in want.items()):
            return row, entry.field
    return None, None


def _identity(row: dict) -> str | None:
    field = next((f for f in BENCH_ID_FIELDS if f in row), None)
    return None if field is None else f"{field}={row[field]}"


def _identities(rows: Any) -> set:
    return {_identity(r) for r in rows if isinstance(r, dict)} - {None} if isinstance(rows, list) else set()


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


def _replace(root: dict, path: str, make: Callable[[Any], Any]) -> bool:
    steps = path_steps(path)
    if not steps:
        return False
    parent = resolve(root, _parent_path(path)) if len(steps) > 1 else root
    last = steps[-1]
    if not isinstance(parent, dict) or not isinstance(last, str) or last not in parent:
        return False
    parent[last] = make(parent[last])
    return True


def _leaves(value: Any, path: str) -> Iterator[tuple[str, Any]]:
    """Each scalar under ``value`` with its bench_env change path, rows named by their identity."""
    if isinstance(value, dict):
        for key in sorted(value, key=str):
            if not str(key).startswith("_") and not set(str(key)) & set(".[]="):
                yield from _leaves(value[key], f"{path}.{key}")
    elif isinstance(value, list):
        for i, row in enumerate(value):
            if isinstance(row, dict):
                identity = _identity(row)
                yield from _leaves(row, f"{path}[{identity}]" if identity else f"{path}[{i}]")
    elif _is_scalar(value):
        yield path, value


def _set_bench(sources: dict, path: str, value: Any) -> None:
    """Set the scalar at a path ``_leaves`` named."""
    node: Any = sources
    tokens = path.replace("[", ".[").split(".")
    for token in tokens[:-1]:
        node = _step_into(node, token)
    last = tokens[-1]
    if isinstance(node, list):
        node[int(last[1:-1])] = value
    else:
        node[last] = value


def _step_into(node: Any, token: str) -> Any:
    if not token.startswith("["):
        return node[token]
    inner = token[1:-1]
    if "=" not in inner:
        return node[int(inner)]
    field, value = inner.split("=", 1)
    return next(r for r in node if isinstance(r, dict) and str(r.get(field)) == value)


def _unexpected_filter(expected_changes: list[str], mobilegym_root) -> Callable[[str, Any], bool]:
    """Whether bench_env's side-effect diff would flag a change at a path, given the verifier's expected changes."""
    offline.load_adapter(mobilegym_root)._mobilegym()  # puts bench_env on the path
    from bench_env.task.base import BaseTask
    from bench_env.task.judge import StateComparator

    expected = list(expected_changes) + list(BaseTask.always_ignore)

    def unexpected(path: str, value: Any) -> bool:
        diff = {"path": path, "init": value, "curr": _other(value)}
        return bool(StateComparator.filter_unexpected_changes([diff], expected))

    return unexpected


def _is_scalar(value: Any) -> bool:
    return isinstance(value, (bool, int, float, str))


def _other(value: Any) -> Any:
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, float)):
        return value + 1
    if isinstance(value, str):
        return value + " x" if value else "x"
    if isinstance(value, list):
        return [*value, "x"]
    if isinstance(value, dict):
        return {**value, "_probe": 1}
    return "x"


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
