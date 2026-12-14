"""What an episode changed: ``end − start`` per state source, keyed by stable identity, less the volatile fields.

A change's ``keys`` locate it: a dict key is a string, and a list row is ``(field, value)``, the first of
``ID_FIELDS`` (bench_env's ``StateComparator`` order) that every row of the list carries with distinct values. A list
whose rows have no such field changes as a whole, with the rows it ``added`` and ``removed``. ``Change.path`` renders
the keys in ``mobilegym_synth.resolve``'s grammar (``chats[id=c1].unread``) when it can be read back that way.

Only the state sources are diffed (``STATE_SOURCES``): the route says where the screen is, not what the episode did.

    masks = learn_masks([NoopRun(start, end, opened_app=False), ...])  # at least three, one that opens the app
    reset_masks = learn_reset_masks(runs)                              # what differs between resets, for replays
    changes = masks.apply(diff(trace.start, trace.last))
    drop_reason(changes, apps=["gallery"])                             # None, "empty" or "second_app"
    trim(trace, masks)                                                 # the shortest step prefix reaching them
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from examples.experimental.cua_synth.v2.bundle import Bundle, Trace

ID_FIELDS = ("id", "wxid", "mid", "uid", "bookId", "chatId", "contactId", "messageId", "key")
STATE_SOURCES = {"mobilegym": ("apps", "os")}
MASKS_SCHEMA = "cua_synth.v2.masks/1"
MIN_NOOP_RUNS = 3
WILDCARD = "*"
# characters resolve's path grammar cannot carry inside a key or a selector value
_UNSAFE = frozenset(".[]=")

Key = str | tuple[str, str]


@dataclass(frozen=True)
class Change:
    source: str
    keys: tuple[Key, ...]
    kind: str  # "added" | "removed" | "changed"
    before: Any = None
    after: Any = None
    # for a list without row identity: the rows only one side holds, counted as a multiset
    added: tuple = ()
    removed: tuple = ()

    @property
    def path(self) -> str:
        return render(self.keys)

    @property
    def resolvable(self) -> bool:
        """Whether ``path`` reads back to this value through ``mobilegym_synth.resolve``."""
        return all(_safe(k) if isinstance(k, str) else _safe(k[0]) and _safe(k[1]) for k in self.keys)

    def signature(self) -> tuple:
        return (self.source, self.keys, self.kind, _canonical(self.after))


def render(keys: Sequence[Key]) -> str:
    out = ""
    for key in keys:
        if isinstance(key, str):
            out += f".{key}" if out else key
        else:
            out += f"[{key[0]}={key[1]}]"
    return out


def diff(start: Bundle, end: Bundle, sources: Sequence[str] | None = None) -> list[Change]:
    """Every change from ``start`` to ``end`` in the family's state sources, in a stable order."""
    if start.family != end.family:
        raise ValueError(f"cannot diff a {start.family} bundle against a {end.family} one")
    changes: list[Change] = []
    for source in sources or STATE_SOURCES[start.family]:
        _diff(source, (), start.sources.get(source), end.sources.get(source), changes)
    return changes


def _diff(source: str, keys: tuple, before: Any, after: Any, out: list[Change]) -> None:
    if isinstance(before, dict) and isinstance(after, dict):
        for k in sorted(set(before) | set(after), key=str):
            key = k if isinstance(k, tuple) else str(k)
            if k not in after:
                out.append(Change(source, (*keys, key), "removed", before=before[k]))
            elif k not in before:
                out.append(Change(source, (*keys, key), "added", after=after[k]))
            else:
                _diff(source, (*keys, key), before[k], after[k], out)
        return
    if isinstance(before, list) and isinstance(after, list):
        identity = _identity_field(before, after)
        if identity is not None:
            # a row's key is its (field, value) selector, never a dict key
            rows_before = {(identity, str(r[identity])): r for r in before}
            rows_after = {(identity, str(r[identity])): r for r in after}
            _diff(source, keys, rows_before, rows_after, out)
            return
        if _canonical(before) != _canonical(after):
            added, removed = _multiset_difference(after, before), _multiset_difference(before, after)
            out.append(Change(source, keys, "changed", before, after, tuple(added), tuple(removed)))
        return
    if _canonical(before) != _canonical(after):
        out.append(Change(source, keys, "changed", before, after))


def _identity_field(before: list, after: list) -> str | None:
    rows = before + after
    if not rows or not all(isinstance(r, dict) for r in rows):
        return None
    for name in ID_FIELDS:
        if all(name in r and isinstance(r[name], (str, int)) and not isinstance(r[name], bool) for r in rows):
            if all(len({str(r[name]) for r in side}) == len(side) for side in (before, after)):
                return name
    return None


def _multiset_difference(a: list, b: list) -> list:
    remaining = [_canonical(x) for x in b]
    out = []
    for item in a:
        c = _canonical(item)
        if c in remaining:
            remaining.remove(c)
        else:
            out.append(item)
    return out


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def _safe(text: str) -> bool:
    return bool(text) and not (_UNSAFE & set(text))


# ---- volatile masks ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class NoopRun:
    """A reset left alone: ``start`` and ``end`` bundles of an episode that did nothing, or only opened and closed the
    app under test (``opened_app``)."""

    start: Bundle
    end: Bundle
    opened_app: bool = False


def _general(keys: tuple[Key, ...]) -> tuple[Key, ...]:
    return tuple(k if isinstance(k, str) else (k[0], WILDCARD) for k in keys)


@dataclass(frozen=True)
class Masks:
    """Paths that change with nothing done, by source; a row selector's value is ``*``, matching any row."""

    patterns: frozenset[tuple[str, tuple[Key, ...]]] = frozenset()
    meta: dict = field(default_factory=dict, compare=False)

    def covers(self, change: Change) -> bool:
        return any(source == change.source and _under(change.keys, keys) for source, keys in self.patterns)

    def apply(self, changes: Iterable[Change]) -> list[Change]:
        return [c for c in changes if not self.covers(c)]

    def to_dict(self) -> dict:
        patterns = sorted(
            [source, [k if isinstance(k, str) else list(k) for k in keys]] for source, keys in self.patterns
        )
        return {"schema": MASKS_SCHEMA, "meta": self.meta, "patterns": patterns}

    @classmethod
    def from_dict(cls, body: dict) -> Masks:
        if body.get("schema") != MASKS_SCHEMA:
            raise ValueError(f"masks schema {body.get('schema')!r} is not {MASKS_SCHEMA!r}")
        patterns = frozenset(
            (source, tuple(k if isinstance(k, str) else (k[0], k[1]) for k in keys))
            for source, keys in body["patterns"]
        )
        return cls(patterns, body.get("meta") or {})


def _under(keys: tuple[Key, ...], pattern: tuple[Key, ...]) -> bool:
    if len(keys) < len(pattern):
        return False
    for k, p in zip(keys, pattern, strict=False):
        if isinstance(p, str):
            if k != p:
                return False
        elif isinstance(k, str) or k[0] != p[0] or p[1] not in (WILDCARD, k[1]):
            return False
    return True


def learn_masks(runs: Sequence[NoopRun], **meta) -> Masks:
    """Every path a no-op run changed, generalized over rows; needs ``MIN_NOOP_RUNS`` runs, one opening the app."""
    _check_runs(runs)
    patterns = frozenset((c.source, _general(c.keys)) for run in runs for c in diff(run.start, run.end))
    return Masks(patterns, {**meta, "runs": len(runs)})


def learn_reset_masks(runs: Sequence[NoopRun], **meta) -> Masks:
    """Every path that differs between the no-op runs' resets, generalized over rows: values a reset seeds from its
    own clock, which no episode changes. Only for comparing two resets; an episode's own diff never needs them."""
    _check_runs(runs)
    patterns = frozenset((c.source, _general(c.keys)) for run in runs[1:] for c in diff(runs[0].start, run.start))
    return Masks(patterns, {**meta, "runs": len(runs), "between": "resets"})


def _check_runs(runs: Sequence[NoopRun]) -> None:
    if len(runs) < MIN_NOOP_RUNS:
        raise ValueError(f"volatile masks need at least {MIN_NOOP_RUNS} no-op runs, not {len(runs)}")
    if not any(run.opened_app for run in runs):
        raise ValueError("one no-op run must open and close the app")


# ---- trimming and drops -----------------------------------------------------------------------------------------


def trim(trace: Trace, masks: Masks) -> int | None:
    """The fewest actions after which the masked state already shows the episode's whole masked change.

    0 for an episode that changed nothing; None when only the end bundle shows it, as when no step was captured."""
    target = _signatures(masks.apply(diff(trace.start, trace.last)))
    if not target:
        return 0
    for bundle in trace.steps:
        if _signatures(masks.apply(diff(trace.start, bundle))) == target:
            return bundle.step
    return None


def _signatures(changes: Iterable[Change]) -> frozenset:
    return frozenset(c.signature() for c in changes)


def drop_reason(changes: Sequence[Change], apps: Collection[str]) -> str | None:
    """Why a masked diff yields no single-app task: ``empty``, or ``second_app`` when it changes an app outside ``apps``.

    ``os`` state is no second app: the app under test writes some of it, such as the media store Gallery keeps."""
    if not changes:
        return "empty"
    if any(c.source == "apps" and (not c.keys or c.keys[0] not in apps) for c in changes):
        return "second_app"
    return None


# ---- comparing two runs ---------------------------------------------------------------------------------------

NEW = "<new>"
NOW = "<now>"
# a value stamped from the clock: epoch milliseconds within a day of the capture's own time
_CLOCK_WINDOW_MS = 24 * 3600 * 1000


def run_signature(start: Bundle, end: Bundle, masks: Masks) -> list[str]:
    """What a run changed, less what differs between two runs of the same actions by construction alone.

    The identity of a row the run added (generated afresh each run) becomes ``<new>``, and an epoch-millisecond value
    within a day of ``end``'s clock becomes ``<now>``; two runs reached the same masked end state when these are equal.
    """
    changes = masks.apply(diff(start, end))
    added = {c.keys[-1] for c in changes if c.kind == "added" and c.keys and isinstance(c.keys[-1], tuple)}
    now = ((end.sources.get("os") or {}).get("time") or {}).get("timestamp")

    def value(v):
        if isinstance(v, dict):
            return {k: NEW if (k, str(x)) in added else value(x) for k, x in v.items()}
        if isinstance(v, list):
            return [value(x) for x in v]
        if isinstance(now, int) and isinstance(v, int) and not isinstance(v, bool) and abs(v - now) < _CLOCK_WINDOW_MS:
            return NOW
        return v

    def key(k):
        return (k[0], NEW) if isinstance(k, tuple) and k in added else k

    rows = [
        [
            c.source,
            [key(k) for k in c.keys],
            c.kind,
            value(c.before),
            value(c.after),
            value(list(c.added)),
            value(list(c.removed)),
        ]
        for c in changes
    ]
    return sorted(_canonical(row) for row in rows)
