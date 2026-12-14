"""What an episode changed: ``end − start`` per state source, keyed by stable identity, less the volatile fields.

A change's ``keys`` locate it: a dict key is a string, and a list row is ``(field, value)``, the first of
``ID_FIELDS`` (bench_env's ``StateComparator`` order) that every row of the list carries with distinct values. A list
whose rows have no such field changes as a whole, with the rows it ``added`` and ``removed``. ``Change.path`` renders
the keys in ``mobilegym_synth.resolve``'s grammar, ``chats[id=c1].unread`` or ``alarms["deskclock:a.2"]`` for a key
with dots, when it can be read back that way.

Only the state sources are diffed (``STATE_SOURCES``): the route says where the screen is, not what the episode did.

    masks = learn_masks([NoopRun(start, end, opened_app=False), ...])  # at least three, one that opens the app
    reset_masks = learn_reset_masks(runs)                              # what differs between resets, for replays
    changes = material(diff(trace.start, trace.last), masks)           # less volatile fields and navigation
    drop_reason(trace, masks, apps=["gallery"])                        # None, "empty" or "second_app"
    trim(trace, masks)                                                 # the shortest step prefix reaching them
"""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from examples.experimental.cua_synth.v2.bundle import Bundle, Trace

ID_FIELDS = ("id", "wxid", "mid", "uid", "bookId", "chatId", "contactId", "messageId", "key")
STATE_SOURCES = {"mobilegym": ("apps", "os"), "desktop": ("files", "config", "gsettings")}
MASKS_SCHEMA = "cua_synth.v2.masks/1"
MIN_NOOP_RUNS = 3
WILDCARD = "*"
ANY_ROW = (WILDCARD, WILDCARD)
# a key resolve's grammar reads bare; any other key is written as a JSON-quoted literal ["a.b"]
_PLAIN = re.compile(r'[^.\[\]"]+')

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
        """Whether ``path`` reads back to this value through ``mobilegym_synth.resolve``: a row selector needs a bare
        field before it and a value without ``]``."""
        return all(
            isinstance(k, str)
            or (i > 0 and _bare(self.keys[i - 1]) and _bare(k[0]) and "=" not in k[0] and k[1] and "]" not in k[1])
            for i, k in enumerate(self.keys)
        )

    def signature(self) -> tuple:
        return (self.source, self.keys, self.kind, _canonical(self.after))


def render(keys: Sequence[Key]) -> str:
    out = ""
    for key in keys:
        if isinstance(key, str) and not _bare(key):
            out += f"[{json.dumps(key, ensure_ascii=False)}]"
        elif isinstance(key, str):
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


def _bare(key: Key) -> bool:
    return isinstance(key, str) and _PLAIN.fullmatch(key) is not None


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
    """Paths that change with nothing done, by source; a row selector's value is ``*``, matching any row of that field,
    and ``ANY_ROW`` and a ``*`` key match any row and any key."""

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
            if k != p and not (p == WILDCARD and isinstance(k, str)):
                return False
        elif isinstance(k, str) or p[0] not in (WILDCARD, k[0]) or p[1] not in (WILDCARD, k[1]):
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
    """The fewest actions after which the state already shows the episode's whole ``material`` change.

    0 for an episode that changed nothing; None when only the end bundle shows it, as when no step was captured."""
    target = _signatures(material(diff(trace.start, trace.last), masks))
    if not target:
        return 0
    for bundle in trace.steps:
        if _signatures(material(diff(trace.start, bundle), masks)) == target:
            return bundle.step
    return None


def _signatures(changes: Iterable[Change]) -> frozenset:
    return frozenset(c.signature() for c in changes)


# the apps that write each part of MobileGym's os store (the longest matching prefix wins); the rest is the system's
OS_OWNERS: dict[tuple[str, ...], frozenset[str]] = {
    ("providers", "contacts"): frozenset({"contacts"}),
    ("providers", "media"): frozenset({"gallery"}),
    ("providers", "sms"): frozenset({"sms"}),
    ("services", "alarm_manager"): frozenset({"clock"}),
    ("hardware", "alarmSet"): frozenset({"clock"}),
    ("fileSystem",): frozenset({"file_manager", "gallery"}),
    ("settings",): frozenset({"settings"}),
    ("hardware",): frozenset({"settings"}),
    ("telephony",): frozenset({"settings"}),
    ("preferences",): frozenset({"settings"}),
}


_OFFICE = frozenset({"writer", "calc", "impress"})
# the desktop families that write each allow-listed config file (by name) and gsettings schema (by prefix)
DESKTOP_CONFIG_OWNERS: dict[str, frozenset[str]] = {
    "registrymodifications.xcu": _OFFICE,
    "vlcrc": frozenset({"vlc"}),
    "gimprc": frozenset({"gimp"}),
    "Preferences": frozenset({"chrome"}),
    "prefs.js": frozenset({"thunderbird"}),
}
GSETTINGS_OWNERS: dict[str, frozenset[str]] = {"org.gnome.gedit": frozenset({"gedit", "text_editor"})}


def owners(change: Change) -> frozenset[str] | None:
    """The apps that may have written ``change``: its own app, ``OS_OWNERS``'s for an os path, a desktop config file's
    or gsettings schema's app; None for the system's (any desktop document, and the rest of gsettings)."""
    if change.source == "apps":
        return frozenset(change.keys[:1])
    if change.source == "config":
        return DESKTOP_CONFIG_OWNERS.get(str(change.keys[0]).rsplit("/", 1)[-1])
    if change.source == "gsettings":
        schema = str(change.keys[0])
        return next((apps for p, apps in GSETTINGS_OWNERS.items() if schema == p or schema.startswith(p + ".")), None)
    if change.source != "os":
        return None
    for prefix, apps in sorted(OS_OWNERS.items(), key=lambda item: -len(item[0])):
        if change.keys[: len(prefix)] == prefix:
            return apps
    return None


# Navigation: state that says where the user is or what they looked at, never what they changed. First what bench_env's
# side-effect check never counts (``BaseTask.always_ignore``, bench_env/task/base.py:137 at the template's 5fbd3f34be)
# less its derived mirrors, os alarm_manager and media_session, then what an app writes on navigation alone, each beside
# its writer in MobileGym.
NAVIGATION = Masks(
    frozenset(
        [
            ("os", ("time",)),
            ("os", ("runningApps",)),
            ("os", ("activeAppId",)),
            ("os", ("activeTaskId",)),
            ("os", ("isLauncherVisible",)),
            ("os", ("isRecentsVisible",)),
            ("os", ("tasks",)),
            ("os", ("services", "taskManager")),
            ("os", ("services", "keyboard")),
            ("os", ("providers", "contacts", "contacts", ANY_ROW, "updatedAt")),
            ("os", ("providers", "contacts", "contacts", ANY_ROW, "lastContactedAt")),
            ("apps", ("answer_sheet",)),
            ("apps", (WILDCARD, "_temp")),
            # system/Calendar/state.ts:51 setSelectedDate, on tapping or jumping to a day; bench_env's query tasks
            # allow it (calendar/tasks.py:323)
            ("apps", ("calendar", "selectedDateTs")),
            # system/Browser/state.ts:49-97 switch and point tabs, and :102 records each page shown (BrowserApp.tsx:226),
            # which nothing removes; a tab opened or closed is a row added or removed, and stays a change
            ("apps", ("browser", "activeTabId")),
            ("apps", ("browser", "tabs", ANY_ROW, "url")),
            ("apps", ("browser", "tabs", ANY_ROW, "title")),
            ("apps", ("browser", "visitedUrls")),
            # apps/Alipay/pages/ChatPage.tsx:53 marks a chat read on opening it, and Alipay offers no read control:
            # bookkeeping, unlike SMS's mark read and unread (system/Sms/components/ConversationListPage.tsx:186)
            ("apps", ("alipay", "conversations", ANY_ROW, "lastReadAt")),
            # apps/TencentMeeting/state.ts:452, on opening a scheduled meeting; its query tasks allow it (tasks.py:373).
            # activeMeeting is not here: starting or chatting in a meeting is what StartFastMeeting and ChatInMeeting check
            ("apps", ("tencent_meeting", "currentScheduledMeeting")),
            # apps/Weather/pages/WeatherDailyForecastPage.tsx:213 caches yesterday's weather on opening the daily
            # forecast (utils/weatherStore.ts:198); bench_env reads it nowhere. Found by the browse run
            ("apps", ("weather", "bundlesByCityId", WILDCARD, "historicalYesterday")),
        ]
    )
)


def writers(trace: Trace, masks: Masks) -> dict[tuple[str, tuple[Key, ...]], frozenset[str]]:
    """Each masked, non-navigation change's possible writers: the foreground apps (``os.activeAppId``) around every
    captured step that changed it, an ancestor or a descendant of it, so a row keeps the app that created it after
    another edits it. A step made on the home screen names no app."""
    bundles = [trace.start, *trace.steps, *([trace.end] if trace.end is not None else [])]
    touched = []
    for before, after in zip(bundles, bundles[1:], strict=False):
        apps = frozenset(a for b in (before, after) if (a := _foreground(b)) is not None)
        touched += [(c.source, c.keys, apps) for c in material(diff(before, after), masks)]
    return {
        (c.source, c.keys): frozenset().union(
            *(apps for source, keys, apps in touched if source == c.source and _overlap(keys, c.keys))
        )
        for c in material(diff(trace.start, trace.last), masks)
    }


def material(changes: list[Change], masks: Masks) -> list[Change]:
    """``changes`` less the volatile fields and navigation: what trimming, the drops and a task's change are about."""
    return NAVIGATION.apply(masks.apply(changes))


def _overlap(a: tuple[Key, ...], b: tuple[Key, ...]) -> bool:
    return a[: len(b)] == b[: len(a)]


def _foreground(bundle: Bundle) -> str | None:
    return (bundle.sources.get("os") or {}).get("activeAppId") or None


def drop_reason(trace: Trace, masks: Masks, apps: Collection[str]) -> str | None:
    """Why a trace's masked change yields no single-app task: ``empty`` when it changed nothing but navigation, or
    ``second_app`` when an app outside ``apps`` may have written any of it (``writers``), or it touches state only such
    an app writes, in its own store or its part of the os store (``OS_OWNERS``)."""
    written = writers(trace, masks)
    if not written:
        return "empty"
    for change in material(diff(trace.start, trace.last), masks):
        written_by = owners(change)
        if written[(change.source, change.keys)] - set(apps) or (
            written_by is not None and not written_by & set(apps)
        ):
            return "second_app"
    return None


# ---- comparing two runs ---------------------------------------------------------------------------------------

NEW = "<new>"
NOW = "<now>"
# fields an app stamps from the clock on any edit (bench_env ignores contacts' too); scheduled times are not among them
AUTO_STAMPS = frozenset({"updatedAt"})
_CLOCK_WINDOW_MS = 24 * 3600 * 1000


def run_signature(start: Bundle, end: Bundle, masks: Masks) -> list[str]:
    """What a run changed, less what differs between two runs of the same actions by construction alone.

    The identity of a row the run added (generated afresh each run) becomes ``<new>``, and an ``AUTO_STAMPS`` field's
    epoch milliseconds within a day of ``end``'s clock become ``<now>``; two runs reached the same masked end state when
    these are equal.
    """
    changes = masks.apply(diff(start, end))
    added = {c.keys[-1] for c in changes if c.kind == "added" and c.keys and isinstance(c.keys[-1], tuple)}
    now = ((end.sources.get("os") or {}).get("time") or {}).get("timestamp")

    def value(v, stamp=False):
        if isinstance(v, dict):
            return {k: NEW if (k, str(x)) in added else value(x, k in AUTO_STAMPS) for k, x in v.items()}
        if isinstance(v, list):
            return [value(x) for x in v]
        if stamp and isinstance(now, int) and isinstance(v, int) and abs(v - now) < _CLOCK_WINDOW_MS:
            return NOW
        return v

    def key(k):
        return (k[0], NEW) if isinstance(k, tuple) and k in added else k

    rows = [
        [
            c.source,
            [key(k) for k in c.keys],
            c.kind,
            value(c.before, bool(c.keys) and c.keys[-1] in AUTO_STAMPS),
            value(c.after, bool(c.keys) and c.keys[-1] in AUTO_STAMPS),
            value(list(c.added)),
            value(list(c.removed)),
        ]
        for c in changes
    ]
    return sorted(_canonical(row) for row in rows)
