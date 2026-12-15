"""The author's task spec and its compiler: a spec in, a ``mobilegym-assert`` verifier out, by fixed code (design §3 S3, D6).

The author states the instruction and one entry per changed field. An entry names its entity, its class and, for a
required one, the value the end state must hold and how to match it:

- ``entity``: ``field`` (a path to one value; a required one selects no row), ``row`` (a field of the one existing list
  row its natural ``key`` selects, never by a generated id or an owner field; in a list of several users' rows the
  compiler adds the acting user, ``Spec.actor``, which the run supplies), ``new_row`` (a field of a row the episode
  adds, rows told apart by ``row``), ``removed_row`` (the one existing row of a list its natural ``key`` selects, which
  the episode removes whole; required, with no field or value, every key field stated) or ``member`` (a value ``added`` to or ``removed`` from a flat list).
- ``class``: ``required`` (the instruction asks for it), ``incidental`` (allowed, not asked) or ``forbidden``. Every change
  the spec does not allow is forbidden: bench_env's side-effect diff fails it, and a new row's other fields that would
  make it another action (``pinned``: a reference or owner, a kind, a list of content) keep the explorer's values, or
  stay unset where the explorer's row lacks them (read through a required value no start row holds); its other
  unstated fields are free, as the instruction leaves them to the app's defaults. Entries never overlap, an incidental
  field is a leaf or a subtree added or removed whole, and a bookkeeping field (``BOOKKEEPING``) is never forbidden.
- ``value``: ``target`` (a value the instruction sets, frozen here) or ``discovered`` (``<source>:<path>``, read from the
  start bundle at compile time, matched exactly).
- ``match``: ``exact`` or ``any_of`` (``options``). ``normalized`` is refused: mobilegym-assert has no case-insensitive
  match.

``literals`` bind each quoted text or number of the instruction to the entry whose value or key it states, and must
match it (a path also shows as its file name, an hour and minute key as ``H:MM``). Every value a required entry admits
is stated, each ``any_of`` option included, and every row's key is named; a field's word-like value may instead appear
as a whole word. A discovered value, and each literal naming a row, must be shown on screen (``gate.visibility``).

    spec = Spec.from_reply(reply, app="notes")
    verifier = compile_spec(spec, trace.start, trace.last, trace.steps)  # {"kind": "assert", "assertions": [...], "expected_changes": [...]}
    record = task_record(spec, verifier, trace.record)
"""

from __future__ import annotations

import functools
import itertools
import json
import re
import unicodedata
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from examples.experimental.browser_page.recipes.mobilegym.mobilegym_synth import (
    InvalidRecord,
    check_record,
    check_scope,
    path_steps,
    resolve,
)
from examples.experimental.cua_synth.adapters import browser_page_fields
from examples.experimental.cua_synth.v2 import clock_audit
from examples.experimental.cua_synth.v2.bundle import Bundle
from examples.experimental.cua_synth.v2.diff import AUTO_STAMPS
from examples.experimental.cua_synth.v2.frames import NUMBER, holds, numbers
from examples.experimental.cua_synth.v2.snapshot_diff import ID_FIELDS
from pydantic import BaseModel, ConfigDict, Field

SCHEMA = "cua_synth.v2.spec/1"
# bench_env StateComparator._find_id_field: the first of these the list's first row holds names its rows
BENCH_ID_FIELDS = ("id", "wxid", "mid", "uid", "bookId", "chatId", "contactId", "messageId", "key")
# fields an app fills in itself on a new row; any other field of a new row keeps the explorer's value
BOOKKEEPING = frozenset({*BENCH_ID_FIELDS, "createdAt", *AUTO_STAMPS})
# a list whose rows hold one of these with several values keeps several users' data
OWNER_FIELDS = ("owner", "ownerId", "userId", "authorId", "senderId", "sender", "accountId")
# a new row's unstated fields that choose what kind of row it is
KIND_FIELDS = ("type", "kind")
# a new row's flags that put it in another list or state (Notes hideNote sets isPrivate), not a cosmetic default
_LIFECYCLE = re.compile(
    r"(?:is_?)?(?:private|hidden|archived|deleted|trashed|locked|draft|spam|blocked)", re.IGNORECASE
)
# lists whose owner-named field holds the other party, so it keys their rows and is no owner (MobileGym 5fbd3f34be)
COUNTERPARTY_FIELDS: dict[tuple[str, tuple[str, ...]], frozenset[str]] = {
    ("os", ("providers", "sms", "conversations")): frozenset({"sender"}),  # os/providers/SmsProvider.ts:69
    ("apps", ("redbook", "chats")): frozenset({"userId"}),  # apps/Redbook/types.ts:17 ChatConversation, the partner
    ("apps", ("redbook", "notifications")): frozenset({"userId"}),  # types.ts:27 Notification, who acted
}
MAX_ANY_OF = 16
# how far outside the episode's own clock readings a new row's stamp may fall: a write lands between two snapshots
CLOCK_SLACK_MS = 60_000
# how long before the start's capture a reset may have stamped ids into its seeded state
RESET_SLACK_MS = 3_600_000
# new-row fields an app fills from its own clock, never from the user: (list path, field) -> how the app writes them
CLOCK_STAMPS = clock_audit.stamps(clock_audit.load_audit())
_SELECTOR_VALUE = re.compile(r"[^\]]+")
_BARE = re.compile(r'[^.\[\]"=]+')
_QUOTED = re.compile(r'"([^"]+)"|“([^”]+)”|‘([^’]+)’|「([^」]+)」|『([^』]+)』|《([^》]+)》|\'([^\']+)\'')
_WORD = re.compile(r"\w+")
# when a new row's time is said in words: a relative day, a weekday, a date, a clock time or a part of the day
TIME_WORDS = re.compile(
    r"今天|明天|大?后天|昨天|前天|今晚|明晚|明早|今早|当天|次日|隔天|本周|下周|上周|这周|周末|工作日|周[一二三四五六日天]"
    r"|星期[一二三四五六日天]|礼拜[一二三四五六日天]|[上下这本]个?月|月[初中底末]|[今明去前]年|年[初中底末]|每[天日周月年]"
    r"|[0-9一二三四五六七八九十两半]+\s*个?\s*(?:分钟|小时|钟头|天|日|周|星期|礼拜|月|年)\s*(?:后|以后|之后|前|以前|之前|内)"
    r"|[0-9一二三四五六七八九十]+\s*月份?|[0-9一二三四五六七八九十]+\s*[日号](?![本元线楼机码位房车])"
    r"|上午|下午|中午|晚上|凌晨|傍晚|早上|夜里|半夜|[0-9０-９]+\s*[点時时]|(?:十[一二]?|[二三四五六七八九两])\s*点|[0-9]+\s*[月]\s*[0-9]+\s*[日号]|[0-9]{4}[-/年]"
    r"|(?<![0-9])[0-9]{1,2}[:：][0-9]{2}(?![0-9])|\b(?:today|tonight|tomorrow|yesterday|day after tomorrow"
    r"|(?:this|next|last|coming)\s+(?:week|weekend|month|year|monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
    r"|weekend|weekday|monday|tuesday|wednesday|thursday|friday|saturday|sunday|morning|afternoon|evening|noon|midnight"
    r"|january|february|march|april|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug"
    r"|sep|sept|oct|nov|dec|daily|weekly|monthly|yearly|every\s+(?:day|week|month|year)"
    r"|(?:in|within|after)\s+(?:a|an|one|two|three|four|five|six|seven|eight|nine|ten|[0-9]+)\s+(?:minutes?|hours?|days?"
    r"|weeks?|months?|years?)|[0-9]+\s+(?:minutes?|hours?|days?|weeks?|months?|years?)\s+(?:later|from now|ago)"
    r"|[0-9]{1,2}(?:st|nd|rd|th)|[0-9]{1,2}\s*(?:am|pm|a\.m\.|p\.m\.|o'clock))\b",
    re.IGNORECASE,
)
# a new row's fields that hold when it is: a start or end, a date, a time
_TIME_FIELD = re.compile(r"(?:Ts|Time|Date|At)$|^(?:ts|time|date|start|end|due|hour|minute)$")
_ENUM = re.compile(r'"[^"]*"(?:\|"[^"]*")+')
# a time an app shows relative to now ("刚刚", "3分钟前", "just now"), derived from a stamp and changing as time passes
_RELATIVE_TIME = re.compile(
    r"\s*(?:刚刚|刚才|just now|[0-9一两二三四五六七八九十几半]+\s*(?:秒|分钟|小时|天|周|个月|年)(?:以)?前|[0-9]+\s*[smhdw]"
    r"|(?:[0-9]+|an?|one)\s*(?:s|m|h|d|w|y|secs?|seconds?|mins?|minutes?|hrs?|hours?|days?|weeks?|months?|years?)\s+ago)\s*",
    re.IGNORECASE,
)


class SpecError(ValueError):
    """A spec the compiler refuses: it names no record, an ambiguous one, a draft, or a match the verifier cannot make."""


class Value(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: Any = None
    discovered: str | None = Field(default=None, description='"<apps|os>:<path>" in the start state it was read from')


class Entry(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    cls: Literal["required", "incidental", "forbidden"] = Field(alias="class")
    source: Literal["apps", "os"] = "apps"
    path: str = Field(description="a field's path, or the list a row or member lives in, e.g. notes.notes")
    entity: Literal["field", "row", "new_row", "removed_row", "member"] = "field"
    role: str = Field(default="", description="which record, in words, for the judge and the log")
    key: dict[str, Any] = Field(default_factory=dict, description="row, removed_row: the natural key fields")
    row: str = Field(default="", description="new_row: which new row, when the episode adds several")
    field: str | None = Field(default=None, description="row and new_row: the field within the row")
    change: Literal["added", "removed"] = "added"
    value: Value | None = None
    match: Literal["exact", "normalized", "any_of"] = "exact"
    options: list[Any] = Field(default_factory=list)


class DesktopEntry(Entry):
    """An entry over a desktop bundle's state (``desktop_spec``)."""

    source: Literal["files", "config", "gsettings"]


class Binding(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    entry: int
    to: Literal["value", "key", "label"] = "value"


class AuthorReply(BaseModel):
    """What the author model writes."""

    model_config = ConfigDict(extra="forbid")
    instruction: str
    entries: list[Entry]
    literals: list[Binding] = Field(default_factory=list)


class DesktopAuthorReply(AuthorReply):
    entries: list[DesktopEntry]


class Spec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    spec_schema: Literal["cua_synth.v2.spec/1"] = Field(default=SCHEMA, alias="schema")
    app: str
    instruction: str
    entries: list[DesktopEntry | Entry]
    literals: list[Binding] = Field(default_factory=list)
    actor: dict[str, Any] = Field(default_factory=dict, description="the acting user's owner fields, from the run")

    @classmethod
    def from_reply(cls, reply: AuthorReply, app: str, actor: dict | None = None) -> Spec:
        return cls(app=app, actor=actor or {}, **reply.model_dump(by_alias=True))

    def to_dict(self) -> dict:
        return self.model_dump(by_alias=True, mode="json")

    def required(self) -> list[Entry]:
        return [e for e in self.entries if e.cls == "required"]


def _desktop():
    from examples.experimental.cua_synth.v2 import desktop_spec  # it builds on this module's Spec and helpers

    return desktop_spec


def task_record(spec: Spec, verifier: dict, base: dict | None = None) -> dict:
    if verifier.get("kind") == _desktop().VERIFIER_KIND:
        return _desktop().record(spec, verifier, base or {})
    """The MobileGym record ``v2/verify.verify`` scores: ``base`` (the explorer's record: task id, patches) with the
    spec's instruction, app and compiled verifier."""
    record = {k: v for k, v in (base or {}).items() if k not in ("verifier", "instruction", "synth", "params")}
    record.setdefault("task_id", f"v2.{spec.app}")
    record |= {
        "synth": {"apps": [spec.app], "difficulty": "L2"},
        "instruction": spec.instruction,
        "verifier": verifier,
    }
    try:
        check_record(record)
        check_scope(record, [spec.app])
    except InvalidRecord as e:
        raise SpecError(str(e)) from e
    return record


# ---- compiling --------------------------------------------------------------------------------------------------


def compile_spec(spec: Spec, start: Bundle, end: Bundle, during: Sequence[Bundle] = ()) -> dict:
    """The ``mobilegym-assert`` verifier for ``spec``: discovered values and row identities read from ``start``, a new
    row's unlisted fields from the explorer's ``end``, an owned row's user from ``spec.actor``; ``during``, the states
    between, keeps their values from passing as labels; a desktop pair's ``python-reward`` checks come from
    ``desktop_spec.compile``."""
    if start.family == "desktop":
        return _desktop().compile(spec, start, end)
    check_spec(spec, start, end, during)
    assertions, expected = [], []
    counted: dict[str, int] = {}
    for group in new_row_groups(spec):
        path = bench_path(group[0].source, group[0].path)
        counted[path] = counted.get(path, 0) + 1
        assertions += _new_row_assertions(group, start, end)
    for entry in spec.entries:
        if entry.entity == "new_row" or entry.cls == "forbidden":
            continue
        if entry.cls == "required" and entry.entity == "removed_row":
            assertions += _removed_assertions(entry, start, spec.actor)
        elif entry.cls == "required":
            assertions.append(_assertion(entry, start, spec.actor))
        expected += allowed_changes(entry, start, spec.actor)
        if entry.entity == "member" and entry.change == "added":
            path = bench_path(entry.source, entry.path)
            counted[path] = counted.get(path, 0) + 1
    expected += [f"{path}[+{n}]" for path, n in counted.items()]
    if not assertions:
        raise SpecError("a spec needs at least one required entry")
    return {"kind": "assert", "assertions": assertions, "expected_changes": list(dict.fromkeys(expected))}


def check_spec(spec: Spec, start: Bundle, end: Bundle, during: Sequence[Bundle] = ()) -> None:
    """Raise ``SpecError`` for a spec the compiler cannot turn into a check of exactly what it names."""
    if start.family == "desktop":
        return _desktop().check(spec, start, end)
    fields = _app_fields()
    for i, entry in enumerate(spec.entries):
        where = f"entry {i} ({entry.source}:{entry.path})"
        _check_entry(entry, spec, start, end, where)
        if entry.cls == "required" and entry.source == "apps":
            if browser_page_fields.reads_draft(fields, _field_steps(entry)):
                raise SpecError(f"{where}: a draft (state the UI writes while typing) is never required")
    _check_overlaps(spec, start)
    for i, entry in enumerate(spec.entries):
        if entry.cls == "forbidden" and (done := _done_at_end(entry, start, end, spec.actor)):
            raise SpecError(
                f"entry {i} ({entry.source}:{entry.path}): the explorer's end holds the change this entry forbids"
                f" ({done}), so the verifier would fail the explorer's own run: a change the explorer made is required,"
                " with the instruction asking for it, or incidental"
            )
    for group in new_row_groups(spec):
        if not any(e.cls == "required" for e in group):
            raise SpecError(f"{group[0].path}: a new row the spec allows is one it requires; name its required field")
    for group in new_row_groups(spec):
        # one new row per list: a second could share the first's anchor value and shadow its unset-field checks
        target = bench_path(group[0].source, group[0].path)
        if sum(bench_path(g[0].source, g[0].path) == target for g in new_row_groups(spec)) > 1:
            raise SpecError(f"{group[0].path}: a task adds at most one new row to a list")
        if any(e.entity == "member" and bench_path(e.source, e.path) == target for e in spec.entries):
            raise SpecError(f"{group[0].path}: a list takes a new row or members, not both")
        named = [e.field for e in group]
        if len(set(named)) != len(named):
            raise SpecError(f"{group[0].path}: a new row's field is listed once, not {named}")
        frozen_fields(group, start, end)
        _check_copied(group, anchor(group, start), start, end)
    stamped = [e.field for e in spec.entries if e.cls == "forbidden" and e.entity in ("row", "new_row")
               and e.field in BOOKKEEPING]  # fmt: skip
    if stamped:
        raise SpecError(f"{stamped} are stamped by the app itself and cannot be forbidden")
    _check_literals(spec, start, end, during)
    for group in new_row_groups(spec):
        _check_time(group, spec, start, end)


def _check_entry(entry: Entry, spec: Spec, start: Bundle, end: Bundle, where: str) -> None:
    if entry.source not in ("apps", "os"):
        raise SpecError(f"{where}: a MobileGym entry reads apps or os, not the desktop's {entry.source}")
    steps = _steps(entry.path, where)
    if entry.source == "apps" and _name(steps[0]) != spec.app:
        os_state = resolve(start.sources.get("os"), entry.path) is not None
        raise SpecError(
            f"{where}: an apps path starts at the task's app {spec.app!r}"
            + (f"; {entry.path} is os state, so its source is 'os'" if os_state else "")
        )
    if (where_map := _selected_in_map(entry, start, end)) is not None:
        raise SpecError(
            f"{where}: {where_map} is a map keyed by its rows' ids, which bench_env names by key: write the row's key"
            ' as a path step (posts.p0.likes, or posts["p.0"].likes), not a [field=value] selector'
        )
    # only what the instruction asks for names a record; another entry's selector is a state location
    if entry.entity == "field" and entry.cls == "required" and any(isinstance(s, tuple) for s in steps):
        raise SpecError(f"{where}: a field path selects no row; name a row by a row entry and its natural key")
    if entry.entity in ("row", "new_row") and not entry.field:
        raise SpecError(f"{where}: a {entry.entity} entry names its field")
    if entry.entity in ("row", "removed_row"):
        _check_key(entry, start, spec.actor, where)
    if entry.entity == "removed_row":
        # an incidental removal could only be allowed whole, which would also allow any edit to the row it keeps
        if entry.field or entry.value is not None or entry.cls != "required":
            raise SpecError(f"{where}: a removed row is required, with no field and no value")
        _check_removed(entry, start, end, spec.actor)
        return
    if entry.cls == "incidental" and entry.entity == "field" and _container_both(entry, start, end):
        raise SpecError(f"{where}: an incidental field is a leaf or a subtree added or removed whole, not a container")
    if entry.value is not None and entry.value.discovered is not None:
        value_of(entry, start)  # every class: visibility reads each discovered value from the start
    if entry.cls != "required":
        return
    if entry.value is None:
        member = (
            f": a member is the value, {{'target': {entry.field!r}}}, with no field, and its text binds 'to': 'value'"
            if entry.entity == "member" and entry.field
            else ""
        )
        raise SpecError(f"{where}: a required entry states its value{member}")
    value = value_of(entry, start)
    if entry.match == "normalized":
        raise SpecError(f"{where}: normalized is refused: mobilegym-assert has no case-insensitive match")
    if entry.match == "any_of" and (len(entry.options) < 2 or not any(same(value, o) for o in entry.options)):
        raise SpecError(f"{where}: any_of lists at least two options, the value among them")
    if entry.match == "any_of" and not all(displays(o) for o in entry.options):
        raise SpecError(f"{where}: any_of options are texts or numbers the instruction can state")
    if entry.match == "any_of" and (entry.value.discovered or entry.entity == "member"):
        raise SpecError(f"{where}: a discovered value or a member matches exactly")
    if entry.value.discovered and not displays(value):
        raise SpecError(f"{where}: a discovered value is a text or a number someone can read on screen")
    if len(admitted(entry, start)) > MAX_ANY_OF:
        raise SpecError(f"{where}: more than {MAX_ANY_OF} admitted values")
    leaf = entry.field if entry.entity in ("row", "new_row") else _name(steps[-1])
    shown = [v for v in admitted(entry, start) if isinstance(v, str) and _RELATIVE_TIME.fullmatch(v)]
    if shown and _TIME_FIELD.search(str(leaf)):
        raise SpecError(
            f"{where}: {shown} is a time shown relative to now, which the app derives from its stamp and which changes"
            " as time passes, so no task requires it: leave the time out of the instruction, since the app stamps a"
            " new row itself"
        )


def counterparty_fields(source: str, steps: Sequence) -> frozenset[str]:
    """The owner-named fields that hold the other party on the list at ``source``/``steps``."""
    return COUNTERPARTY_FIELDS.get((source, tuple(steps)), frozenset())


def owner_fields(entry: Entry) -> tuple[str, ...]:
    """``OWNER_FIELDS`` less the counterparty fields ``entry``'s list keys its rows by."""
    try:
        other = counterparty_fields(entry.source, path_steps(entry.path))
    except ValueError:
        return OWNER_FIELDS
    return tuple(f for f in OWNER_FIELDS if f not in other)


def _done_at_end(entry: Entry, start: Bundle, end: Bundle, actor: dict) -> str | None:
    """The change a forbidden field, row field or member names, when the explorer's end holds it."""
    if entry.entity == "member" and entry.value is not None:
        value = value_of(entry, start)
        held = [_has(resolve(b.sources.get(entry.source), entry.path), value) for b in (start, end)]
        return None if held[0] == held[1] else f"{value!r} {'removed' if held[0] else 'added'}"
    if entry.entity == "field":
        before, after = (resolve(b.sources.get(entry.source), entry.path) for b in (start, end))
    elif entry.entity == "row":
        row, _ = row_of(entry, start, actor)
        rows = resolve(end.sources.get(entry.source), entry.path)
        kept = (
            [r for r in rows if isinstance(r, dict) and identity(r) == identity(row)] if isinstance(rows, list) else []
        )
        if identity(row) is None or not kept:
            return None
        before, after = row.get(entry.field), kept[0].get(entry.field)
    else:
        return None
    return None if _canonical(before) == _canonical(after) else f"{before!r} -> {after!r}"


def _has(values: Any, value: Any) -> bool:
    return isinstance(values, list) and any(same(v, value) for v in values)


def _check_key(entry: Entry, start: Bundle, actor: dict, where: str) -> None:
    generated = [k for k in entry.key if _generated(k.rsplit(".", 1)[-1]) or k in owner_fields(entry)]
    if generated:
        raise SpecError(f"{where}: a row's key is its natural key, not the generated or owner fields {generated}")
    row_of(entry, start, actor)


def row_match(entry: Entry, start: Bundle, actor: dict) -> dict:
    """What selects a row: its natural key and the acting user's value of each owner field the list's rows hold."""
    rows = [r for r in table(resolve(start.sources.get(entry.source), entry.path)) or [] if isinstance(r, dict)]
    held = [f for f in owner_fields(entry) if any(f in r for r in rows)]
    missing = [f for f in held if f not in actor]
    if missing:
        raise SpecError(
            f"{entry.source}:{entry.path}: owned rows ({missing}) need the acting user, which the run did not give"
        )
    return {**entry.key, **{f: actor[f] for f in held}}


def _check_overlaps(spec: Spec, start: Bundle) -> None:
    scopes = [(e, entry_scope(e, start, spec.actor)) for e in spec.entries]
    for (a, sa), (b, sb) in itertools.combinations(scopes, 2):
        listed = {a.entity, b.entity} <= {"new_row", "member"} and sa == sb
        if not listed and (under(sa, sb) or under(sb, sa)):
            raise SpecError(f"entries {a.source}:{a.path} and {b.source}:{b.path} overlap; list each field once")


def _check_literals(spec: Spec, start: Bundle, end: Bundle, during: Sequence[Bundle]) -> None:
    literals = instruction_literals(spec.instruction)
    said = {_norm(t) for t in literals}
    labels = set(label_texts(spec, start, end, during))
    for b in spec.literals:
        if b.text in labels:
            continue
        if _norm(b.text) not in said and not holds(spec.instruction, b.text):
            raise SpecError(f"literal {b.text!r} is not a quoted text or number of the instruction")
        if not 0 <= b.entry < len(spec.entries):
            raise SpecError(f"literal {b.text!r} binds entry {b.entry}, which the spec lacks")
        if b.to == "label":
            raise SpecError(f"label {b.text!r} {_not_label(b.text, spec, start, end, during)}")
        if not _states(b, spec.entries[b.entry], start):
            shown = _shown(b, spec.entries[b.entry], start)
            raise SpecError(f"literal {b.text!r} does not state the {b.to} of entry {b.entry} (shown as {shown})")
    bound = {_norm(t) for t in [*(b.text for b in spec.literals), *labels, *_from_values(spec, start)]}
    unbound = [t for t in literals if _norm(t) not in bound]
    if unbound:
        why = "; ".join(f"{t!r} {_not_label(t, spec, start, end, during)}" for t in unbound)
        raise SpecError(f"the instruction's literals {unbound} are bound to no entry, and none is a label: {why}")
    _check_destinations(spec, labels)
    words = {_norm(w) for w in _WORD.findall(spec.instruction)}
    for index, entry in enumerate(spec.entries):
        if entry.cls != "required":
            continue
        bound = [b for b in spec.literals if b.entry == index and b.text not in labels]
        # a key bound on another entry of the same row names this one too
        keyed = [
            b
            for b in spec.literals
            if b.to == "key" and b.text not in labels and _same_row(spec.entries[b.entry], entry)
        ]
        if entry.entity in ("row", "removed_row") and not any(b.to == "key" for b in [*bound, *keyed]):
            raise SpecError(f"required entry {index} names a row the instruction never names by its key")
        if entry.entity in ("row", "removed_row"):
            keys = [b for b in [*bound, *keyed] if b.to == "key"]
            if unstated := _unstated_key(entry, keys):
                raise SpecError(
                    f"required entry {index} selects a row by key fields {unstated} the instruction never states"
                )
            if (named := _named_rows(entry, keys, start, spec.actor)) != 1:
                raise SpecError(
                    f"required entry {index}: the instruction's key texts name {named} rows of the list, not 1"
                )
        if entry.value is None or (entry.match != "any_of" and not _stated(entry, start)):
            continue
        said = {_norm(b.text) for b in bound if b.to == "value"}
        for value in admitted(entry, start):
            word = entry.entity == "field" and _norm(str(value)) in words
            if not word and not said & {_norm(d) for d in displays(value)}:
                raise SpecError(f"required entry {index} admits {value!r}, which the instruction never states")


def _same_row(a: Entry, b: Entry) -> bool:
    return a.entity == b.entity == "row" and (a.source, a.path, a.key) == (b.source, b.path, b.key)


# "from" and at most a few words before a value, marked \0
_FROM = re.compile(r"(?:\bfrom|从|由)[^\d\0]{0,12}\0(?!\d)", re.IGNORECASE)


def _said_from(text: str, instruction: str) -> bool:
    """Whether ``instruction`` says ``text`` once, right after a "from" word, read in NFKC as the literals are (a
    fullwidth ２ is a 2); a second mention may be a target."""
    marked, count = re.subn(rf"(?<!\d){re.escape(_norm(text))}(?!\d)", "\0", _norm(instruction))
    return count == 1 and _FROM.search(marked) is not None


def _from_values(spec: Spec, start: Bundle) -> list[str]:
    """The start values of the fields the spec requires to change, as the instruction says them once, after "from" (从,
    由), which need no binding ("from level 2 to level 3"): the verifier checks only the target."""
    out = []
    for e in spec.entries:
        if e.cls != "required" or e.value is None or e.entity not in ("field", "row"):
            continue
        before = (
            row_of(e, start, spec.actor)[0].get(e.field)
            if e.entity == "row"
            else resolve(start.sources.get(e.source), e.path)
        )
        if not any(same(before, v) for v in admitted(e, start)):
            out += [d for d in displays(before) if _said_from(d, spec.instruction)]
    return out


def _check_destinations(spec: Spec, labels: list[str]) -> None:
    """Refuse required changes inside two or more rows their paths select by id unless the instruction names each by a
    key binding; one such row may go unnamed, as a DM's conversation whose name lives in another table."""
    selected: dict[str, list[int]] = {}
    for i, e in enumerate(spec.entries):
        if e.cls == "required" and e.entity in ("new_row", "member") and "]" in e.path:
            selected.setdefault(e.path[: e.path.rfind("]") + 1], []).append(i)
    if len(selected) < 2:
        return
    keyed = {b.entry for b in spec.literals if b.to == "key" and b.text not in labels}
    unnamed = [row for row, entries in selected.items() if not keyed & set(entries)]
    if unnamed:
        raise SpecError(
            f"required changes go inside {len(selected)} selected rows, and the instruction never names {unnamed}:"
            " bind the text that names each 'to': 'key' on its entry"
        )


def _unstated_key(entry: Entry, bindings: list[Binding]) -> list[str]:
    """The key fields no key binding states: each field by its own value's display, or hour and minute by ``H:MM``."""
    said = {_norm(b.text) for b in bindings}
    stated = {k for k, v in entry.key.items() if said & {_norm(d) for d in displays(v)}}
    clock = {_norm(d) for d in key_displays(entry)} - {_norm(d) for v in entry.key.values() for d in displays(v)}
    if said & clock:
        stated |= {"hour", "minute"}
    return sorted(k for k in entry.key if k not in stated)


def _named_rows(entry: Entry, bindings: list[Binding], start: Bundle, actor: dict) -> int:
    """How many of the acting user's rows show every key text, read as each row's own key fields show (``H:MM`` too)."""
    owned = {k: v for k, v in row_match(entry, start, actor).items() if k in owner_fields(entry)}
    rows = resolve(start.sources.get(entry.source), entry.path)
    said = {_norm(b.text) for b in bindings}
    named = 0
    for row in table(rows) or []:
        if not isinstance(row, dict) or any(row.get(k) != v for k, v in owned.items()):
            continue
        own = entry.model_copy(update={"key": {k: key_field(row, k) for k in entry.key}})
        named += said <= {_norm(d) for k in entry.key for d in displays(key_field(row, k))} | {
            _norm(d) for d in key_displays(own)
        }
    return named


def label_texts(spec: Spec, start: Bundle, end: Bundle, during: Sequence[Bundle] = ()) -> list[str]:
    """The instruction's texts that name what the user sees on screen, never a value of the app's state: a ``label``
    binding, a value or key binding that states nothing of its entry, and a quoted text no binding names.

    A label is a reference, not an asserted value, so it must be no value any state of the try (start, ``during``, end)
    or an entry holds and no bare number; ``visibility`` requires it on a screen of the try."""
    if start.family == "desktop":  # desktop_spec owns its literal rule, and a desktop trace saves no frame text
        return []
    held = {_norm(d) for e in spec.entries for v in _entry_values(e) for d in displays(v)}
    for state in (start, *during, end):
        held |= _state_texts(state)
    bound = {_norm(b.text) for b in spec.literals}
    found = []
    for b in spec.literals:
        if b.to == "label" or (0 <= b.entry < len(spec.entries) and not _states(b, spec.entries[b.entry], start)):
            found.append(b.text)
    found += [t for t in instruction_literals(spec.instruction) if _norm(t) not in bound]
    return [t for t in dict.fromkeys(found)
            if holds(spec.instruction, t) and _norm(t) not in held and not NUMBER.fullmatch(t.strip())]  # fmt: skip


def _not_label(text: str, spec: Spec, start: Bundle, end: Bundle, during: Sequence[Bundle]) -> str:
    """Why ``label_texts`` refuses ``text``, and what binding the author can write instead."""
    if not holds(spec.instruction, text):
        return "is not a quoted text or whole word of the instruction"
    if NUMBER.fullmatch(text.strip()):
        return "is a number, never a label: bind it to the entry whose value or key it states"
    for i, e in enumerate(spec.entries):
        if _norm(text) in {_norm(d) for v in _entry_values(e) for d in displays(v)}:
            return f"is a value of entry {i}: bind it to that entry"
    held = next(
        (where for state in (start, *during, end) if (where := _held_at(text, state, spec.app)) is not None),
        "the try's state",
    )
    return (
        f"is held in the app's state at {held}, so it is no label: bind it 'to': 'key' on the entry that selects that"
        " row, or 'to': 'value' on the entry it sets; when it only names where to go on screen (an app, a tab, a"
        " menu), write it unquoted"
    )


def _held_at(text: str, state: Bundle, app: str) -> str | None:
    """The first ``<source>:<path>`` whose scalar shows ``text`` as an instruction would, ``app``'s own state first, None
    when none does."""
    want = _norm(text)

    def walk(value: Any, path: str) -> str | None:
        if isinstance(value, dict):
            items = value.items()
        elif isinstance(value, list):
            items = ((f"[{i}]", v) for i, v in enumerate(value))
        else:
            return path if want in {_norm(d) for d in displays(value)} else None
        for k, v in items:
            step = k if k.startswith("[") else f".{k}" if path[-1] != ":" else k
            if (found := walk(v, path + step)) is not None:
                return found
        return None

    apps = state.sources.get("apps") if isinstance(state.sources.get("apps"), dict) else {}
    roots = [(f"apps:{app}", apps.get(app)), ("os:", state.sources.get("os"))]
    roots += [(f"apps:{name}", value) for name, value in apps.items() if name != app]
    return next((w for src, root in roots if root is not None and (w := walk(root, src)) is not None), None)


def _states(binding: Binding, entry: Entry, start: Bundle) -> bool:
    return binding.to != "label" and _norm(binding.text) in {_norm(d) for d in _shown(binding, entry, start)}


def _shown(binding: Binding, entry: Entry, start: Bundle) -> list[str]:
    if binding.to == "key":
        # a path's selected row is named only where the instruction asks for the change inside it
        scoped = entry.cls == "required" and entry.entity in ("new_row", "member")
        return key_displays(entry) or (_selected_displays(entry, start) if scoped else [])
    return [d for v in _bindable(entry, start) for d in displays(v)]


def _selected_displays(entry: Entry, start: Bundle) -> list[str]:
    """How the row the entry's path selects by its id reads to a user: each readable field (one level of nesting deep,
    as a chat's ``user.name``) that no other row of its list shows, so a text naming it names that row alone."""
    steps = path_steps(entry.path)
    if sum(isinstance(s, tuple) for s in steps) != 1:
        return []
    current, rows, hits = start.sources.get(entry.source), None, []
    for step in steps:
        if isinstance(step, tuple):
            field, key, value = step
            rows = table(current.get(field)) if isinstance(current, dict) else None
            hits = [r for r in rows or [] if isinstance(r, dict) and str(r.get(key)) == value]
            current = hits[0] if len(hits) == 1 else None
        else:
            current = current.get(step) if isinstance(current, dict) else None
    if len(hits) != 1:
        return []

    def readable(row: dict) -> dict[str, str]:
        out = {}
        for k, v in row.items():
            for name, x in [(f"{k}.{n}", y) for n, y in v.items()] if isinstance(v, dict) else [(k, v)]:
                leaf = name.rsplit(".", 1)[-1]
                if (
                    isinstance(x, (str, int))
                    and not isinstance(x, bool)
                    and not (_generated(leaf) or _LOOK.search(leaf))
                ):
                    out[name] = _norm(str(x))
        return out

    own = readable(hits[0])
    others = [readable(r) for r in rows if isinstance(r, dict) and r is not hits[0]]
    return [v for k, v in own.items() if v and not any(o.get(k) == v for o in others)]


def _entry_values(entry: Entry) -> list[Any]:
    target = entry.value.target if entry.value is not None else None
    return [target, *entry.options, *entry.key.values()]


def _state_texts(start: Bundle) -> set[str]:
    """Every scalar of the state, as an instruction would show it."""
    found: set[str] = set()

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            for v in value.values():
                walk(v)
        elif isinstance(value, list):
            for v in value:
                walk(v)
        else:
            found.update(_norm(d) for d in displays(value))

    walk([start.sources.get("apps"), start.sources.get("os")])
    return found


def instruction_literals(instruction: str) -> list[str]:
    """The quoted spans and numbers in ``instruction``, each of which must state a target or a value shown on screen."""
    quoted = [next(g for g in m.groups() if g) for m in _QUOTED.finditer(instruction)]
    rest = _QUOTED.sub(" ", instruction)
    return list(dict.fromkeys(quoted + numbers(rest)))


def displays(value: Any) -> list[str]:
    """How a value reads in an instruction: itself, and a path's file name."""
    if isinstance(value, bool) or value is None or isinstance(value, (dict, list)):
        return []
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    text = str(value)
    return [text, text.rsplit("/", 1)[-1]] if "/" in text else [text]


def key_displays(entry: Entry) -> list[str]:
    """How a row's key reads: each key value, and ``H:MM`` for an hour and minute."""
    out = [d for v in entry.key.values() for d in displays(v)]
    hour, minute = entry.key.get("hour"), entry.key.get("minute")
    if isinstance(hour, int) and isinstance(minute, int) and not isinstance(hour, bool):
        out += [f"{hour}:{minute:02d}", f"{hour:02d}:{minute:02d}"]
    return out


def discovered_texts(
    spec: Spec, start: Bundle, end: Bundle, during: Sequence[Bundle] = ()
) -> list[tuple[list[str], str | None]]:
    """What the visibility rule must find on screen, each as the texts any one of which shows it and the app whose
    screen must show it (None for any): a literal bound to a key, a label, a quoted id (``quoted_ids``), and each
    discovered value itself, read from the start state on its own app's screen."""
    labels = label_texts(spec, start, end, during)
    texts = [([b.text], None) for b in spec.literals if b.to == "key" and b.text not in labels]
    texts += [([t], None) for t in labels]
    texts += [([t], None) for t in quoted_ids(spec, start, end)]
    for e in spec.entries:
        if e.value is not None and e.value.discovered is not None:
            value = value_of(e, start)  # first, so a malformed or missing source raises SpecError
            source, _, path = e.value.discovered.partition(":")
            app = path_steps(path)[0] if source == "apps" else None
            texts.append((displays(value), app[0] if isinstance(app, tuple) else app))
    return [t for i, t in enumerate(texts) if t not in texts[:i]]


# a list of ids by its name (X's likedPostIds, followingIds)
_ID_LIST = re.compile(r"(?:Ids|_ids|IDs)$")


def quoted_ids(spec: Spec, start: Bundle, end: Bundle) -> list[str]:
    """The instruction's quoted texts that are an identity in the start or end state, a row's id (``BENCH_ID_FIELDS`` or
    a generated field) or a member of a list of ids, unless bound as the value of an entry that is no identity (a font
    level "3" beside a contact id 3); a user sees one only where the screen shows it."""
    ids: set[str] = set()

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                if isinstance(v, (str, int)) and not isinstance(v, bool) and (k in BENCH_ID_FIELDS or _generated(k)):
                    ids.update(_norm(d) for d in displays(v))
                elif isinstance(v, list) and _ID_LIST.search(k):
                    ids.update(_norm(d) for x in v if isinstance(x, (str, int)) for d in displays(x))
                walk(v)
        elif isinstance(value, list):
            for v in value:
                walk(v)

    for bundle in (start, end):
        walk([bundle.sources.get("apps"), bundle.sources.get("os")])
    bound = [(_norm(b.text), _identity_entry(spec.entries[b.entry])) for b in spec.literals
             if b.to == "value" and 0 <= b.entry < len(spec.entries)]  # fmt: skip
    # a text an identity entry holds stays checked however else it is bound (the plain-word route included)
    held = {_norm(d) for e in spec.entries if e.value is not None and _identity_entry(e)
            for v in _bindable(e, start) for d in displays(v)}  # fmt: skip
    plain = {t for t, identity in bound if not identity} - {t for t, identity in bound if identity} - held
    # NFKC reads a fullwidth ＂ as "
    quoted = [
        next(g for g in m.groups() if g) for m in _QUOTED.finditer(unicodedata.normalize("NFKC", spec.instruction))
    ]
    return [t for t in dict.fromkeys(quoted) if _norm(t) in ids and _norm(t) not in plain]


def _identity_entry(entry: Entry) -> bool:
    """Whether the entry's field holds an identity: an id, a reference, or a list of ids."""
    try:
        leaf = entry.field if entry.entity in ("row", "new_row") else _name(path_steps(entry.path)[-1])
    except ValueError:
        return False
    return isinstance(leaf, str) and (leaf in BENCH_ID_FIELDS or _generated(leaf) or bool(_ID_LIST.search(leaf)))


def admitted(entry: Entry, start: Bundle) -> list[Any]:
    """The values a required entry's match accepts."""
    value = value_of(entry, start)
    return list(entry.options) if entry.match == "any_of" else [value]


def value_of(entry: Entry, start: Bundle) -> Any:
    value = entry.value
    if value is None:
        return None
    if value.discovered is None:
        return value.target
    if value.target is not None:
        raise SpecError(f"{entry.path}: a value is a target or discovered, not both")
    source, _, path = value.discovered.partition(":")
    if source not in ("apps", "os") or not path:
        raise SpecError(f"discovered source {value.discovered!r} is not <apps|os>:<path>")
    try:
        found = resolve(start.sources.get(source), path)
    except ValueError as e:
        raise SpecError(f"discovered source {value.discovered!r}: {e}") from e
    if found is None:
        raise SpecError(
            f"discovered source {value.discovered!r} holds nothing in the start state: a discovered value is read from"
            " a path the start holds; a value the episode itself writes, such as a field of a row it adds, is a"
            " {'target': ...} or is left out"
        )
    return found


def row_of(entry: Entry, start: Bundle, actor: dict) -> tuple[dict, list]:
    rows = table(resolve(start.sources.get(entry.source), entry.path))
    if rows is None:
        raise SpecError(
            f"{entry.source}:{entry.path} is not a list of rows, or a map keyed by their ids, at the start"
        )
    if not entry.key:
        raise SpecError(f"{entry.source}:{entry.path}: a row entry selects its row by a natural key")
    match = row_match(entry, start, actor)
    hits = [r for r in rows if isinstance(r, dict) and all(key_field(r, k) == v for k, v in match.items())]
    if len(hits) != 1:
        hint = ""
        if not hits:
            fields = sorted({k for r in rows if isinstance(r, dict) for k in _key_fields(r, owner_fields(entry))})
            hint = f"; its rows' readable fields are {fields}, and a row the episode adds is a new_row entry"
        raise SpecError(f"{entry.source}:{entry.path}: {match} selects {len(hits)} rows at the start, not 1{hint}")
    return hits[0], rows


def _check_removed(entry: Entry, start: Bundle, end: Bundle, actor: dict) -> None:
    """A removed row has an identity bench_env names it by, and the explorer's end no longer holds it."""
    row, rows = row_of(entry, start, actor)
    field = _id_field(rows)
    if not field or field not in row or not _SELECTOR_VALUE.fullmatch(str(row[field])):
        raise SpecError(f"{entry.source}:{entry.path}: a removed row needs the identity bench_env names rows by")
    after = table(resolve(end.sources.get(entry.source), entry.path))
    if after is None or identity(row) in identities(after):
        raise SpecError(f"{entry.source}:{entry.path}: the explorer's end still holds the row {entry.key} names")
    if _reset_stamped(str(row[field]), start):
        raise SpecError(
            f"{entry.source}:{entry.path}: the row's {field} {row[field]!r} carries the reset's clock, so another reset "
            "names it differently and its absence there would read as the removal"
        )


def _reset_stamped(value: str, start: Bundle) -> bool:
    """Whether ``value`` holds a millisecond or second clock reading from the hour before the start was captured."""
    now = _clock(start).get("timestamp")
    if not isinstance(now, (int, float)) or isinstance(now, bool):
        return False
    return any(now - RESET_SLACK_MS <= t <= now + CLOCK_SLACK_MS for t in _readings(value))


def _clock_reading(value: str, start: Bundle, end: Bundle) -> bool:
    """Whether ``value`` holds a millisecond or second clock reading taken during the episode."""
    first, last = (_clock(b).get("timestamp") for b in (start, end))
    if not all(isinstance(t, (int, float)) and not isinstance(t, bool) for t in (first, last)):
        return False
    return any(first - CLOCK_SLACK_MS <= t <= last + CLOCK_SLACK_MS for t in _readings(value))


def _readings(value: str) -> list[int]:
    readings = [int(d) for d in re.findall(r"(?<!\d)\d{13}(?!\d)", value)]
    return readings + [int(d) * 1000 for d in re.findall(r"(?<!\d)\d{10}(?!\d)", value)]


def new_row_groups(spec: Spec) -> list[list[Entry]]:
    groups: dict[tuple, list[Entry]] = {}
    for e in spec.entries:
        if e.entity == "new_row":
            groups.setdefault((bench_path(e.source, e.path), e.row), []).append(e)
    return list(groups.values())


def group_of(spec: Spec, entry: Entry) -> list[Entry]:
    return next(g for g in new_row_groups(spec) if entry in g)


def new_rows_in(group: list[Entry], start: Bundle, rows: Any) -> list[dict]:
    """The rows of ``rows`` (a list, or a map keyed by their ids) absent at the start whose required fields hold
    admitted values."""
    rows = table(rows)
    if rows is None:
        return []
    before = identities(resolve(start.sources.get(group[0].source), group[0].path))
    required = [e for e in group if e.cls == "required"]
    return [
        r
        for r in rows
        if isinstance(r, dict)
        and identity(r) not in before
        and all(e.field in r and any(same(r[e.field], v) for v in admitted(e, start)) for e in required)
    ]


def explorer_new_row(group: list[Entry], start: Bundle, end: Bundle) -> dict:
    rows = resolve(end.sources.get(group[0].source), group[0].path)
    if isinstance(rows, dict) and table(rows) is None:
        raise SpecError(
            f"{group[0].path}: a map whose values are not rows keyed by their own ids, so a new row in it cannot be"
            " checked and no task can require it"
        )
    found = new_rows_in(group, start, rows)
    if len(found) != 1:
        raise SpecError(
            f"{group[0].path}: the explorer's end holds {len(found)} new rows matching row {group[0].row!r}"
        )
    return found[0]


def frozen_fields(group: list[Entry], start: Bundle, end: Bundle) -> dict:
    """A new row's ``pinned`` or forbidden fields no entry allows and the app does not fill in itself, at the explorer's
    values."""
    row = explorer_new_row(group, start, end)
    unknown = [e.field for e in group if e.field not in row and e.field not in row_fields(group)]
    if unknown:
        raise SpecError(f"{group[0].path}: {unknown} are not fields of this list's rows")
    # a copied field listed incidental stays pinned with its item (a liked song's stated artist)
    copied = _copied_fields(row, start)
    listed = {e.field for e in group if e.cls == "required" or (e.cls == "incidental" and e.field not in copied)}
    stamped = stamped_fields(group, start, end)
    declared = row_fields(group)
    held = _state_texts(start)
    # a reference is the app's own new one only when the start lacks it and it carries the episode's clock: one the
    # start lacks may point into static data (an X reply's threadId), and one it holds names an existing row
    minted = {k for k, v in row.items() if _reference(k) and _clock_reading(str(v), start, end)
              and not {_norm(d) for d in displays(v)} & held}  # fmt: skip
    forbidden = {e.field for e in group if e.cls == "forbidden"}
    return {k: v for k, v in row.items() if k not in listed and k not in stamped
            and (k in copied or (k not in BOOKKEEPING
                                 and (k in forbidden or (k not in minted and pinned(k, declared.get(k), v)))))}  # fmt: skip


def _check_copied(group: list[Entry], first: Entry, start: Bundle, end: Bundle) -> None:
    """Refuse a second required field the new row copies from the item it refers to: the copies stay pinned with the
    item, so requiring one apart only asks the judge about a part it reads as the whole (a liked song's artist)."""
    row = explorer_new_row(group, start, end)
    copied = _copied_fields(row, start)
    # an incidental copy is pinned at the explorer's value, so a different value stated for it would not be checked
    if wrong := [e.field for e in group if e.cls == "incidental" and e.field in copied and e.value is not None
                 and admitted(e, start) != [row[e.field]]]:  # fmt: skip
        raise SpecError(
            f"{group[0].path}: {wrong} are copied from the item the new row refers to, which holds"
            f" {[row[f] for f in wrong]}: an incidental copy states exactly that value, or none"
        )
    required = [e for e in group if e.cls == "required" and e.field in copied]
    kept = first if first in required else required[0] if required else None
    if extra := [e.field for e in required if e is not kept]:
        raise SpecError(
            f"{group[0].path}: {extra} are copied from the item the new row refers to and stay pinned with it, so the"
            f" row requires that item once, by {kept.field!r}: make {extra} incidental, with their text bound there,"
            " or leave them out"
        )


def _copied_fields(row: dict, start: Bundle) -> set[str]:
    """The fields a new row copies from the existing item it refers to (a liked song from its track: id, title, artist),
    which name which item it is; empty when the row's id is the app's own new one."""
    field = next((f for f in BENCH_ID_FIELDS if f in row), None)
    if field is None or not isinstance(row[field], (str, int)) or isinstance(row[field], bool):
        return set()
    found: set[str] = set()

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            if str(value.get(field)) == str(row[field]):
                shared = {k for k, v in value.items() if k in row and same(row[k], v)}
                if shared - {field}:
                    found.update(shared)
            for v in value.values():
                walk(v)
        elif isinstance(value, list):
            for v in value:
                walk(v)

    walk([start.sources.get("apps"), start.sources.get("os")])
    return found


def _check_time(group: list[Entry], spec: Spec, start: Bundle, end: Bundle) -> None:
    """Refuse a new row whose time the instruction says in words while no required entry checks a time field, since
    the row's unstated fields are free and the verifier would accept any time."""
    # bound texts are scanned too: a quoted "tomorrow" may be the date, so a time-named title is refused, never trusted
    said = list(dict.fromkeys(m.group(0) for m in TIME_WORDS.finditer(spec.instruction)))
    if not said:
        return
    target = _stamp_target(group, end)
    fields = sorted(f for f in {*row_fields(group), *explorer_new_row(group, start, end)}
                    if _TIME_FIELD.search(f) and f not in BOOKKEEPING and not declared_stamps(target, f))  # fmt: skip
    if fields and not any(e.cls == "required" and e.field in fields for e in group):
        raise SpecError(
            f"{group[0].path}: the instruction says when ({said}) but no required entry checks the new row's time"
            f" {fields}, so any time would pass: add a required entry on the time field whose value the instruction"
            " states as the app stores it, or leave the time out of the instruction"
        )


def pinned(field: str, declared: Any, value: Any = None) -> bool:
    """Whether a new row's unstated field makes it another action when it differs: whom or what the row points at or
    belongs to, which kind of row it is, which list or state it lives in, or a list of what it holds; any other
    unstated field is the app's default."""
    return (
        _reference(field)
        or field in KIND_FIELDS
        or bool(_LIFECYCLE.fullmatch(field))
        or (isinstance(declared, str) and bool(_ENUM.fullmatch(declared)))
        or isinstance(declared, list)
        or (isinstance(declared, str) and declared.endswith("[]"))
        or isinstance(value, list)
    )


def stamped_fields(group: list[Entry], start: Bundle, end: Bundle) -> dict[str, bool]:
    """The explorer's new row's fields no entry names that hold this episode's clock as ``CLOCK_STAMPS`` declares, each
    with whether the app sets it by a later edit, so its presence is still checked (Notes ``trashedAt``).

    An edited stamp stays pinned when no required value tells the new row apart, since its presence could not be read.
    """
    row = explorer_new_row(group, start, end)
    named = {e.field for e in group}
    target = _stamp_target(group, end)
    found = {}
    for field, value in row.items():
        hits = [
            stamp
            for stamp in declared_stamps(target, field)
            if field not in named
            and all(row.get(k) == v for k, v in stamp.when)
            and clock_stamp(value, start, end, stamp)
        ]
        if hits:
            found[field] = all(stamp.edit for stamp in hits)
    if any(found.values()):
        try:
            anchor(group, start)
        except SpecError:
            found = {k: edit for k, edit in found.items() if not edit}
    return found


def declared_stamps(target: str, field: str) -> list[clock_audit.ClockStamp]:
    """How ``CLOCK_STAMPS`` declares the app writes ``field`` of rows of the list at bench path ``target``."""
    return [
        stamp
        for (path, name), stamps in CLOCK_STAMPS.items()
        if name == field and _stamp_path(path).fullmatch(target)
        for stamp in stamps
    ]


def _stamp_target(group: list[Entry], end: Bundle) -> str:
    """The bench path ``declared_stamps`` reads a new row's stamps at: its list's, or a row of its id-keyed map's."""
    target = bench_path(group[0].source, group[0].path)
    return f"{target}.row" if keyed_map(end.sources.get(group[0].source), group[0].path) else target


@functools.cache
def _stamp_path(path: str) -> re.Pattern:
    """A declared list path as a pattern over bench paths: ``[]`` matches any row selector, ``{}`` any map key."""
    return re.compile(re.escape(path).replace(r"\[\]", r"\[[^\]]*\]").replace(r"\{\}", r"\.[^.\[]+"))


def clock_stamp(value: Any, start: Bundle, end: Bundle, stamp: clock_audit.ClockStamp) -> bool:
    """Whether ``value``, written as ``stamp`` says, is the clock read during the episode; ``frozen_fields`` asks only
    for a field ``CLOCK_STAMPS`` declares, since a user-set time (a Notes reminder) can fall in the same window.

    Local-time formats are read in the phone's zone, from ``os.time``'s local ``formatted`` beside its ``timestamp``.
    """
    first, last = (_clock(b).get("timestamp") for b in (start, end))
    if isinstance(value, bool) or not all(
        isinstance(t, (int, float)) and not isinstance(t, bool) for t in (first, last)
    ):
        return False
    lo, hi = int(first) - CLOCK_SLACK_MS, int(last) + CLOCK_SLACK_MS
    return _reads(value, stamp, lo, hi, _zone_offset(_clock(end)) if isinstance(value, str) else None)


def _clock(b: Bundle) -> dict:
    return ((b.sources.get("os") or {}).get("time")) or {}


def _zone_offset(clock: dict) -> timedelta | None:
    """The phone's UTC offset: its local ``HH:MM`` against the UTC minute of the same reading, to the quarter hour."""
    hm, ts = clock.get("formatted"), clock.get("timestamp")
    if not (isinstance(hm, str) and re.fullmatch(r"\d{1,2}:\d{2}", hm) and isinstance(ts, (int, float))):
        return None
    h, m = map(int, hm.split(":"))
    minutes = (h * 60 + m - int(ts) // 60_000) % 1440
    minutes = minutes - 1440 if minutes > 840 else minutes
    return timedelta(minutes=round(minutes / 15) * 15)


def _reads(value: Any, stamp: clock_audit.ClockStamp, lo: int, hi: int, offset: timedelta | None) -> bool:
    fmt = stamp.format
    if fmt in ("ms", "s", "elapsed"):
        if not isinstance(value, (int, float)):
            return False
        if fmt == "elapsed":
            return 0 <= value <= hi - lo
        return lo <= value * (1000 if fmt == "s" else 1) <= hi
    if not isinstance(value, str):
        return False
    if fmt == "id":
        return _reads_id(value, stamp.pattern, lo, hi)
    if fmt == "iso":
        try:
            moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return False
        if moment.tzinfo is None:
            if offset is None:
                return False
            moment = moment.replace(tzinfo=timezone(offset))
        return lo <= moment.timestamp() * 1000 <= hi
    if offset is None or fmt not in ("date", "time"):
        return False
    pattern = "%Y-%m-%d" if fmt == "date" else "%H:%M"
    zone, step = timezone(offset), 60_000
    return any(datetime.fromtimestamp(t / 1000, zone).strftime(pattern) == value for t in [*range(lo, hi, step), hi])


def _reads_id(value: str, pattern: str | None, lo: int, hi: int) -> bool:
    """Whether the id, matched whole by its producer's ``pattern``, carries the clock in its one named group."""
    match = re.fullmatch(pattern, value) if pattern else None
    if not match:
        return False
    ((name, digits),) = ((k, v) for k, v in match.groupdict().items() if v is not None)
    if name == "tail":
        return (int(digits) - lo) % 10 ** len(digits) <= hi - lo
    return lo <= int(digits) * (1000 if name == "s" else 1) <= hi


def row_fields(group: list[Entry]) -> dict:
    """Every field a new row of the group's list can hold, with its type, from the app's store type."""
    first = group[0]
    node = None
    if first.source == "apps":
        node = browser_page_fields.node_at(_app_fields(), browser_page_fields.path_fields(first.path)[0] + ["[]"])
    if not isinstance(node, dict) or "*" in node:
        raise SpecError(
            f"{first.source}:{first.path}: its rows' fields are not declared, so a new row cannot be pinned"
        )
    return node


def unset_fields(group: list[Entry], start: Bundle, end: Bundle) -> list[str]:
    """The declared fields a new row must not hold, ``pinned``, forbidden or a stamp a later edit sets: absent from the
    explorer's row, not allowed, not bookkeeping."""
    row = explorer_new_row(group, start, end)
    listed = {e.field for e in group if e.cls != "forbidden"}
    forbidden = {e.field for e in group if e.cls == "forbidden"}
    target = _stamp_target(group, end)
    # a stamp a later edit sets (Notes trashedAt) marks another action on the row, so a row created without it stays so
    later = {f for f in row_fields(group) if any(stamp.edit for stamp in declared_stamps(target, f))}
    return sorted(f for f, kind in row_fields(group).items() if f not in row and f not in listed
                  and f not in BOOKKEEPING and (f in forbidden or f in later or pinned(f, kind)))  # fmt: skip


def anchor(group: list[Entry], start: Bundle) -> Entry:
    """A required field whose admitted values select the new row alone: no start row holds any of them."""
    rows = [r for r in table(resolve(start.sources.get(group[0].source), group[0].path)) or [] if isinstance(r, dict)]
    for e in group:
        values = admitted(e, start) if e.cls == "required" else []
        if (
            values
            and _BARE.fullmatch(e.field)
            and all(
                isinstance(v, (str, int)) and not isinstance(v, bool) and _SELECTOR_VALUE.fullmatch(str(v))
                for v in values
            )
            and not any(str(r.get(e.field)) == str(v) for r in rows for v in values)
        ):
            return e
    raise SpecError(
        f"{group[0].path}: no required field tells the new row from the start's rows, so its unset fields cannot be checked"
    )


@functools.cache
def _app_fields() -> dict:
    return browser_page_fields.load({})


def identity(row: dict) -> str | None:
    field = next((f for f in BENCH_ID_FIELDS if f in row), None)
    return None if field is None else f"{field}={row[field]}"


def identities(rows: Any) -> set:
    return {identity(r) for r in table(rows) or [] if isinstance(r, dict)} - {None}


def table(container: Any) -> list | None:
    """A container's rows: a list's, or the values of a map keyed by its rows' ids (Redbook notes), which
    ``mobilegym_synth.resolve`` selects among as in a list; None for anything else."""
    if isinstance(container, list):
        return container
    if isinstance(container, dict) and all(isinstance(r, dict) and _keyed(k, r) for k, r in container.items()):
        return list(container.values())
    return None


def _keyed(key: str, row: dict) -> bool:
    field = next((f for f in BENCH_ID_FIELDS if f in row), None)
    return field is not None and str(row[field]) == key


def _selected_in_map(entry: Entry, start: Bundle, end: Bundle) -> str | None:
    """The first map keyed by its rows' ids that a ``[field=value]`` step of ``entry.path`` selects in, at the start or
    the end; None when every selector selects in a list."""
    steps = path_steps(entry.path)
    for i, step in enumerate(steps):
        if isinstance(step, tuple):
            prefix = [*steps[:i], step[0]]
            text = ".".join(_step(s) if isinstance(s, str) else f"{_step(s[0])}[{s[1]}={s[2]}]" for s in prefix)
            if any(keyed_map(b.sources.get(entry.source), text) for b in (start, end)):
                return text
    return None


def keyed_map(source: Any, path: str) -> bool:
    """Whether ``path`` holds a map keyed by its rows' ids, whose rows bench_env names by key, not ``[id=…]``."""
    container = resolve(source, path)
    return isinstance(container, dict) and table(container) is not None


def _eq(source: str, path: str, values: list) -> dict:
    if values == [None]:
        return {"source": source, "path": path, "op": "absent"}
    options = [{"source": source, "path": path, "op": "eq", "expected": v} for v in values]
    return options[0] if len(options) == 1 else {"op": "any_of", "expected": options}


def _assertion(entry: Entry, start: Bundle, actor: dict) -> dict:
    values = admitted(entry, start)
    if entry.entity == "field":
        return _eq(entry.source, entry.path, values)
    if entry.entity == "member":
        op = "contains" if entry.change == "added" else "not_contains"
        return {"source": entry.source, "path": entry.path, "op": op, "expected": values[0]}

    # a row is found at the start by its natural key and the acting user, then followed by its identity, which a
    # change to a key field (a rename) leaves alone
    row, rows = row_of(entry, start, actor)
    id_field = _id_field(rows)
    if keyed_map(start.sources.get(entry.source), entry.path):
        return _eq(entry.source, f"{_key_path(entry.path, row[id_field])}.{_step(entry.field)}", values)
    if id_field and id_field in row and _SELECTOR_VALUE.fullmatch(str(row[id_field])):
        return _eq(entry.source, f"{entry.path}[{id_field}={row[id_field]}].{_step(entry.field)}", values)
    match = row_match(entry, start, actor)
    if entry.field in match:
        raise SpecError(f"{entry.source}:{entry.path}: a row with no identity cannot be renamed by its own key")
    options = [{"source": entry.source, "path": entry.path, "op": "contains",
                "expected": {**match, entry.field: v}} for v in values]  # fmt: skip
    return options[0] if len(options) == 1 else {"op": "any_of", "expected": options}


def _removed_assertions(entry: Entry, start: Bundle, actor: dict) -> list[dict]:
    """The row gone, through the identity it had at the start, and there at the start too, so a reset lacking that
    identity scores nothing; the other rows' staying as they were is bench_env's side-effect diff."""
    row, rows = row_of(entry, start, actor)
    if keyed_map(start.sources.get(entry.source), entry.path):
        # a map's row is its key: a row left under it with another id, or any other value there, is no removal
        path = _key_path(entry.path, row[_id_field(rows)])
    else:
        path = ".".join(
            _step(s) if isinstance(s, str) else f"{_step(s[0])}[{s[1]}={s[2]}]" for s in path_steps(entry.path)
        )
        path += f"[{_id_field(rows)}={row[_id_field(rows)]}]"
    return [
        {"source": entry.source, "path": path, "op": "absent"},
        {"source": entry.source, "path": path, "op": "changed"},
    ]


def _new_row_assertions(group: list[Entry], start: Bundle, end: Bundle) -> list[dict]:
    required = [e for e in group if e.cls == "required"]
    frozen = frozen_fields(group, start, end)
    combos = list(itertools.islice(itertools.product(*(admitted(e, start) for e in required)), MAX_ANY_OF + 1))
    if len(combos) > MAX_ANY_OF:
        raise SpecError(f"{group[0].path}: a new row's admitted values make more than {MAX_ANY_OF} rows")
    first = group[0]
    # mobilegym_synth's _matches reads a list or object as a subset, so either is pinned whole by eq through the anchor
    whole = {k: v for k, v in frozen.items() if isinstance(v, (list, dict))}
    scalars = {k: v for k, v in frozen.items() if k not in whole}
    options = [{"source": first.source, "path": first.path, "op": "new_contains_exactly_once",
                "expected": {**scalars, **{e.field: v for e, v in zip(required, combo, strict=True)}}}
               for combo in combos]  # fmt: skip
    out = [options[0] if len(options) == 1 else {"op": "any_of", "expected": options}]
    unset = unset_fields(group, start, end)
    present = sorted(k for k, edit in stamped_fields(group, start, end).items() if edit)
    # new_contains matches a row nested in a list, and bench_env counts a wrapped addition as the one row allowed, so the
    # new row is also read through its own selector, which only a top-level row satisfies (LIN-3995's calendar create)
    key = anchor(group, start)
    held = [{"source": first.source, "path": f"{first.path}[{key.field}={v}].{_step(key.field)}", "op": "eq",
             "expected": v} for v in admitted(key, start)]  # fmt: skip
    out.append(held[0] if len(held) == 1 else {"op": "any_of", "expected": held})
    for f, value in whole.items():
        held = [{"source": first.source, "path": f"{first.path}[{key.field}={v}].{_step(f)}", "op": "eq",
                 "expected": value} for v in admitted(key, start)]  # fmt: skip
        out.append(held[0] if len(held) == 1 else {"op": "any_of", "expected": held})
    if unset or present:
        # the row has no known id, so its unset fields are read through a value only it holds
        out += [{"source": first.source, "path": f"{first.path}[{key.field}={v}].{_step(f)}", "op": "absent"}
                for v in admitted(key, start) for f in unset]  # fmt: skip
        for f in present:
            # a new row has no start value, so "changed" holds exactly when the edited stamp is set on the one new row
            held = [{"source": first.source, "path": f"{first.path}[{key.field}={v}].{_step(f)}", "op": "changed"}
                    for v in admitted(key, start)]  # fmt: skip
            out.append(held[0] if len(held) == 1 else {"op": "any_of", "expected": held})
    return out


def allowed_changes(entry: Entry, start: Bundle, actor: dict) -> list[str]:
    """The bench_env ``expected_changes`` that allow ``entry``'s change; new rows and added members are counted apart."""
    base = bench_path(entry.source, entry.path)
    if entry.entity == "field":
        return [base]
    if entry.entity == "new_row" or (entry.entity == "member" and entry.change == "added"):
        return []
    if entry.entity == "member":
        return [f"{base}[-={value_of(entry, start)}]"]
    if entry.entity == "removed_row":
        return [_row_path(entry, start, actor)]
    row, _ = row_of(entry, start, actor)
    # an edited row may move: apps keep lists sorted by state or by its clock stamp
    fields = [f for f in (entry.field, *sorted(AUTO_STAMPS)) if f == entry.field or f in row]
    order = [] if keyed_map(start.sources.get(entry.source), entry.path) else [f"{base}._relative_order"]
    return [f"{_row_path(entry, start, actor)}.{f}" for f in fields] + order


def entry_scope(entry: Entry, start: Bundle, actor: dict) -> str:
    """The bench_env path an entry speaks for: a field, a row's field, or the list a new row or member goes into."""
    if entry.entity == "row":
        return f"{_row_path(entry, start, actor)}.{entry.field}"
    if entry.entity == "removed_row":
        return _row_path(entry, start, actor)
    return bench_path(entry.source, entry.path)


def _id_field(rows: list) -> str | None:
    """The field bench_env's StateComparator names a list's rows by: the first of ``BENCH_ID_FIELDS`` its first row holds."""
    return next((f for f in BENCH_ID_FIELDS if rows and isinstance(rows[0], dict) and f in rows[0]), None)


def _row_path(entry: Entry, start: Bundle, actor: dict) -> str:
    row, rows = row_of(entry, start, actor)
    field = _id_field(rows)
    if keyed_map(start.sources.get(entry.source), entry.path):
        # bench_env's StateComparator diffs a map by key, so its row is a path step, not a selector
        if not _BARE.fullmatch(str(row[field])):
            raise SpecError(f"{entry.source}:{entry.path}: the row's key {row[field]!r} is no bench_env path step")
        return f"{bench_path(entry.source, entry.path)}.{row[field]}"
    selector = f"[{field}={row[field]}]" if field and field in row else f"[{rows.index(row)}]"
    return bench_path(entry.source, entry.path) + selector


def bench_path(source: str, path: str) -> str:
    """``path`` in bench_env's change grammar, rooted at ``apps.`` or ``os.``: a quoted literal key is spelled bare."""
    out = source
    for step in path_steps(path):
        out += f".{step[0]}[{step[1]}={step[2]}]" if isinstance(step, tuple) else f".{step}"
    return out


def under(path: str, prefix: str) -> bool:
    return path == prefix or path.startswith(prefix + ".") or path.startswith(prefix + "[")


def _steps(path: str, where: str) -> list:
    if not path:
        raise SpecError(f"{where}: an entry names a path")
    try:
        return path_steps(path)
    except ValueError as e:
        raise SpecError(f"{where}: {e}") from e


def _name(step: Any) -> str:
    return step[0] if isinstance(step, tuple) else step


# fields a person names a row by, tried first when a row's natural key is chosen
NAME_FIELDS = ("title", "name", "displayName", "text", "label", "nickname", "username", "phone", "phoneNumber", "url")
# look, not identity: never a natural key
_LOOK = re.compile(r"(avatar|cover|icon|color|colour|image|thumb)", re.IGNORECASE)


def natural_key(row: dict, rows: list, counterparty: frozenset[str] = frozenset()) -> dict | None:
    """The fewest readable fields that tell ``row`` from the other rows of its list, never a generated id or an owner
    field, the list's ``counterparty`` fields first, then name-like ones, then those one level of nesting deep (a
    chat's ``user.name``); None when no one or two fields do."""
    owners = [f for f in OWNER_FIELDS if f not in counterparty]
    rank = [*sorted(counterparty), *NAME_FIELDS]
    others = [r for r in rows if isinstance(r, dict) and r is not row]
    fields = _key_fields(row, owners, nested=False)
    for candidates in (fields, fields + [k for k in _key_fields(row, owners) if k not in fields]):
        candidates.sort(
            key=lambda k: (
                "." in k,
                rank.index(k.rsplit(".", 1)[-1]) if k.rsplit(".", 1)[-1] in rank else len(rank),
                k,
            )
        )
        for size in (1, 2):
            for keys in itertools.combinations(candidates, size):
                if not any(all(same(key_field(r, k), key_field(row, k)) for k in keys) for r in others):
                    return {k: key_field(row, k) for k in keys}
    return None


def key_field(row: dict, name: str) -> Any:
    """A row's field ``name``, or ``a.b`` one level of nesting deep; ``_ABSENT`` when the row holds none."""
    if name in row:
        return row[name]
    head, _, leaf = name.partition(".")
    inner = row.get(head)
    return inner[leaf] if leaf and isinstance(inner, dict) and leaf in inner else _ABSENT


def _key_fields(row: dict, owners: Sequence[str] = OWNER_FIELDS, nested: bool = True) -> list[str]:
    """The fields that may key ``row``: readable, never a generated id, an owner, bookkeeping or a look field."""
    pairs = [(k, v) for k, v in row.items() if not isinstance(v, dict)]
    if nested:
        pairs += [(f"{k}.{n}", x) for k, v in row.items() if isinstance(v, dict) for n, x in v.items()]
    return [k for k, v in pairs if not _generated(leaf := k.rsplit(".", 1)[-1]) and k not in owners
            and leaf not in BOOKKEEPING and not _LOOK.search(leaf)
            and isinstance(v, (str, int)) and not isinstance(v, bool) and displays(v)]  # fmt: skip


class _Absent:
    def __repr__(self) -> str:
        return "<absent>"


_ABSENT = _Absent()


def _reference(field: str) -> bool:
    return _generated(field) or field in OWNER_FIELDS


def _generated(field: str) -> bool:
    return field in ID_FIELDS or field.endswith("Id") or field.lower().endswith("_id") or field.lower() == "uuid"


def _container_both(entry: Entry, start: Bundle, end: Bundle) -> bool:
    before, after = (resolve(b.sources.get(entry.source), entry.path) for b in (start, end))
    return isinstance(before, (dict, list)) and isinstance(after, (dict, list))


def same(a: Any, b: Any) -> bool:
    """Equal and of one kind: ``True`` is not ``1``."""
    return type(a) is type(b) and a == b


def _stated(entry: Entry, start: Bundle) -> bool:
    """Whether the instruction must state this entry's value: a target that is not a boolean."""
    value = value_of(entry, start)
    return entry.value.discovered is None and value is not None and not isinstance(value, bool)


def _bindable(entry: Entry, start: Bundle) -> list:
    return admitted(entry, start) if entry.value is not None else []


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(text)).casefold().split())


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def _key_path(path: str, key: Any) -> str:
    """``path``'s map entry under ``key``, as resolve's grammar spells a key: bare, or a quoted literal."""
    step = _step(str(key))
    return path + step if step.startswith("[") else f"{path}.{step}"


def _step(name: str) -> str:
    return name if _BARE.fullmatch(name) else f"[{json.dumps(name, ensure_ascii=False)}]"


def _field_steps(entry: Entry) -> list[str]:
    steps = browser_page_fields.path_fields(entry.path)[0]
    return steps + ["[]", entry.field] if entry.entity in ("row", "new_row") else steps
