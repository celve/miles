"""The author's task spec and its compiler: a spec in, a ``mobilegym-assert`` verifier out, by fixed code (design §3 S3, D6).

The author states the instruction and one entry per changed field. An entry names its entity, its class and, for a
required one, the value the end state must hold and how to match it:

- ``entity``: ``field`` (a path to one value), ``row`` (a field of the one existing list row its natural ``key`` selects;
  for owned data the key includes the acting user's field), ``new_row`` (a field of a row the episode adds, rows told
  apart by ``row``) or ``member`` (a value ``added`` to or ``removed`` from a flat list).
- ``class``: ``required`` (the instruction asks for it), ``incidental`` (allowed, not asked) or ``forbidden``. Every change
  the spec does not allow is forbidden: bench_env's side-effect diff fails it.
- ``value``: ``target`` (a value the instruction sets, frozen here) or ``discovered`` (``<source>:<path>``, read from the
  start bundle at compile time).
- ``match``: ``exact``, ``normalized`` (case-insensitive containment, for a string the instruction leaves free in format)
  or ``any_of`` (``options``).

``literals`` bind each literal the instruction quotes to an entry's value or key; one bound to a key or a discovered
value must be shown on screen (``gate.visibility``).

    spec = Spec.from_reply(reply, app="notes")
    verifier = compile_spec(spec, trace.start)      # {"kind": "assert", "assertions": [...], "expected_changes": [...]}
    record = task_record(spec, verifier, trace.record)
"""

from __future__ import annotations

import itertools
import json
import re
from typing import Any, Literal

from examples.experimental.browser_page.recipes.mobilegym.mobilegym_synth import (
    InvalidRecord,
    check_record,
    check_scope,
    path_steps,
    resolve,
)
from examples.experimental.cua_synth.adapters import browser_page_fields
from examples.experimental.cua_synth.v2.bundle import Bundle
from examples.experimental.cua_synth.v2.diff import AUTO_STAMPS
from pydantic import BaseModel, ConfigDict, Field

SCHEMA = "cua_synth.v2.spec/1"
# bench_env StateComparator._find_id_field: the first of these the list's first row holds names its rows
BENCH_ID_FIELDS = ("id", "wxid", "mid", "uid", "bookId", "chatId", "contactId", "messageId", "key")
MAX_ANY_OF = 16
_SELECTOR_VALUE = re.compile(r"[^\]]+")
_BARE = re.compile(r'[^.\[\]"=]+')
# literals the instruction must bind: quoted spans and numbers
_QUOTED = re.compile(r'"([^"]+)"|“([^”]+)”|「([^」]+)」|『([^』]+)』|《([^》]+)》|\'([^\']+)\'')
_NUMBER = re.compile(r"\d+(?:[:.]\d+)*")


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
    entity: Literal["field", "row", "new_row", "member"] = "field"
    role: str = Field(default="", description="which record, in words")
    key: dict[str, Any] = Field(default_factory=dict, description="row: the natural key (and acting user) fields")
    row: str = Field(default="", description="new_row: which new row, when the episode adds several")
    field: str | None = Field(default=None, description="row and new_row: the field within the row")
    change: Literal["added", "removed"] = "added"
    value: Value | None = None
    match: Literal["exact", "normalized", "any_of"] = "exact"
    options: list[Any] = Field(default_factory=list)


class Binding(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    entry: int
    to: Literal["value", "key"] = "value"


class AuthorReply(BaseModel):
    """What the author model writes."""

    model_config = ConfigDict(extra="forbid")
    instruction: str
    entries: list[Entry]
    literals: list[Binding] = Field(default_factory=list)


class Spec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    spec_schema: Literal["cua_synth.v2.spec/1"] = Field(default=SCHEMA, alias="schema")
    app: str
    instruction: str
    entries: list[Entry]
    literals: list[Binding] = Field(default_factory=list)

    @classmethod
    def from_reply(cls, reply: AuthorReply, app: str) -> Spec:
        return cls(app=app, **reply.model_dump(by_alias=True))

    def to_dict(self) -> dict:
        return self.model_dump(by_alias=True, mode="json")

    def required(self) -> list[Entry]:
        return [e for e in self.entries if e.cls == "required"]


def task_record(spec: Spec, verifier: dict, base: dict | None = None) -> dict:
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


def compile_spec(spec: Spec, start: Bundle) -> dict:
    """The ``mobilegym-assert`` verifier for ``spec``, its discovered values and row identities read from ``start``."""
    check_spec(spec, start)
    assertions, expected = [], []
    counted: dict[str, int] = {}
    for group in _new_rows(spec):
        counted[bench_path(group[0].source, group[0].path)] = (
            counted.get(bench_path(group[0].source, group[0].path), 0) + 1
        )
        required = [e for e in group if e.cls == "required"]
        if required:
            assertions.append(_new_row_assertion(required, start))
    for entry in spec.entries:
        if entry.entity == "new_row":
            continue
        if entry.cls == "required":
            assertions.append(_assertion(entry, start))
        if entry.cls != "forbidden":
            expected += allowed_changes(entry, start)
            if entry.entity == "member" and entry.change == "added":
                counted[bench_path(entry.source, entry.path)] = (
                    counted.get(bench_path(entry.source, entry.path), 0) + 1
                )
    expected += [f"{path}[+{n}]" for path, n in counted.items()]
    if not assertions:
        raise SpecError("a spec needs at least one required entry")
    return {"kind": "assert", "assertions": assertions, "expected_changes": list(dict.fromkeys(expected))}


def check_spec(spec: Spec, start: Bundle) -> None:
    """Raise ``SpecError`` for an entry the compiler cannot turn into a check of exactly what it names."""
    fields = browser_page_fields.load({})
    for i, entry in enumerate(spec.entries):
        where = f"entry {i} ({entry.source}:{entry.path})"
        try:
            path_steps(entry.path)
        except ValueError as e:
            raise SpecError(f"{where}: {e}") from e
        if entry.source == "apps" and _head(entry.path) != spec.app:
            raise SpecError(f"{where}: an apps path starts at the task's app {spec.app!r}")
        if entry.entity in ("row", "new_row") and not entry.field:
            raise SpecError(f"{where}: a {entry.entity} entry names its field")
        if entry.entity == "row":
            row_of(entry, start)
        if entry.cls != "required":
            continue
        if entry.value is None:
            raise SpecError(f"{where}: a required entry states its value")
        value_of(entry, start)
        if entry.match == "any_of" and (len(entry.options) < 2 or value_of(entry, start) not in entry.options):
            raise SpecError(f"{where}: any_of lists at least two options, the value among them")
        if entry.match == "normalized" and (
            not isinstance(value_of(entry, start), str) or entry.entity == "new_row" or len(entry.key) > 1
        ):
            raise SpecError(f"{where}: normalized matches a string field selected by at most one key field")
        if entry.source == "apps" and browser_page_fields.reads_draft(fields, _field_steps(entry)):
            raise SpecError(f"{where}: a draft (state the UI writes while typing) is never required")
    for b in spec.literals:
        if b.text not in spec.instruction:
            raise SpecError(f"literal {b.text!r} is not in the instruction")
        if not 0 <= b.entry < len(spec.entries):
            raise SpecError(f"literal {b.text!r} binds entry {b.entry}, which the spec lacks")
        entry = spec.entries[b.entry]
        if b.to == "key" and not entry.key:
            raise SpecError(f"literal {b.text!r} binds the key of entry {b.entry}, which has none")
        if b.to == "value" and entry.value is None:
            raise SpecError(f"literal {b.text!r} binds the value of entry {b.entry}, which has none")
    unbound = [t for t in instruction_literals(spec.instruction) if not any(t in b.text for b in spec.literals)]
    if unbound:
        raise SpecError(f"the instruction's literals {unbound} are bound to no entry")


def instruction_literals(instruction: str) -> list[str]:
    """The quoted spans and numbers in ``instruction``, each of which must be a target or a value shown on screen."""
    quoted = [next(g for g in m.groups() if g) for m in _QUOTED.finditer(instruction)]
    rest = _QUOTED.sub(" ", instruction)
    return list(dict.fromkeys(quoted + _NUMBER.findall(rest)))


def discovered_texts(spec: Spec, start: Bundle) -> list[str]:
    """What the visibility rule must find on screen: literals bound to a key or to a discovered value, and each
    discovered value itself."""
    texts = []
    for b in spec.literals:
        entry = spec.entries[b.entry]
        if b.to == "key" or (entry.value is not None and entry.value.discovered):
            texts.append(b.text)
    for entry in spec.entries:
        if entry.value is not None and entry.value.discovered:
            texts.append(str(value_of(entry, start)))
    return list(dict.fromkeys(texts))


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
        raise SpecError(f"discovered source {value.discovered!r} holds nothing in the start state")
    return found


def row_of(entry: Entry, start: Bundle) -> tuple[dict, list]:
    rows = resolve(start.sources.get(entry.source), entry.path)
    if not isinstance(rows, list):
        raise SpecError(f"{entry.source}:{entry.path} is not a list of rows at the start")
    if not entry.key:
        raise SpecError(f"{entry.source}:{entry.path}: a row entry selects its row by a natural key")
    hits = [r for r in rows if isinstance(r, dict) and all(k in r and r[k] == v for k, v in entry.key.items())]
    if len(hits) != 1:
        raise SpecError(f"{entry.source}:{entry.path}: key {entry.key} selects {len(hits)} rows at the start, not 1")
    return hits[0], rows


def _new_rows(spec: Spec) -> list[list[Entry]]:
    groups: dict[tuple, list[Entry]] = {}
    for e in spec.entries:
        if e.entity == "new_row":
            groups.setdefault((e.source, e.path, e.row), []).append(e)
    return list(groups.values())


def _match(source: str, path: str, entry: Entry, value: Any) -> dict:
    if value is None:
        return {"source": source, "path": path, "op": "absent"}
    if entry.match == "normalized":
        return {"source": source, "path": path, "op": "contains", "expected": value}
    if entry.match == "any_of":
        options = [{"source": source, "path": path, "op": "eq", "expected": o} for o in entry.options]
        return {"op": "any_of", "expected": options}
    return {"source": source, "path": path, "op": "eq", "expected": value}


def _assertion(entry: Entry, start: Bundle) -> dict:
    value = value_of(entry, start)
    if entry.entity == "field":
        return _match(entry.source, entry.path, entry, value)
    if entry.entity == "member":
        op = "contains" if entry.change == "added" else "not_contains"
        return {"source": entry.source, "path": entry.path, "op": op, "expected": value}
    # a row: a selector path for a one-field key, else a list match on every key field and the field itself
    if len(entry.key) == 1:
        ((k, v),) = entry.key.items()
        if _BARE.fullmatch(k) and _SELECTOR_VALUE.fullmatch(str(v)) and not isinstance(v, bool):
            return _match(entry.source, f"{entry.path}[{k}={v}].{_step(entry.field)}", entry, value)
    values = entry.options if entry.match == "any_of" else [value]
    options = [{"source": entry.source, "path": entry.path, "op": "contains",
                "expected": {**entry.key, entry.field: v}} for v in values]  # fmt: skip
    return options[0] if len(options) == 1 else {"op": "any_of", "expected": options}


def _new_row_assertion(group: list[Entry], start: Bundle) -> dict:
    choices = [e.options if e.match == "any_of" else [value_of(e, start)] for e in group]
    combos = list(itertools.islice(itertools.product(*choices), MAX_ANY_OF + 1))
    if len(combos) > MAX_ANY_OF:
        raise SpecError(f"{group[0].path}: a new row's any_of options make more than {MAX_ANY_OF} rows")
    first = group[0]
    options = [{"source": first.source, "path": first.path, "op": "new_contains_exactly_once",
                "expected": {e.field: v for e, v in zip(group, combo, strict=True)}} for combo in combos]  # fmt: skip
    return options[0] if len(options) == 1 else {"op": "any_of", "expected": options}


def allowed_changes(entry: Entry, start: Bundle) -> list[str]:
    """The bench_env ``expected_changes`` that allow ``entry``'s change (new rows and added members are counted apart)."""
    base = bench_path(entry.source, entry.path)
    if entry.entity == "field":
        return [base]
    if entry.entity == "member":
        return [] if entry.change == "added" else [f"{base}[-={value_of(entry, start)}]"]
    row, rows = row_of(entry, start)
    identity = next((f for f in BENCH_ID_FIELDS if rows and isinstance(rows[0], dict) and f in rows[0]), None)
    selector = f"[{identity}={row[identity]}]" if identity and identity in row else f"[{rows.index(row)}]"
    # an edited row may move: apps keep lists sorted by state or by its clock stamp
    fields = [f for f in (entry.field, *sorted(AUTO_STAMPS)) if f == entry.field or f in row]
    return [f"{base}{selector}.{f}" for f in fields] + [f"{base}._relative_order"]


def bench_path(source: str, path: str) -> str:
    """``path`` in bench_env's change grammar, rooted at ``apps.`` or ``os.``: a quoted literal key is spelled bare."""
    out = source
    for step in path_steps(path):
        out += f".{step[0]}[{step[1]}={step[2]}]" if isinstance(step, tuple) else f".{step}"
    return out


def _step(name: str) -> str:
    return name if _BARE.fullmatch(name) else f"[{json.dumps(name, ensure_ascii=False)}]"


def _head(path: str) -> str:
    first = path_steps(path)[0]
    return first[0] if isinstance(first, tuple) else first


def _field_steps(entry: Entry) -> list[str]:
    steps = browser_page_fields.path_fields(entry.path)[0]
    return steps + ["[]", entry.field] if entry.entity in ("row", "new_row") else steps
