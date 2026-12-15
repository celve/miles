"""Canonical change signature, instance key and the dedup index (design §6).

A task's **signature** names its workflow: (family, app, operation, cell kind, and per required spec entry its source,
the list it changes, the field and the change kind). Paths are parsed as the verifier parses them, so two spellings of
one path are one, and a field reached through a row selector is that row's field, as a row entry names it; row selectors and list indices become ``*``, so generated
ids, row positions and the record a task names never split a workflow; the author's free-text role and the
instruction's wording are left out. Its **instance key** adds what makes one task of that workflow concrete: each
required entry's parsed path, row and value resolved on the start state as the compiler resolves them (a row by its
identity, a discovered value by what it reads), and the reset (``record.reset``). Only what S3 freezes goes in: the author's new-row
label (the compiler allows one new row per list), match modes and options, which S5's repair may change, are left out,
so the final spec keys as the frozen one does.

Against the candidates still pending and those accepted, a new candidate is a ``duplicate`` when its instance key is
already held, and over the ``instance_cap`` when its signature already holds ``MAX_INSTANCES`` instances.

The operation is what the spec alone shows (``operation_of``), never the goal the planner handed out: every required
change under an app's ``settings``, or every one a value-setting write of a shape ``OPERATIONS`` maps, names one
operation; anything else is ``unclassified`` (a new row may be a note, a message, a post or a payment).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

from examples.experimental.browser_page.recipes.mobilegym.mobilegym_synth import path_steps, resolve
from examples.experimental.cua_synth.v2.bundle import Bundle
from examples.experimental.cua_synth.v2.inventory import Cell, Operation
from examples.experimental.cua_synth.v2.planner import SATURATED_AT, ChangeSignature
from examples.experimental.cua_synth.v2.spec import Entry, Spec, identity, row_of, value_of

SCHEMA = "cua_synth.v2.dedup/1"
# the planner stops counting a cell as uncovered at this many accepted tasks of one signature; instances stop there too
MAX_INSTANCES = SATURATED_AT
Verdict = Literal["duplicate", "instance_cap"]
UNCLASSIFIED = "unclassified"
ANY = "*"


def workflow_steps(path: str) -> tuple[str, ...]:
    """The steps with each row selector and list index as ``*``: ``notes.todos[id=xt_1].completed`` is
    (notes, todos, *, completed)."""
    return _wildcard(path_steps(path))


def _wildcard(steps: list) -> tuple[str, ...]:
    out: list[str] = []
    for step in steps:
        out += [step[0], ANY] if isinstance(step, tuple) else [ANY if step.isdigit() else step]
    return tuple(out)


def change_kind(entry: Entry) -> str:
    if entry.entity == "new_row":
        return "added"
    if entry.entity == "member":
        return entry.change
    if entry.entity == "removed_row":
        return "removed"
    return "set"


def _place(entry: Entry) -> tuple[list, Any, tuple[str, ...]]:
    """The list a change lands in, the path step naming its row, and the field it changes: a field reached through a
    row selector or index (``notes.notes[id=x].pinned``) is the field of a row in that list, as a row entry names it.
    """
    steps = path_steps(entry.path)
    if entry.entity != "field":
        return steps, None, (entry.field,) if entry.field else ()
    at = next((i for i in reversed(range(len(steps))) if isinstance(steps[i], tuple) or steps[i].isdigit()), None)
    if at is None:
        return steps, None, ()
    step = steps[at]
    return [*steps[:at], step[0]] if isinstance(step, tuple) else steps[:at], step, tuple(steps[at + 1 :])


# (app, list steps, change kind, field steps) -> operation, for a write that sets a value; each from the MobileGym
# inventory's evidence for that cell (a field cleared, as Restore clears trashedAt, is unclassified)
OPERATIONS: dict[tuple[str, tuple[str, ...], str, tuple[str, ...]], Operation] = {
    ("notes", ("notes", "notes"), "added", ()): "create",  # NoteEditorPage.tsx:182 addNote
    ("notes", ("notes", "notes"), "set", ("title",)): "edit",  # NoteEditorPage.tsx:188 updateNote title and content
    ("notes", ("notes", "notes"), "set", ("content",)): "edit",
    ("notes", ("notes", "notes"), "set", ("pinned",)): "organize",  # NotesListPage.tsx:268 updateNote({pinned})
    ("notes", ("notes", "notes"), "set", ("trashedAt",)): "delete",  # NotesListPage.tsx:282 sets trashedAt
}


def shape(entry: Entry) -> tuple[tuple[str, ...], str, tuple[str, ...]]:
    """The list an entry's change lands in, its change kind and the field it sets: ``notes.notes[id=x].pinned`` is
    ((notes, notes), set, (pinned,)); a new row's fields are left out, since adding the row is the change."""
    rows, _, field = _place(entry)
    return _wildcard(rows), change_kind(entry), () if entry.entity == "new_row" else field


def operation_of(spec: Spec, start: Bundle) -> Operation | None:
    """The operation every required entry's write shows the same way, or None."""

    def shown(e: Entry) -> str | None:
        if workflow_steps(e.path)[1:2] == ("settings",):
            return "settings"
        return OPERATIONS.get((spec.app, *shape(e))) if value_of(e, start) is not None else None

    found = {shown(e) for e in spec.required()}
    return found.pop() if len(found) == 1 else None


@dataclass(frozen=True)
class Key:
    signature: ChangeSignature
    instance: str
    operation: str
    body: dict

    @property
    def short(self) -> tuple[str, str]:
        """The signature's and the instance's 12-hex prefixes, as an emitted record's id carries them."""
        return self.signature.removeprefix("sha256:")[:12], self.instance.removeprefix("sha256:")[:12]


def key(spec: Spec, cell: Cell, reset: dict | None, start: Bundle) -> Key:
    operation = operation_of(spec, start) or UNCLASSIFIED
    required = spec.required()
    places = [(e, *_place(e)) for e in required]
    workflow = [[e.source, _wildcard(rows), field, change_kind(e)] for e, rows, _, field in places]
    signature = {"family": cell.family, "app": spec.app, "operation": operation, "kind": cell.kind,
                 "entries": sorted(workflow, key=_canonical)}  # fmt: skip
    concrete = [[e.source, rows, _row(e, step, rows, start, spec.actor), field, change_kind(e),
                 value_of(e, start)] for e, rows, step, field in places]  # fmt: skip
    instance = {"signature": signature, "entries": sorted(concrete, key=_canonical), "reset": reset or {}}
    return Key(ChangeSignature(_digest(signature)), _digest(instance), operation, {"signature": signature,
               "instance": instance})  # fmt: skip


def _row(entry: Entry, step: Any, rows: list, start: Bundle, actor: dict) -> str | None:
    """The identity of the row a change lands on, as the compiler finds it (its id, else its position), however the
    spec names the row: by a row entry's key, or by a selector or index in a field's path."""
    if entry.entity in ("row", "removed_row"):
        found, listed = row_of(entry, start, actor)
    elif step is None:
        return None
    else:
        listed = start.sources.get(entry.source)
        for part in rows:
            listed = resolve(
                listed, f"{part[0]}[{part[1]}={part[2]}]" if isinstance(part, tuple) else json.dumps([part])
            )
        if not isinstance(listed, list):
            return str(step)
        hits = [r for r in listed if isinstance(r, dict) and str(r.get(step[1])) == step[2]] if isinstance(step, tuple) \
            else listed[int(step) : int(step) + 1]  # fmt: skip
        if len(hits) != 1:
            return str(step)
        found = hits[0]
    return identity(found) or f"[{listed.index(found)}]"


@dataclass
class Held:
    candidate: str
    signature: str
    instance: str
    status: Literal["pending", "accepted"]


class Index:
    """The signatures and instances held by pending and accepted candidates; a candidate not in it holds none."""

    def __init__(self, held: Iterable[Held] = ()):
        self.held = {h.candidate: h for h in held}

    def check(self, candidate: str, k: Key, *, accepted_only: bool = False) -> Verdict | None:
        others = [h for c, h in self.held.items() if c != candidate and (h.status == "accepted" or not accepted_only)]
        if any(h.instance == k.instance for h in others):
            return "duplicate"
        if sum(h.signature == k.signature for h in others) >= MAX_INSTANCES:
            return "instance_cap"
        return None

    def claim(self, candidate: str, k: Key) -> None:
        self.held[candidate] = Held(candidate, k.signature, k.instance, "pending")

    def accept(self, candidate: str) -> None:
        self.held[candidate].status = "accepted"

    def release(self, candidate: str) -> None:
        self.held.pop(candidate, None)


def _digest(value: Any) -> str:
    return "sha256:" + hashlib.sha256(_canonical(value).encode()).hexdigest()


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
