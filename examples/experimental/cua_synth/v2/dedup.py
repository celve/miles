"""Canonical change signature, instance key and the dedup index (design §6).

A task's **signature** names its workflow: (family, app, operation, cell kind, and per required spec entry its source,
parsed path, entity, field and change kind). Paths are parsed as the verifier parses them, so two spellings of one path
are one; row selectors and list indices become ``*``, so generated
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

from examples.experimental.browser_page.recipes.mobilegym.mobilegym_synth import path_steps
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
    out: list[str] = []
    for step in path_steps(path):
        out += [step[0], ANY] if isinstance(step, tuple) else [ANY if step.isdigit() else step]
    return tuple(out)


def change_kind(entry: Entry) -> str:
    if entry.entity == "new_row":
        return "added"
    if entry.entity == "member":
        return entry.change
    return "set"


# (app, list steps, field or None for a new row) -> operation, for a write that sets a value; each from the MobileGym
# inventory's evidence for that cell (a field cleared, as Restore clears trashedAt, is unclassified)
OPERATIONS: dict[tuple[str, tuple[str, ...], str | None], Operation] = {
    ("notes", ("notes", "notes"), None): "create",  # NoteEditorPage.tsx:182 addNote
    ("notes", ("notes", "notes"), "title"): "edit",  # NoteEditorPage.tsx:188 updateNote title and content
    ("notes", ("notes", "notes"), "content"): "edit",
    ("notes", ("notes", "notes"), "pinned"): "organize",  # NotesListPage.tsx:268 updateNote({pinned})
    ("notes", ("notes", "notes"), "trashedAt"): "delete",  # NotesListPage.tsx:282 sets trashedAt
}


def shape(entry: Entry) -> tuple[tuple[str, ...], str | None]:
    """The list an entry's change lands in and the field it sets: ``notes.notes[id=x].pinned`` is
    ((notes, notes), pinned)."""
    path = workflow_steps(entry.path)
    if entry.entity == "new_row":
        return path, None
    if entry.entity == "row":
        return path, entry.field
    if ANY in path:
        at = len(path) - 1 - path[::-1].index(ANY)
        return path[:at], ".".join(path[at + 1 :]) or None
    return path, None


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
    workflow = [[e.source, workflow_steps(e.path), e.entity, e.field, change_kind(e)] for e in required]
    signature = {"family": cell.family, "app": spec.app, "operation": operation, "kind": cell.kind,
                 "entries": sorted(workflow, key=_canonical)}  # fmt: skip
    # paths parsed as the verifier parses them: two spellings of one path are one list, a quoted dotted key one step
    concrete = [[e.source, path_steps(e.path), e.entity, _row(e, start, spec.actor), e.field, change_kind(e),
                 value_of(e, start)] for e in required]  # fmt: skip
    instance = {"signature": signature, "entries": sorted(concrete, key=_canonical), "reset": reset or {}}
    return Key(ChangeSignature(_digest(signature)), _digest(instance), operation, {"signature": signature,
               "instance": instance})  # fmt: skip


def _row(entry: Entry, start: Bundle, actor: dict) -> str | None:
    """The identity of the row an edited-row entry selects, as the compiler finds it (its id, else its position)."""
    if entry.entity != "row":
        return None
    found, rows = row_of(entry, start, actor)
    return identity(found) or f"[{rows.index(found)}]"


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
