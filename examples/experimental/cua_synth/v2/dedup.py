"""Canonical change signature, instance key and the dedup index (design §6).

A task's **signature** names its workflow: (family, app, operation, cell kind, and per required spec entry its source,
canonical path, entity, field and change kind). Row selectors and list indices in a path become ``*``, so generated
ids, row positions and the record a task names never split a workflow; the author's free-text role and the
instruction's wording are left out. Its **instance key** adds what makes one task of that workflow concrete: each
required entry's scope and value resolved on the start state as the compiler resolves them (a row by its identity, a
discovered value by what it reads), and the reset (``record.reset``). Only what S3 freezes goes in: the author's new-row
label (the compiler allows one new row per list), match modes and options, which S5's repair may change, are left out,
so the final spec keys as the frozen one does.

Against the candidates still pending and those accepted, a new candidate is a ``duplicate`` when its instance key is
already held, and over the ``instance_cap`` when its signature already holds ``MAX_INSTANCES`` instances.

The operation is what the spec alone shows (``operation_of``), never the goal the planner handed out: every required
change under an app's ``settings``, or every one of a shape ``OPERATIONS`` maps, names one operation; anything else is
``unclassified`` (a new row may be a note, a message, a post or a payment).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

from examples.experimental.cua_synth.v2.bundle import Bundle
from examples.experimental.cua_synth.v2.inventory import Cell, Operation
from examples.experimental.cua_synth.v2.planner import SATURATED_AT, ChangeSignature
from examples.experimental.cua_synth.v2.spec import Entry, Spec, entry_scope, value_of

SCHEMA = "cua_synth.v2.dedup/1"
# the planner stops counting a cell as uncovered at this many accepted tasks of one signature; instances stop there too
MAX_INSTANCES = SATURATED_AT
_SELECTOR = re.compile(r"\[[^\]]*\]")
_INDEX = re.compile(r"(?<=\.)\d+(?=\.|$)")
Verdict = Literal["duplicate", "instance_cap"]
UNCLASSIFIED = "unclassified"


def canonical_path(path: str) -> str:
    """``notes.todos[id=xt_1].completed`` and ``contacts.list.3.name`` with the row named only as ``*``."""
    return _INDEX.sub("*", _SELECTOR.sub("[*]", path))


def change_kind(entry: Entry) -> str:
    if entry.entity == "new_row":
        return "added"
    if entry.entity == "member":
        return entry.change
    return "set"


# (app, list path, field or None for a new row) -> operation, each from the MobileGym inventory's evidence for the cell
OPERATIONS: dict[tuple[str, str, str | None], Operation] = {
    ("notes", "notes.notes", None): "create",  # NoteEditorPage.tsx:182 addNote
    ("notes", "notes.notes", "title"): "edit",  # NoteEditorPage.tsx:188 updateNote title and content
    ("notes", "notes.notes", "content"): "edit",
    ("notes", "notes.notes", "pinned"): "organize",  # NotesListPage.tsx:268 updateNote({pinned})
    ("notes", "notes.notes", "trashedAt"): "delete",  # NotesListPage.tsx:282 sets trashedAt
}


def shape(entry: Entry) -> tuple[str, str | None]:
    """The list an entry's change lands in and the field it sets: ``notes.notes[id=x].pinned`` is (notes.notes, pinned)."""
    if entry.entity == "new_row":
        return entry.path, None
    if entry.entity == "row":
        return entry.path, entry.field
    head, _, field = canonical_path(entry.path).rpartition("[*].")
    return (head, field) if head else (entry.path, None)


def operation_of(spec: Spec) -> Operation | None:
    """The operation every required entry shows the same way, or None."""
    shown = {"settings" if _setting(e) else OPERATIONS.get((spec.app, *shape(e))) for e in spec.required()}
    return shown.pop() if len(shown) == 1 else None


def _setting(entry: Entry) -> bool:
    return ".settings." in f".{entry.path}."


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
    operation = operation_of(spec) or UNCLASSIFIED
    required = spec.required()
    workflow = [[e.source, canonical_path(e.path), e.entity, e.field, change_kind(e)] for e in required]
    signature = {"family": cell.family, "app": spec.app, "operation": operation, "kind": cell.kind,
                 "entries": sorted(workflow, key=_canonical)}  # fmt: skip
    concrete = [[e.entity, entry_scope(e, start, spec.actor), e.field, change_kind(e), value_of(e, start)]
                for e in required]  # fmt: skip
    instance = {"signature": signature, "entries": sorted(concrete, key=_canonical), "reset": reset or {}}
    return Key(ChangeSignature(_digest(signature)), _digest(instance), operation, {"signature": signature,
               "instance": instance})  # fmt: skip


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
