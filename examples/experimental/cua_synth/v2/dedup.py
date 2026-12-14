"""Canonical change signature, instance key and the dedup index (design §6).

A task's **signature** names its workflow: (family, app, operation, cell kind, and per required spec entry its source,
canonical path, entity, field and change kind). Row selectors and list indices in a path become ``*``, so generated
ids, row positions and the record a task names never split a workflow; the author's free-text role and the
instruction's wording are left out. Its **instance key** adds what makes one task of that workflow concrete: each
required entry's natural key, target or discovered value, match mode and options, and the reset (``record.reset``).

Against the candidates still pending and those accepted, a new candidate is a ``duplicate`` when its instance key is
already held, and over the ``instance_cap`` when its signature already holds ``MAX_INSTANCES`` instances.

The operation is the cell's unless the spec shows another one unambiguously (``operation_of``): a new row is ``create``,
a removed member ``delete``, a change only under an app's ``settings`` is ``settings``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

from examples.experimental.cua_synth.v2.inventory import Cell, Operation
from examples.experimental.cua_synth.v2.planner import SATURATED_AT, ChangeSignature
from examples.experimental.cua_synth.v2.spec import Entry, Spec

SCHEMA = "cua_synth.v2.dedup/1"
# the planner stops counting a cell as uncovered at this many accepted tasks of one signature; instances stop there too
MAX_INSTANCES = SATURATED_AT
_SELECTOR = re.compile(r"\[[^\]]*\]")
_INDEX = re.compile(r"(?<=\.)\d+(?=\.|$)")
Verdict = Literal["duplicate", "instance_cap"]


def canonical_path(path: str) -> str:
    """``notes.todos[id=xt_1].completed`` and ``contacts.list.3.name`` with the row named only as ``*``."""
    return _INDEX.sub("*", _SELECTOR.sub("[*]", path))


def change_kind(entry: Entry) -> str:
    if entry.entity == "new_row":
        return "added"
    if entry.entity == "member":
        return entry.change
    return "set"


def operation_of(spec: Spec, cell: Cell) -> Operation:
    """The operation the spec's required entries show, when every one shows the same; else the cell's."""
    shown = set()
    for e in spec.required():
        if e.entity == "new_row":
            shown.add("create")
        elif e.entity == "member" and e.change == "removed":
            shown.add("delete")
        elif _setting(e):
            shown.add("settings")
        else:
            shown.add(None)
    return shown.pop() if len(shown) == 1 and None not in shown else cell.operation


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


def key(spec: Spec, cell: Cell, reset: dict | None) -> Key:
    operation = operation_of(spec, cell)
    required = spec.required()
    workflow = [[e.source, canonical_path(e.path), e.entity, e.field, change_kind(e)] for e in required]
    signature = {"family": cell.family, "app": spec.app, "operation": operation, "kind": cell.kind,
                 "entries": sorted(workflow, key=_canonical)}  # fmt: skip
    concrete = sorted(
        (
            [
                e.source,
                e.path,
                e.entity,
                e.field,
                change_kind(e),
                e.key,
                e.row,
                e.value and e.value.model_dump(),
                e.match,
                e.options,
            ]  # fmt: skip
            for e in required
        ),
        key=_canonical,
    )
    instance = {"signature": signature, "entries": concrete, "reset": reset or {}}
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
