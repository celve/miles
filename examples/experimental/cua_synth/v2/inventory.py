"""The versioned coverage inventory: (family, app, operation) cells an app's UI has been shown to support (design §6).

A cell is a goal the planner can hand the explorer, worded without seeds, parents or learner traces (D5). Its
`family` is the runtime record's split family (a MobileGym app, a desktop app), so the split policy decides which
cells are held out; `substrate` picks the X11 training template and turn cap. Every cell names the evidence it rests
on. An inventory never changes in place: `with_cell` returns the next version and logs why it grew.

    python -m examples.experimental.cua_synth.v2.inventory inventory/mobilegym.json   # print a summary
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = 1
INVENTORY_DIR = Path(__file__).resolve().parent / "inventory"

Substrate = Literal["mobilegym", "desktop", "webharbor"]  # keys of pillar1.x11.TURN_CAPS
# Only `edit` cells are built; `query` and `cross_app` are the deferred types of design §6.
CellKind = Literal["edit", "query", "cross_app"]
SUPPORTED_KINDS: frozenset[str] = frozenset({"edit"})

# Each operation's explorer wording; `{app}` is the app's display name.
OPERATIONS: dict[str, str] = {
    "create": "in {app}, create something new",
    "edit": "in {app}, change something that already exists",
    "delete": "in {app}, delete or remove something",
    "organize": "in {app}, reorganize existing items (move, pin, favorite, hide or restore one)",
    "settings": "in {app}, change one of the app's settings",
    "communicate": "in {app}, send, reply to or share something with someone",
    "social": "in {app}, like, follow, subscribe to or join something",
    "transact": "in {app}, buy, book or pay for something",
}
Operation = Literal["create", "edit", "delete", "organize", "settings", "communicate", "social", "transact"]


class Evidence(BaseModel):
    """Where a capability was seen: a MobileGym template, a navigation declaration's screen or transition, a UI
    handler in the app's source, or an operation the explorer reached (`ref` names the try)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: Literal["template", "screen", "handler", "explorer"]
    ref: str = Field(min_length=1)


class Cell(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    substrate: Substrate
    family: str = Field(min_length=1)
    app: str = Field(min_length=1)
    app_name: str = Field(min_length=1)
    operation: Operation
    kind: CellKind = "edit"
    # `provisional` cells are stubs no evidence backs yet; the planner hands them out only to a probe.
    basis: Literal["demonstrated", "provisional"] = "demonstrated"
    evidence: tuple[Evidence, ...] = ()
    added_in: int = Field(ge=1)

    @property
    def id(self) -> str:
        return cell_id(self.substrate, self.family, self.app, self.operation, self.kind)

    @property
    def wording(self) -> str:
        return OPERATIONS[self.operation].format(app=self.app_name)

    @model_validator(mode="after")
    def _evidence_matches_basis(self) -> "Cell":
        if self.basis == "demonstrated" and not self.evidence:
            raise ValueError(f"{self.id}: a demonstrated cell needs evidence")
        return self


def cell_id(substrate: str, family: str, app: str, operation: str, kind: str = "edit") -> str:
    base = f"{substrate}/{family}/{app}/{operation}"
    return base if kind == "edit" else f"{base}#{kind}"


class Change(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: int
    added: tuple[str, ...] = ()
    demonstrated: tuple[str, ...] = ()  # provisional cells that gained their first evidence
    reason: str


class Inventory(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int = SCHEMA_VERSION
    substrate: Substrate
    version: int = Field(ge=1)
    derived_from: dict = Field(default_factory=dict)
    cells: tuple[Cell, ...]
    history: tuple[Change, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> "Inventory":
        ids = [c.id for c in self.cells]
        if dupes := sorted({i for i in ids if ids.count(i) > 1}):
            raise ValueError(f"cells listed twice: {dupes[:5]}")
        if wrong := [c.id for c in self.cells if c.substrate != self.substrate]:
            raise ValueError(f"cells from another substrate in the {self.substrate} inventory: {wrong[:5]}")
        if late := [c.id for c in self.cells if c.added_in > self.version]:
            raise ValueError(f"cells added after version {self.version}: {late[:5]}")
        if [c.version for c in self.history] != list(range(2, self.version + 1)):
            raise ValueError(f"history must log every version from 2 to {self.version}")
        return self

    def cell(self, cell_id: str) -> Cell:
        for c in self.cells:
            if c.id == cell_id:
                return c
        raise KeyError(cell_id)

    def has(self, cell_id: str) -> bool:
        return any(c.id == cell_id for c in self.cells)

    def with_cell(self, cell: Cell, reason: str) -> "Inventory":
        """The next version with `cell` added; a cell already listed is refused, so a version always adds one."""
        if self.has(cell.id):
            raise ValueError(f"{cell.id} is already in version {self.version}")
        version = self.version + 1
        return self.model_copy(
            update={
                "version": version,
                "cells": (*self.cells, cell.model_copy(update={"added_in": version})),
                "history": (*self.history, Change(version=version, added=(cell.id,), reason=reason)),
            }
        )

    def demonstrated(self, cell_id: str, evidence: Evidence, reason: str) -> "Inventory":
        """The next version with a provisional cell backed by `evidence`."""
        cell = self.cell(cell_id)
        if cell.basis != "provisional":
            raise ValueError(f"{cell_id} is already demonstrated")
        version = self.version + 1
        new = cell.model_copy(update={"basis": "demonstrated", "evidence": (*cell.evidence, evidence)})
        return self.model_copy(
            update={
                "version": version,
                "cells": tuple(new if c.id == cell_id else c for c in self.cells),
                "history": (*self.history, Change(version=version, demonstrated=(cell_id,), reason=reason)),
            }
        )

    def digest(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()[:16]

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.model_dump(mode="json"), indent=1, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, path: Path) -> "Inventory":
        return cls.model_validate_json(Path(path).read_text())


def summary(inv: Inventory) -> dict:
    by_op: dict[str, int] = {}
    for c in inv.cells:
        by_op[c.operation] = by_op.get(c.operation, 0) + 1
    return {
        "substrate": inv.substrate,
        "version": inv.version,
        "cells": len(inv.cells),
        "apps": len({c.app for c in inv.cells}),
        "by_operation": dict(sorted(by_op.items())),
        "provisional": sum(c.basis == "provisional" for c in inv.cells),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path)
    print(json.dumps(summary(Inventory.load(parser.parse_args().path)), indent=1))


if __name__ == "__main__":
    main()
