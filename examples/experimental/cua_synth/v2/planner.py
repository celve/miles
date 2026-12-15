"""The coverage planner: the only source of explorer goals (design §6, D5).

It picks the eligible cell with the fewest accepted distinct workflows, where a workflow is an accepted task's
`ChangeSignature`, an opaque key the dedup piece computes. Ties go to the app with the fewest tries, so a run spreads
over apps before it goes deep in one, then to fewer pending tries, then fewer tries, then an order shuffled by the run
seed. A cell whose admitted tasks are all `easy` (the policy solved every rollout), `EASY_AFTER` or more of them,
goes behind every other cell, since it adds no training signal; it is never removed. A cell is not eligible when
its family is held out by the split policy, its kind is deferred, it is provisional outside a probe, it is
saturated (one signature holds `SATURATED_AT` accepted tasks), so it stops counting as uncovered, or it is `stuck`:
`STUCK_AFTER` failures in a row, in the order tries close, with no accept between.
A stuck cell stays stuck, whatever its pending tries return, until a human releases it. A setup failure (a `setup:`
reason: no episode ran, as when no reset launches the app) is the app's, not the cell's: `SETUP_STUCK_AFTER` of them in
a row with one reason, over all the app's cells in the order tries close, make every cell of the app `stuck_not_run`.
A cell whose app the run's template cannot launch at all (`Planner.open`'s `launchable`) is never handed out.

Every try gets its reset seed when it is handed out, derived from the run seed, cell and attempt and never from a
record id, and the try is saved before the explorer sees it. About a share of each cell's tries (``compound_share``, fixed
for the run) are compound: the brief asks for 2 or 3 related changes in one episode (``CellBrief.goals``), one depth step
deeper, which a one-change task too easy for a trained policy cannot give. All state lives in one JSON file, rewritten atomically
after every change, so reopening the file resumes the run.
"""

import hashlib
import os
import random
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Literal, NewType, get_args

from examples.experimental.cua_synth.v2 import split_policy
from examples.experimental.cua_synth.v2.inventory import (
    SUPPORTED_KINDS,
    Cell,
    CellKind,
    Evidence,
    Inventory,
    Operation,
    cell_id,
)
from examples.experimental.pillar1.x11 import TURN_CAPS
from pydantic import BaseModel, ConfigDict, Field

ChangeSignature = NewType("ChangeSignature", str)

SCHEMA_VERSION = 2  # 2: tries close in order (`closed_seq`); a version-1 state is refused
STUCK_AFTER = 5
SETUP_STUCK_AFTER = 3
SETUP_PREFIX = "setup:"  # the explorer's reasons for a try whose episode never started
SATURATED_AT = 5
EASY_AFTER = 2
MEMORY_SIZE = 10
N_VALUE_SEEDS = 3
DEPTHS = (3, 6, 9, 12)  # GUI steps asked of the explorer, deeper as a cell's distinct workflows grow
COMPOUND_SHARE = 0.5
COMPOUND_GOALS = (2, 3)
MAX_DEPTH_SHARE = 0.7  # S3.4 drops a trimmed trajectory over 70% of the turn cap
VALUE_SEEDS = {
    "mobilegym": (
        "王小明",
        "李华",
        "周末聚餐",
        "项目周报",
        "体检预约",
        "下午三点",
        "上海虹桥",
        "128",
        "生日快乐",
        "读书笔记",
    ),
    "desktop": ("Quarterly review", "Maria Chen", "Budget 2027", "Lisbon", "42", "Release notes", "Team offsite"),
    "webharbor": ("Maria Chen", "Lisbon", "Blue running shoes", "42", "Weekend trip"),
}

Label = Literal["trainable", "reserve", "easy"]  # tries.label's outcomes for an admitted task
Ineligible = Literal["held_out", "deferred", "provisional", "unlaunchable", "stuck_not_run", "stuck", "saturated"]


class PlannerError(ValueError):
    pass


class Try(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    cell_id: str
    attempt: int = Field(ge=0)
    seed: int = Field(ge=0, lt=2**32)
    inventory_version: int
    status: Literal["pending", "accepted", "failed"] = "pending"
    signature: ChangeSignature | None = None
    summary: str | None = None
    label: Label | None = None  # the admitted task's `tries.label`, when the driver ran S4
    reason: str | None = None
    closed_seq: int | None = None  # the run's event number when the try closed


class CellBrief(BaseModel):
    """What the explorer is told about its cell: no seeds of other tasks, parents or learner traces (D5)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    try_id: str
    cell_id: str
    wording: str
    memory: tuple[str, ...]  # concrete changes already accepted in the cell, in the order they closed, newest last
    value_seeds: tuple[str, ...]
    depth_target: int
    goals: int = Field(default=1, ge=1, le=max(COMPOUND_GOALS))  # related changes asked for in the one episode


class PlannerState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = SCHEMA_VERSION
    run_seed: str
    splits: dict[str, Literal["train", "held_out"]]
    allow_provisional: bool
    compound_share: float = Field(default=0.0, ge=0.0, le=1.0)  # a state saved before compound tries had none
    base_digests: dict[str, str]  # substrate -> digest of the inventory the run started from
    inventories: dict[str, Inventory]
    tries: list[Try] = Field(default_factory=list)
    seq: int = 0  # events so far: closed tries and releases
    released_at: dict[str, int] = Field(default_factory=dict)  # cell -> the event number of its last release


def _check_label(label: str | None) -> None:
    if label is not None and label not in get_args(Label):
        raise PlannerError(f"an admitted task is labelled one of {get_args(Label)}, not {label!r}")


def try_seed(run_seed: str, cell: str, attempt: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{run_seed}\0{cell}\0{attempt}".encode()).digest()[:4], "big")


class Planner:
    def __init__(self, path: Path, state: PlannerState, launchable: Callable[[Cell], bool] | None = None):
        self.path = Path(path)
        self.state = state
        self.launchable = launchable or (lambda cell: True)  # the explorer's knowledge, not saved: code may change it
        self._lock = threading.Lock()

    @classmethod
    def open(
        cls,
        path: Path,
        inventories: list[Inventory],
        splits: dict[str, str],
        *,
        run_seed: str,
        allow_provisional: bool = False,
        compound_share: float | None = None,
        launchable: Callable[[Cell], bool] | None = None,
    ) -> "Planner":
        """Resume the run saved at `path`, refusing other inputs than it started from, or start one there; a new run's
        `compound_share` defaults to `COMPOUND_SHARE`, a resumed one keeps its saved share unless given another. A cell
        `launchable` says no to is never handed out."""
        path = Path(path)
        base = {inv.substrate: inv.digest() for inv in inventories}
        if len(base) != len(inventories):
            raise PlannerError("two inventories for one substrate")
        if path.exists():
            state = PlannerState.model_validate_json(path.read_text())
            if state.schema_version != SCHEMA_VERSION:
                raise PlannerError(f"{path} is planner state version {state.schema_version}, not {SCHEMA_VERSION}")
            cls._check_splits(state.splits, list(state.inventories.values()))
            given = {
                "run_seed": run_seed,
                "splits": splits,
                "allow_provisional": allow_provisional,
                "compound_share": state.compound_share if compound_share is None else compound_share,
                "base": base,
            }
            saved = {
                "run_seed": state.run_seed,
                "splits": state.splits,
                "allow_provisional": state.allow_provisional,
                "compound_share": state.compound_share,
                "base": state.base_digests,
            }
            if changed := [k for k in given if given[k] != saved[k]]:
                raise PlannerError(f"{path} was started with other {', '.join(changed)}")
            return cls(path, state, launchable)
        cls._check_splits(splits, inventories)
        state = PlannerState(
            run_seed=run_seed,
            splits=splits,
            allow_provisional=allow_provisional,
            compound_share=COMPOUND_SHARE if compound_share is None else compound_share,
            base_digests=base,
            inventories={inv.substrate: inv for inv in inventories},
        )
        planner = cls(path, state, launchable)
        planner._save()
        return planner

    @staticmethod
    def _check_splits(splits: dict[str, str], inventories: list[Inventory]) -> None:
        try:
            split_policy.check(splits, inventories)
        except split_policy.SplitPolicyError as e:
            raise PlannerError(str(e)) from e

    def _save(self) -> None:
        tmp = self.path.with_name(f".{self.path.name}.tmp")
        tmp.write_text(self.state.model_dump_json(indent=1))
        os.replace(tmp, self.path)

    def cells(self) -> list[Cell]:
        return [c for inv in self.state.inventories.values() for c in inv.cells]

    def _cell(self, cid: str) -> Cell:
        for c in self.cells():
            if c.id == cid:
                return c
        raise KeyError(cid)

    def _tries(self, cid: str) -> list[Try]:
        return [t for t in self.state.tries if t.cell_id == cid]

    def _try(self, try_id: str) -> tuple[int, Try]:
        for i, t in enumerate(self.state.tries):
            if t.id == try_id:
                return i, t
        raise KeyError(try_id)

    def _counts(self, cid: str) -> dict:
        tries = self._tries(cid)
        accepted = [t for t in tries if t.status == "accepted"]
        released = self.state.released_at.get(cid, 0)
        closed = sorted((t for t in tries if (t.closed_seq or 0) > released), key=lambda t: t.closed_seq)
        failures, stuck = 0, False
        for t in closed:
            failures = 0 if t.status == "accepted" else failures + 1
            stuck = stuck or failures >= STUCK_AFTER
        per_signature: dict[str, int] = {}
        for t in accepted:
            per_signature[t.signature] = per_signature.get(t.signature, 0) + 1
        labels = {k: sum(t.label == k for t in accepted) for k in ("trainable", "reserve", "easy")}
        return {
            "tries": len(tries),
            "pending": sum(t.status == "pending" for t in tries),
            "failures_in_a_row": failures,
            "stuck": stuck,
            "accepted": len(accepted),
            "distinct": len(per_signature),
            "most_instances": max(per_signature.values(), default=0),
            "labels": labels,
            "easy_only": labels["easy"] >= EASY_AFTER and labels["trainable"] == labels["reserve"] == 0,
        }

    def setup_stuck(self, cell: Cell) -> str | None:
        """The reason of the first `SETUP_STUCK_AFTER` setup failures in a row with one reason among the cell's app's
        tries closed after this cell's last release, in close order; once reached it holds until a release, whatever
        closes later (a try still in flight may succeed). None otherwise."""
        released = self.state.released_at.get(cell.id, 0)
        same_app = {c.id for c in self.cells() if (c.substrate, c.app) == (cell.substrate, cell.app)}
        closed = sorted(
            (t for t in self.state.tries if t.cell_id in same_app and (t.closed_seq or 0) > released),
            key=lambda t: t.closed_seq,
        )
        reason, run = None, 0
        for t in closed:
            setup = t.reason if t.status == "failed" and (t.reason or "").startswith(SETUP_PREFIX) else None
            run = run + 1 if setup is not None and setup == reason else int(setup is not None)
            reason = setup
            if run >= SETUP_STUCK_AFTER:
                return reason
        return None

    def ineligible(self, cell: Cell) -> Ineligible | None:
        if self.state.splits[cell.family] == "held_out":
            return "held_out"
        if cell.kind not in SUPPORTED_KINDS:
            return "deferred"
        if cell.basis == "provisional" and not self.state.allow_provisional:
            return "provisional"
        if not self.launchable(cell):
            return "unlaunchable"
        if self.setup_stuck(cell):
            return "stuck_not_run"
        n = self._counts(cell.id)
        if n["stuck"]:
            return "stuck"
        if n["most_instances"] >= SATURATED_AT:
            return "saturated"
        return None

    def next_try(self) -> tuple[Try, CellBrief] | None:
        """Hand out the next try, saved with its frozen seed before it is returned; None when no cell is eligible."""
        with self._lock:
            app_of = {c.id: (c.substrate, c.app) for c in self.cells()}
            app_tries: dict[tuple[str, str], int] = {}
            for t in self.state.tries:
                app_tries[app_of[t.cell_id]] = app_tries.get(app_of[t.cell_id], 0) + 1
            ranked = []
            for c in self.cells():
                if self.ineligible(c) is None:
                    n = self._counts(c.id)
                    key = (
                        n["easy_only"],
                        n["distinct"],
                        app_tries.get(app_of[c.id], 0),
                        n["pending"],
                        n["tries"],
                        self._rank(c.id),
                    )
                    ranked.append((key, c))
            if not ranked:
                return None
            cell = min(ranked, key=lambda r: r[0])[1]
            attempt = len(self._tries(cell.id))
            t = Try(
                id=f"{cell.id}@{attempt}",
                cell_id=cell.id,
                attempt=attempt,
                seed=try_seed(self.state.run_seed, cell.id, attempt),
                inventory_version=self.state.inventories[cell.substrate].version,
            )
            self.state.tries.append(t)
            self._save()
            return t, self._brief(cell, t)

    def _rank(self, cid: str) -> bytes:
        return hashlib.sha256(f"{self.state.run_seed}\0order\0{cid}".encode()).digest()

    def _brief(self, cell: Cell, t: Try) -> CellBrief:
        closed = sorted((x for x in self._tries(cell.id) if x.status == "accepted"), key=lambda x: x.closed_seq)
        accepted = [x.summary for x in closed if x.summary]
        distinct = self._counts(cell.id)["distinct"]
        pool = VALUE_SEEDS[cell.substrate]
        goals = self.goals(t)
        depth = DEPTHS[min(distinct + goals - 1, len(DEPTHS) - 1)]
        return CellBrief(
            try_id=t.id,
            cell_id=cell.id,
            wording=cell.wording,
            memory=tuple(accepted[-MEMORY_SIZE:]),
            value_seeds=tuple(random.Random(t.seed).sample(pool, N_VALUE_SEEDS)),
            depth_target=min(depth, int(TURN_CAPS[cell.substrate] * MAX_DEPTH_SHARE)),
            goals=goals,
        )

    def goals(self, t: Try) -> int:
        """1, or for a compound try 2 or 3: in any run of a cell's attempts the compound ones stay within one of
        ``compound_share`` of them (a low-discrepancy sequence started at a phase drawn from the run seed and cell),
        and how many changes is drawn from the try's seed."""
        share = self.state.compound_share
        phase = int.from_bytes(
            hashlib.sha256(f"{self.state.run_seed}\0compound\0{t.cell_id}".encode()).digest()[:4], "big"
        )
        u = phase / 2**32
        if int((t.attempt + 1) * share + u) == int(t.attempt * share + u):
            return 1
        return random.Random(f"{t.seed}\0goals").choice(COMPOUND_GOALS)

    def brief(self, try_id: str) -> CellBrief:
        """The brief of a try already handed out, as it reads now (its seed, and so its values, never change)."""
        _, t = self._try(try_id)
        return self._brief(self._cell(t.cell_id), t)

    def _close(self, try_id: str, **update) -> Try:
        with self._lock:
            i, t = self._try(try_id)
            if t.status != "pending":
                raise PlannerError(f"{try_id} is already {t.status}")
            self.state.seq += 1
            self.state.tries[i] = done = t.model_copy(update={**update, "closed_seq": self.state.seq})
            self._save()
            return done

    def accept(self, try_id: str, signature: ChangeSignature, summary: str, label: Label | None = None) -> Try:
        """Book an admitted task; `summary` is the concrete change, shown to later tries of the cell, and `label` its
        `tries.label`, which steers later picks away from a cell that yields only easy tasks."""
        if not signature:
            raise PlannerError("an accepted try needs its change signature")
        _check_label(label)
        return self._close(try_id, status="accepted", signature=signature, summary=summary, label=label)

    def relabel(self, try_id: str, label: Label) -> None:
        """The label of a try accepted without one, or under another, as the driver's saved result gives it."""
        if label is None:
            raise PlannerError("relabel takes an admitted task's label, not None")
        _check_label(label)
        with self._lock:
            i, t = self._try(try_id)
            if t.status != "accepted":
                raise PlannerError(f"{try_id} is {t.status}, not accepted")
            if t.label != label:
                self.state.tries[i] = t.model_copy(update={"label": label})
                self._save()

    def resign(self, try_id: str, signature: ChangeSignature) -> None:
        """An accepted try's signature as a later key version computes it, so saturation counts it with new tries."""
        with self._lock:
            i, t = self._try(try_id)
            if t.status == "accepted" and t.signature != signature:
                self.state.tries[i] = t.model_copy(update={"signature": signature})
                self._save()

    def fail(self, try_id: str, reason: str) -> Try:
        return self._close(try_id, status="failed", reason=reason)

    def release_stuck(self, cid: str) -> None:
        """A human reviewed a stuck cell: tries closed before now no longer count toward `STUCK_AFTER`, nor its app's
        toward `SETUP_STUCK_AFTER`."""
        with self._lock:
            self._cell(cid)
            self.state.seq += 1
            self.state.released_at[cid] = self.state.seq
            self._save()

    def add_operation(
        self,
        *,
        try_id: str,
        substrate: str,
        family: str,
        app: str,
        app_name: str,
        operation: Operation,
        kind: CellKind = "edit",
    ) -> Cell:
        """Record an operation a try reached: a new cell in the next inventory version, or a provisional cell made
        demonstrated; a demonstrated cell already listed is returned as it is."""
        with self._lock:
            self._try(try_id)
            inv = self.state.inventories[substrate]
            if family not in self.state.splits:
                raise PlannerError(f"family {family!r} has no split in the split policy")
            cid = cell_id(substrate, family, app, operation, kind)
            evidence = Evidence(source="explorer", ref=try_id)
            if not inv.has(cid):
                cell = Cell(
                    substrate=substrate,
                    family=family,
                    app=app,
                    app_name=app_name,
                    operation=operation,
                    kind=kind,
                    evidence=(evidence,),
                    added_in=inv.version + 1,
                )
                inv = inv.with_cell(cell, reason=f"reached by {try_id}")
            elif inv.cell(cid).basis == "provisional":
                inv = inv.demonstrated(cid, evidence, reason=f"reached by {try_id}")
            else:
                return inv.cell(cid)
            self.state.inventories[substrate] = inv
            self._save()
            return inv.cell(cid)

    def report(self) -> dict:
        """Supported (demonstrated, train, built kind), attempted, accepted and stuck cells apart; provisional cells
        and their probe tries are counted on their own; every cell's counts and status."""
        cells, supported, provisional, not_run = {}, [], [], {}
        for c in self.cells():
            cells[c.id] = {"status": self.ineligible(c) or "open", **self._counts(c.id)}
            if why := self.setup_stuck(c):  # whatever its status, as an unlaunchable cell's tries show why
                not_run[c.id] = why
            if self.state.splits[c.family] == "train" and c.kind in SUPPORTED_KINDS and self.launchable(c):
                (supported if c.basis == "demonstrated" else provisional).append(c.id)
        by_status: dict[str, list[str]] = {}
        for i, v in cells.items():
            by_status.setdefault(v["status"], []).append(i)
        return {
            "inventory_versions": {s: inv.version for s, inv in self.state.inventories.items()},
            "supported": len(supported),
            "attempted": sum(cells[i]["tries"] > 0 for i in supported),
            "accepted": sum(cells[i]["accepted"] > 0 for i in supported),
            "stuck": sorted(i for i in by_status.get("stuck", []) if i in supported),
            "saturated": sorted(by_status.get("saturated", [])),
            "stuck_not_run": dict(sorted(not_run.items())),  # cell -> the setup reason, whatever the cell's status
            "easy_only": sorted(i for i, v in cells.items() if v["easy_only"]),
            "labels_by_cell": {i: v["labels"] for i, v in cells.items() if any(v["labels"].values())},
            "provisional": {
                "cells": len(provisional),
                "attempted": sum(cells[i]["tries"] > 0 for i in provisional),
                "stuck": sorted(i for i in by_status.get("stuck", []) if i in provisional),
            },
            "not_supported": {s: len(by_status.get(s, [])) for s in ("held_out", "deferred", "unlaunchable")},
            "tries": {s: sum(t.status == s for t in self.state.tries) for s in ("pending", "accepted", "failed")},
            "cells": cells,
        }
