"""An in-memory key-value "app" substrate; its scripts and verifiers are JSON data, so no generated code ever runs."""

import copy
import json
from typing import Any

from examples.experimental.cua_synth.record import Script, TaskRecord, Verdict
from examples.experimental.cua_synth.substrate import InfraError, ScriptResult, World, WorldContext

_WORLDS: dict[str, tuple[str, dict]] = {
    "crm-a": (
        "crm",
        {"contacts": {"alice": {"phone": "111", "city": "Paris"}, "bob": {"phone": "222", "city": "Oslo"}}},
    ),
    "crm-b": (
        "crm",
        {"contacts": {"carol": {"phone": "333", "city": "Rome"}, "dan": {"phone": "444", "city": "Lima"}}},
    ),
    "shop-a": ("shop", {"items": {"apple": {"price": 3, "stock": 10}, "pear": {"price": 4, "stock": 0}}}),
    "shop-b": ("shop", {"items": {"tea": {"price": 6, "stock": 2}, "milk": {"price": 2, "stock": 9}}}),
    "notes-a": ("notes", {"notes": {"todo": "buy milk", "ideas": ""}}),
    "mail-a": ("mail", {"inbox": [{"from": "eve", "subject": "hi", "read": False}], "drafts": []}),
}

SCRIPT_API = """Scripts are JSON data; no code runs.
Oracle and probe scripts: lang "kv-ops", source a JSON list of operations applied in order:
  {"op": "set", "path": ["contacts", "alice", "phone"], "value": "999"}   or   {"op": "delete", "path": [...]}
The verifier: lang "kv-checks", source a JSON object {"conditions": [...], "partial_credit": false}, each condition one of:
  {"path": [...], "equals": v}            the value at path equals v
  {"path": [...], "unchanged": true}      the value at path (or its absence) is as in the start state
  {"changed": true}                       anything differs from the start state
  {"only_changed": [[...], ...]}          nothing outside these paths differs from the start state (allow a whole list to let it grow)
Score is 1 when every condition holds, else 0; with partial_credit it is the fraction that hold. Success is score 1."""

_MISSING = object()


def set_ops(*assignments: tuple[list, Any]) -> Script:
    return Script(lang="kv-ops", source=json.dumps([{"op": "set", "path": p, "value": v} for p, v in assignments]))


def checks(*conditions: dict, partial_credit: bool = False) -> Script:
    return Script(lang="kv-checks", source=json.dumps({"conditions": conditions, "partial_credit": partial_credit}))


class FakeSubstrate:
    name = "fake"

    def __init__(self, worlds: dict[str, tuple[str, dict]] | None = None, *, infra_faults: int = 0):
        self.worlds = worlds or _WORLDS
        self.infra_faults = infra_faults
        self.opened = self.closed = self.resets = 0

    def _maybe_fail(self) -> None:
        if self.infra_faults > 0:
            self.infra_faults -= 1
            raise InfraError("injected infra fault")

    def list_worlds(self) -> list[World]:
        return [World(id=w, family=fam) for w, (fam, _) in self.worlds.items()]

    def world_context(self, world_id: str) -> WorldContext:
        family, start = self.worlds[world_id]
        return WorldContext(
            world=World(id=world_id, family=family),
            description=f"A {family} app whose whole state is one JSON object.",
            state_schema={"start_state": start},
            apps=[family],
            script_api=SCRIPT_API,
        )

    def open(self, world_id: str) -> dict:
        self._maybe_fail()
        self.opened += 1
        return {"world_id": world_id, "state": None, "initial": None}

    def reset(self, session: dict, record: TaskRecord) -> None:
        self._maybe_fail()
        self.resets += 1
        state = {**copy.deepcopy(self.worlds[session["world_id"]][1]), **copy.deepcopy(record.reset)}
        session["state"], session["initial"] = state, copy.deepcopy(state)

    def run_script(self, session: dict, script: Script) -> ScriptResult:
        self._maybe_fail()
        try:
            for op in _load(script, "kv-ops"):
                _apply(session["state"], op)
        except Exception as e:
            return ScriptResult(ok=False, details={"error": repr(e)})
        return ScriptResult(ok=True)

    def verify(self, session: dict, record: TaskRecord) -> Verdict:
        self._maybe_fail()
        try:
            spec = _load(record.verifier, "kv-checks")
            held = [_holds(c, session["state"], session["initial"]) for c in spec["conditions"]]
            fraction = sum(held) / len(held) if held else 1.0
            score = fraction if spec.get("partial_credit") else float(all(held))
            return Verdict(score=score, success=score == 1.0, details={"held": held})
        except Exception as e:
            return Verdict(error=repr(e))

    def close(self, session: dict) -> None:
        self.closed += 1

    def to_native(self, record: TaskRecord) -> dict:
        return {
            "task_id": record.id,
            "world": record.world_id,
            "prompt": record.instruction,
            "reset": record.reset,
            "verifier": json.loads(record.verifier.source),
        }


def _load(script: Script, lang: str):
    if script.lang != lang:
        raise ValueError(f"expected lang {lang!r}, got {script.lang!r}")
    return json.loads(script.source)


def _get(node, path: list):
    for key in path:
        if isinstance(node, dict) and key in node:
            node = node[key]
        elif isinstance(node, list) and isinstance(key, int) and -len(node) <= key < len(node):
            node = node[key]
        else:
            return _MISSING
    return node


def _apply(state: dict, op: dict) -> None:
    *parents, leaf = op["path"]
    target = _get(state, parents)
    if not isinstance(target, (dict, list)):
        raise KeyError(f"no container at {parents}")
    if op["op"] == "set":
        target[leaf] = op["value"]
    elif op["op"] == "delete":
        del target[leaf]
    else:
        raise ValueError(f"unknown op {op['op']!r}")


def _without(state: dict, paths: list[list]) -> dict:
    """Drop allowed dict keys and blank allowed list slots in place, so other list indexes keep their positions."""
    state = copy.deepcopy(state)
    for *parents, leaf in paths:
        parent = _get(state, parents)
        if isinstance(parent, dict):
            parent.pop(leaf, None)
        elif isinstance(parent, list) and _get(parent, [leaf]) is not _MISSING:
            parent[leaf] = None
    return state


def _holds(cond: dict, state: dict, initial: dict) -> bool:
    if "equals" in cond:
        return _get(state, cond["path"]) == cond["equals"]
    if cond.get("unchanged"):
        return _get(state, cond["path"]) == _get(initial, cond["path"])
    if cond.get("changed"):
        return state != initial
    if "only_changed" in cond:
        return _without(state, cond["only_changed"]) == _without(initial, cond["only_changed"])
    raise ValueError(f"unknown condition {cond}")
