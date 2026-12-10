"""An in-memory key-value "app" substrate; its scripts and verifiers are JSON data, so no generated code ever runs."""

import copy
import json
import re
import threading
from typing import Any

from examples.experimental.cua_synth.record import Candidate, Script, TaskRecord, Verdict
from examples.experimental.cua_synth.substrate import InfraError, ScriptResult, Slot, World, WorldContext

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


def instruction_for(ops: list[dict], phrases: dict[int, str] | None = None) -> str:
    """The templated instruction for kv ops, one sentence per op, each path a JSON array so keys holding "/" stay
    unambiguous; `phrases[i]` stands in for op i's value."""
    said = []
    for i, op in enumerate(ops):
        where = json.dumps(op["path"], ensure_ascii=False)
        if op["op"] == "set":
            value = (phrases or {}).get(i) or json.dumps(op["value"], ensure_ascii=False)
            said.append(f"Set {where} to {value}.")
        else:
            said.append(f"Delete {where}.")
    return " ".join(said)


def checks(*conditions: dict, partial_credit: bool = False) -> Script:
    return Script(lang="kv-checks", source=json.dumps({"conditions": conditions, "partial_credit": partial_credit}))


class FakeSubstrate:
    name = "fake"

    def __init__(self, worlds: dict[str, tuple[str, dict]] | None = None, *, infra_faults: int = 0):
        self.worlds = worlds or _WORLDS
        self.infra_faults = infra_faults
        self.opened = self.closed = self.resets = 0
        self._lock = threading.Lock()

    def _maybe_fail(self) -> None:
        with self._lock:
            fail = self.infra_faults > 0
            self.infra_faults -= fail
        if fail:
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
            app_paths={family: ["start_state"]},
            script_api=SCRIPT_API,
        )

    def open(self, world_id: str) -> dict:
        self._maybe_fail()
        with self._lock:
            self.opened += 1
        return {"world_id": world_id, "state": None, "initial": None}

    def reset(self, session: dict, record: TaskRecord) -> None:
        self._maybe_fail()
        with self._lock:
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
        with self._lock:
            self.closed += 1

    def slots(self, record: TaskRecord) -> list[Slot]:
        """Each write of the oracle, and for each `set` op the record it writes and its value, offered only where the
        instruction is the template rendered from the ops (`instruction_for`) and that id or value occurs nowhere in
        the scripts but at its own position (path fields for the id; that op's value and the verifier's `equals` on
        that path for the value)."""
        if (record.oracle.lang, record.verifier.lang) != ("kv-ops", "kv-checks") or any(
            p.script.lang != "kv-ops" for p in record.probes
        ):
            return []
        start, task, found = self.worlds[record.world_id][1], _Task.of(record), []
        templated = record.instruction == instruction_for(task.ops)
        for i, op in enumerate(task.ops):
            path, app = op["path"], self._app_of(record.world_id, op["path"])
            found.append(Slot(name=f"write{i}", kind="write", app=app, current=json.dumps(path, ensure_ascii=False)))
            if op.get("op") != "set" or not templated:
                continue
            rid, prefix = str(path[-2]) if len(path) >= 3 else None, path[:-2]
            parent = _get(start, prefix) if rid is not None else _MISSING
            if isinstance(parent, dict) and isinstance(parent.get(rid), dict) and task.entity_only_at(rid, prefix):
                collection = ["start_state", *prefix]
                found.append(Slot(name=f"entity{i}", kind="entity", app=app, collection=collection, current=rid))
            value = op.get("value")
            if isinstance(value, (str, int)) and not isinstance(value, bool) and task.value_only_at(str(value), path):
                found.append(Slot(name=f"value{i}", kind="value", app=app, current=str(value)))
        return found

    def _app_of(self, world_id: str, path: list) -> str | None:
        """The app whose `app_paths` entry (under "start_state") is the longest prefix of `path`."""
        owned = [(len(p), a) for a, p in self.world_context(world_id).app_paths.items() if path[: len(p) - 1] == p[1:]]
        return max(owned)[1] if owned else None

    def fill(
        self, record: TaskRecord, values: dict[str, str], phrases: dict[str, str] | None = None
    ) -> Candidate | None:
        """Rebind slots structurally (entity: path fields through that record; value: that op's value and the
        verifier's `equals` on its path) and render the instruction again from the rebound ops, `phrases[name]` in
        place of a value. None when a new id or value already occurs anywhere in the task."""
        slots, task = {s.name: s for s in self.slots(record)}, _Task.of(record)
        fillable = {n for n, s in slots.items() if s.kind != "write"}
        if not values or not set(values) <= fillable or any(task.mentions(new) for new in values.values()):
            return None
        said = {}
        for name, new in values.items():
            slot = slots[name]
            if slot.kind == "entity":
                task.move_record(slot.collection[1:], slot.current, new)
            else:
                i = int(name.removeprefix("value"))
                task.set_value(task.ops[i]["path"], slot.current, new)
                if name in (phrases or {}):
                    said[i] = phrases[name]
        task.instruction = instruction_for(task.ops, said)
        return task.candidate(record)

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


def _token(ident: str) -> re.Pattern:
    return re.compile(rf"(?<![\w-]){re.escape(ident)}(?![\w-])", re.IGNORECASE)


class _Task:
    """A kv task's instruction and parsed scripts; path fields are `op.path`, `condition.path` and `only_changed`."""

    def __init__(self, instruction: str, ops: list, spec: dict, probes: list[list]):
        self.instruction, self.ops, self.spec, self.probes = instruction, ops, spec, probes

    @classmethod
    def of(cls, record: TaskRecord) -> "_Task":
        probes = [json.loads(p.script.source) for p in record.probes]
        return cls(record.instruction, json.loads(record.oracle.source), json.loads(record.verifier.source), probes)

    def _op_lists(self) -> list[list]:
        return [self.ops, *self.probes]

    def paths(self) -> list[list]:
        conds = self.spec["conditions"]
        return [
            *(op["path"] for ops in self._op_lists() for op in ops if "path" in op),
            *(c["path"] for c in conds if "path" in c),
            *(p for c in conds for p in c.get("only_changed", [])),
        ]

    def data(self, skip_value_at: list | None = None) -> list[str]:
        """Every key and scalar outside path fields (and the value written or expected at `skip_value_at`), parsed."""
        ops = [[{k: v for k, v in op.items() if k != "path" and not (k == "value" and op.get("path") == skip_value_at)}
                for op in ops] for ops in self._op_lists()]  # fmt: skip
        conds = [
            {k: v for k, v in c.items() if k not in ("path", "only_changed") and not (k == "equals" and c.get("path") == skip_value_at)}
            for c in self.spec["conditions"]
        ]  # fmt: skip
        return _strings([ops, conds, {k: v for k, v in self.spec.items() if k != "conditions"}])

    def path_elements(self) -> list[str]:
        return [str(e) for p in self.paths() for e in p]

    def mentions(self, text: str) -> bool:
        pattern = _token(text)
        return any(pattern.search(t) for t in [self.instruction, *self.data(), *self.path_elements()])

    def entity_only_at(self, rid: str, prefix: list) -> bool:
        n, pattern = len(prefix), _token(rid)
        in_paths = [(p, j) for p in self.paths() for j, e in enumerate(p) if pattern.search(str(e))]
        only_there = all(j == n and p[:n] == prefix and str(p[n]) == rid for p, j in in_paths)
        in_data = any(pattern.search(t) for t in self.data())
        return only_there and not in_data

    def value_only_at(self, value: str, path: list) -> bool:
        pattern = _token(value)
        expected = any(c.get("path") == path and str(c.get("equals")) == value for c in self.spec["conditions"])
        elsewhere = any(pattern.search(t) for t in [*self.data(skip_value_at=path), *self.path_elements()])
        return expected and not elsewhere

    def move_record(self, prefix: list, old: str, new: str) -> None:
        n = len(prefix)
        for p in self.paths():
            if len(p) > n and p[:n] == prefix and str(p[n]) == old:
                p[n] = new

    def set_value(self, path: list, old: str, new: str) -> None:
        for op in (op for ops in self._op_lists() for op in ops):
            if op.get("path") == path and str(op.get("value")) == old:
                op["value"] = _typed(new, op["value"])
        for c in self.spec["conditions"]:
            if c.get("path") == path and str(c.get("equals")) == old:
                c["equals"] = _typed(new, c["equals"])

    def candidate(self, record: TaskRecord) -> Candidate:
        return Candidate(
            instruction=self.instruction,
            verifier=Script(lang="kv-checks", source=json.dumps(self.spec)),
            oracle=Script(lang="kv-ops", source=json.dumps(self.ops)),
            probes=[
                p.model_copy(update={"script": Script(lang="kv-ops", source=json.dumps(ops))})
                for p, ops in zip(record.probes, self.probes, strict=True)
            ],
            reset=record.reset,
        )


def _strings(node: Any) -> list[str]:
    """Every dict key and scalar in a parsed JSON value, as text."""
    if isinstance(node, dict):
        return [str(k) for k in node] + [t for v in node.values() for t in _strings(v)]
    if isinstance(node, list):
        return [t for v in node for t in _strings(v)]
    return [] if node is None else [str(node)]


def _typed(new: str, like: Any) -> Any:
    return int(new) if isinstance(like, int) and new.lstrip("-").isdigit() else new
