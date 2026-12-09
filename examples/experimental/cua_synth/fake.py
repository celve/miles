"""An in-memory key-value "app" substrate for CPU tests; it `exec`s scripts in-process, so feed it only trusted code."""

import copy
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

SCRIPT_API = (
    "Scripts are Python (lang 'python'). Oracle and probe scripts mutate the dict `state` in place. "
    "The verifier defines `verify(state, initial)` returning a score in [0, 1], or (score, success); "
    "success defaults to score == 1. `initial` is the task's start state."
)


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
            exec(_python(script), {"state": session["state"]})
        except Exception as e:
            return ScriptResult(ok=False, details={"error": repr(e)})
        return ScriptResult(ok=True)

    def verify(self, session: dict, record: TaskRecord) -> Verdict:
        self._maybe_fail()
        scope: dict[str, Any] = {}
        try:
            exec(_python(record.verifier), scope)
            out = scope["verify"](copy.deepcopy(session["state"]), copy.deepcopy(session["initial"]))
            score, success = out if isinstance(out, tuple) else (float(out), float(out) == 1.0)
        except Exception as e:
            return Verdict(error=repr(e))
        return Verdict(score=score, success=success)

    def close(self, session: dict) -> None:
        self.closed += 1

    def to_native(self, record: TaskRecord) -> dict:
        return {
            "task_id": record.id,
            "world": record.world_id,
            "prompt": record.instruction,
            "reset": record.reset,
            "verifier": record.verifier.source,
        }


def _python(script: Script) -> str:
    if script.lang != "python":
        raise ValueError(f"the fake substrate runs only python scripts, got {script.lang!r}")
    return script.source
