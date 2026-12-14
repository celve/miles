"""The contract each substrate adapter (Harbor worlds, desktop, browser-page, the fake) implements."""

import json
from typing import Any, Literal, Protocol

from examples.experimental.cua_synth.record import Script, TaskRecord, Verdict
from pydantic import BaseModel, Field


class InfraError(Exception):
    """The world, sandbox or transport failed; the gate retries it and never counts it against the candidate."""


class CandidateError(Exception):
    """The candidate's own record (its reset, script or verifier) cannot be set up or run; the gate rejects it at once
    and never retries it."""


class World(BaseModel):
    id: str
    family: str


class WorldContext(BaseModel):
    """Everything a generator sees about one world: what exists in it and how scripts reach it."""

    world: World
    description: str
    state_schema: dict[str, Any] = Field(default_factory=dict)
    apps: list[str] = Field(default_factory=list)
    app_paths: dict[str, list] = Field(
        default_factory=dict
    )  # each app's part of state_schema, where the adapter knows it
    files: list[str] = Field(default_factory=list)
    example_tasks: list[str] = Field(default_factory=list)
    script_api: str = ""

    def shown(self) -> str:
        """The context as a generator's prompt shows it, ``script_api`` aside."""
        return json.dumps(self.model_dump(exclude={"script_api"}), indent=1, ensure_ascii=False)


class Slot(BaseModel):
    """A position in a record's scripts a strategy may rebind: a record id (`entity`, among the siblings at
    `collection` in `state_schema`) or a written value (`value`), in app `app`; `write` marks each write the oracle
    makes, in its app, and is never filled."""

    name: str
    kind: Literal["entity", "value", "write"]
    app: str | None = None
    collection: list = Field(default_factory=list)
    current: str


class ScriptResult(BaseModel):
    """`ok=False` means the oracle or probe script itself failed, which rejects the candidate."""

    ok: bool
    details: dict[str, Any] = Field(default_factory=dict)


class Substrate(Protocol):
    """Every method may raise `InfraError`, and `CandidateError` for a fault in the record itself; anything else a
    method raises is treated as infra by the gate.
    With `--concurrency N` the runner calls these from up to N threads at once, each gate on its own session.

    Optional, for structural variants: `slots(record) -> list[Slot]` and `fill(record, values, phrases) -> Candidate |
    None`, which rebinds the named slots in the instruction (writing `phrases[name]` there when given) and every script,
    or returns None when it cannot do so unambiguously.
    """

    name: str

    def list_worlds(self) -> list[World]: ...

    def world_context(self, world_id: str) -> WorldContext: ...

    def open(self, world_id: str) -> Any:
        """Return a session handle the other calls take."""

    def reset(self, session: Any, record: TaskRecord) -> None:
        """Put the world in the task's start state: the world's frozen start plus `record.reset`."""

    def run_script(self, session: Any, script: Script) -> ScriptResult: ...

    def verify(self, session: Any, record: TaskRecord) -> Verdict: ...

    def close(self, session: Any) -> None: ...

    def to_native(self, record: TaskRecord) -> dict[str, Any]:
        """The task as this substrate's existing Miles agent function loads it."""
