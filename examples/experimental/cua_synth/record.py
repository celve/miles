"""The unified task record every substrate emits, and the generator candidate it is built from."""

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, Field

SCHEMA_VERSION = 1
NEAR_MISS_KINDS = ("requirement", "edit_not_create", "other_entity", "contains_expected", "forbidden_format")
PROBE_KINDS = ("wrong_entity", "wrong_value", "partial", "unrelated_write", "other", *NEAR_MISS_KINDS)


class Script(BaseModel):
    """Code or a substrate-native spec; `lang` says which interpreter the substrate runs it with."""

    lang: str
    source: str


class Probe(BaseModel):
    """A script that leaves a plausibly-wrong end state the verifier must not accept."""

    name: str
    kind: Literal[PROBE_KINDS]
    script: Script
    requirement_id: str | None = None  # for a near miss: the id of the one requirement this state breaks
    requirement: str | None = None  # that requirement's text


class Candidate(BaseModel):
    """What a generator returns for one world; the schema it is validated against."""

    instruction: str = Field(min_length=1)
    verifier: Script
    oracle: Script
    probes: list[Probe] = Field(default_factory=list)
    reset: dict[str, Any] = Field(default_factory=dict)
    requirements: list[str] = Field(default_factory=list)


class Provenance(BaseModel):
    """`binding` says how a variant of `parent_task` was made: "structural" (the substrate's `fill`) or "model"."""

    strategy: str
    parent_task: str | None = None
    binding: str | None = None
    generator_model: str | None = None
    prompt_hash: str | None = None
    call_id: str | None = None  # the generating call's row in the run's calls.jsonl


class Verdict(BaseModel):
    """One verifier run; `error` set means the verifier itself failed on this state."""

    score: float = 0.0
    success: bool = False
    details: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class Check(BaseModel):
    name: str
    passed: bool
    score: float | None = None
    success: bool | None = None
    attempts: int = 1
    details: dict[str, Any] = Field(default_factory=dict)


class GateResult(BaseModel):
    status: Literal["admitted", "rejected", "aborted"]
    reason: str | None = None
    checks: list[Check] = Field(default_factory=list)


class TaskRecord(BaseModel):
    schema_version: int = SCHEMA_VERSION
    id: str
    substrate: str
    world_id: str
    world_family: str
    split: Literal["train", "held_out"]
    instruction: str
    reset: dict[str, Any] = Field(default_factory=dict)
    verifier: Script
    oracle: Script
    probes: list[Probe] = Field(default_factory=list)
    requirements: list[str] = Field(default_factory=list)
    near_misses: list[Probe] = Field(default_factory=list)  # written by the adversarial call, never by the generator
    provenance: Provenance
    gate: GateResult | None = None
    native: dict[str, Any] | None = None

    @classmethod
    def from_candidate(
        cls, cand: Candidate, *, substrate: str, world_id: str, world_family: str, split: str, provenance: Provenance
    ) -> "TaskRecord":
        body = json.dumps([world_id, cand.instruction, cand.verifier.model_dump(), cand.reset], sort_keys=True)
        digest = hashlib.sha256(body.encode()).hexdigest()[:12]
        return cls(
            id=f"{substrate}-{world_id}-{digest}",
            substrate=substrate,
            world_id=world_id,
            world_family=world_family,
            split=split,
            provenance=provenance,
            **cand.model_dump(),
        )

    def to_jsonl(self) -> str:
        return self.model_dump_json(exclude_none=False)
