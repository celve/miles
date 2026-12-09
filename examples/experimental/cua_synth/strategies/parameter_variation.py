"""Parameter variation (MobileGym-style): rebind an existing task's entity or value to another real record in its world."""

import json
import random
from collections.abc import Iterator
from pathlib import Path

from examples.experimental.cua_synth.record import Candidate, Probe, Script, TaskRecord
from examples.experimental.cua_synth.strategies.common import PlannedRequest, cycle, entity_sets, mentions, plan_line
from examples.experimental.cua_synth.strategy import candidate_prompt
from examples.experimental.cua_synth.substrate import Substrate, World, WorldContext
from pydantic import BaseModel


class Parent(BaseModel):
    """An existing task to vary: a gated record, or only an instruction from the world's examples."""

    id: str
    world_id: str
    instruction: str
    verifier: Script | None = None
    oracle: Script | None = None
    probes: list[Probe] = []

    def text(self) -> str:
        scripts = [s.source for s in (self.verifier, self.oracle) if s is not None]
        return "\n".join([self.instruction, *scripts])


def load_parents(paths: list[str]) -> list[Parent]:
    """Train-split `TaskRecord`s from JSONL files (an admitted.jsonl, or re-admitted upstream tasks)."""
    parents = []
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if line.strip():
                rec = TaskRecord.model_validate_json(line)
                if rec.split == "train":
                    fields = rec.model_dump(include={"id", "world_id", "instruction", "verifier", "oracle", "probes"})
                    parents.append(Parent(**fields))
    return parents


def rebinds(ctx: WorldContext, parent: Parent) -> list[dict]:
    """Each (collection, entity the parent names, sibling it does not) in the world's state, as a rebind plan."""
    text = parent.text()
    found = []
    for path, ids in entity_sets(ctx.state_schema):
        named = [i for i in ids if len(i) >= 3 and mentions(text, i)]
        if named:
            found += [{"collection": path, "from": named[0], "to": i} for i in ids if i not in named]
    return found


class ParameterVariation:
    name = "parameter_variation"
    train_only = True

    def __init__(self, parents: list[str] | str | None = None, use_examples: bool = True):
        paths = [parents] if isinstance(parents, str) else list(parents or [])
        self._loaded = load_parents(paths)
        self._use_examples = use_examples
        self._by_id: dict[str, Parent] = {}

    def requests(
        self, substrate: Substrate, worlds: list[World], count: int, rng: random.Random
    ) -> Iterator[PlannedRequest]:
        contexts = {w.id: substrate.world_context(w.id) for w in worlds}
        parents = [p for p in self._loaded if p.world_id in contexts]
        if self._use_examples:
            parents += [
                Parent(id=f"{w}#example{i}", world_id=w, instruction=ex)
                for w, ctx in contexts.items()
                for i, ex in enumerate(ctx.example_tasks)
            ]
        if not parents:
            raise ValueError("parameter_variation found no parent task on a train world")
        self._by_id = {p.id: p for p in parents}
        jobs = [(p, rb) for p in parents for rb in rebinds(contexts[p.world_id], p) or [None]]
        for parent, rebind in cycle(jobs, count, rng):
            plan = {"world_id": parent.world_id, "parent": parent.id, "rebind": rebind}
            messages = candidate_prompt(contexts[parent.world_id], _ask(parent, rebind) + "\n\n" + plan_line(plan))
            yield PlannedRequest(
                world_id=parent.world_id, messages=messages, strategy=self.name, parent_task=parent.id, plan=plan
            )

    def screen(self, request: PlannedRequest, candidate: Candidate) -> str | None:
        parent = self._by_id[request.parent_task]
        if candidate.instruction.strip() == parent.instruction.strip():
            return "unchanged_parent"
        if parent.verifier is not None and candidate.verifier == parent.verifier:
            return "verifier_not_regenerated"
        rebind = request.plan.get("rebind")
        if rebind is not None:
            if not any(mentions(s.source, rebind["to"]) for s in (candidate.verifier, candidate.oracle)):
                return "rebind_target_missing"
            if not any(p.kind == "wrong_entity" for p in candidate.probes):
                return "no_wrong_entity_probe"
        return None


def _ask(parent: Parent, rebind: dict | None) -> str:
    shown = parent.model_dump(exclude={"id", "world_id"}, exclude_none=True)
    head = f"Here is an existing task in this world:\n{json.dumps(shown, indent=1)}\n\n"
    if rebind is not None:
        what = (
            f"Write a parameter variation of it: keep what it asks the agent to do, but rebind it from {rebind['from']!r} "
            f"to {rebind['to']!r}, another real record of the collection at {rebind['collection']} in the world state "
            f"above. Every value the task uses must come from {rebind['to']!r}'s real record, not {rebind['from']!r}'s. "
            f"Include a wrong_entity probe that does the task on {rebind['from']!r} instead."
        )
    else:
        what = (
            "Write a parameter variation of it: keep what it asks the agent to do, but rebind its entity or target "
            "value to a different real record or value that exists in the world state above. Include a wrong_entity "
            "or wrong_value probe that does the original task unchanged."
        )
    return (
        head
        + what
        + " Regenerate the verifier, oracle and probes for the new binding; copy nothing that belonged to the old one."
    )
