"""Parameter variation (MobileGym-style): an existing task's record rebound to a sibling record in the same world.

No model writes the variant. The parent's record id is substituted literally in its instruction, verifier, oracle and
probes, so the variant does the parent's operation on the new record, and the gate proves it still holds there.
"""

import random
from collections.abc import Iterator
from pathlib import Path

from examples.experimental.cua_synth.record import Candidate, Probe, Script, TaskRecord
from examples.experimental.cua_synth.strategies.common import PlannedRequest, cycle, entity_sets, mentions, substitute
from examples.experimental.cua_synth.substrate import Substrate, World, WorldContext


def load_parents(paths: list[str]) -> list[TaskRecord]:
    """Gated train-split `TaskRecord`s from JSONL files (an admitted.jsonl, or re-admitted upstream tasks)."""
    parents = []
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if line.strip():
                rec = TaskRecord.model_validate_json(line)
                if rec.split == "train":
                    parents.append(rec)
    return parents


def rebinds(ctx: WorldContext, parent: TaskRecord) -> list[dict]:
    """Each sibling a parent's record can move to: the old id is in its oracle and verifier, the new id nowhere."""
    scripts = (parent.oracle.source, parent.verifier.source)
    everything = "\n".join([parent.instruction, *scripts, *(p.script.source for p in parent.probes)])
    found = []
    for path, ids in entity_sets(ctx.state_schema):
        bound = [i for i in ids if len(i) >= 3 and all(mentions(s, i) for s in scripts)]
        if len(bound) == 1:
            found += [
                {"collection": path, "from": bound[0], "to": i}
                for i in ids
                if i != bound[0] and len(i) >= 3 and not mentions(everything, i)
            ]
    return found


def rebind(parent: TaskRecord, old: str, new: str) -> Candidate:
    """The parent with `old` replaced by `new` everywhere, plus the parent's own oracle as a wrong-entity probe."""
    probes = [p.model_copy(update={"script": _sub(p.script, old, new)}) for p in parent.probes]
    original = Probe(name=f"original_{old}"[:60], kind="wrong_entity", script=parent.oracle)
    return Candidate(
        instruction=substitute(parent.instruction, old, new),
        verifier=_sub(parent.verifier, old, new),
        oracle=_sub(parent.oracle, old, new),
        probes=[*probes, original],
        reset=parent.reset,
    )


def _sub(script: Script, old: str, new: str) -> Script:
    return script.model_copy(update={"source": substitute(script.source, old, new)})


class ParameterVariation:
    name = "parameter_variation"

    def __init__(self, parents: list[str] | str):
        self._loaded = load_parents([parents] if isinstance(parents, str) else list(parents))

    def requests(
        self, substrate: Substrate, worlds: list[World], count: int, rng: random.Random
    ) -> Iterator[PlannedRequest]:
        contexts = {w.id: substrate.world_context(w.id) for w in worlds}
        jobs = [(p, rb) for p in self._loaded if p.world_id in contexts for rb in rebinds(contexts[p.world_id], p)]
        if not jobs:
            raise ValueError("parameter_variation found no train-world parent whose record has a rebindable sibling")
        for parent, rb in cycle(jobs, count, rng):
            yield PlannedRequest(
                world_id=parent.world_id,
                messages=[],
                strategy=self.name,
                parent_task=parent.id,
                plan={"world_id": parent.world_id, "parent": parent.id, "rebind": rb},
                candidate=rebind(parent, rb["from"], rb["to"]),
            )
