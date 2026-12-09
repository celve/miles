"""Parameter variation (MobileGym-style): an existing task's record rebound to a sibling record in the same world.

No model writes the variant. The parent's record id is substituted literally in its instruction, verifier, oracle and
probes, and only where both ids are unambiguous in the world state, so the variant does the parent's operation on the
new record; the gate then proves it holds there.
"""

import random
from collections.abc import Iterator

from examples.experimental.cua_synth.record import Candidate, Probe, TaskRecord
from examples.experimental.cua_synth.strategies.common import (
    PlannedRequest,
    cycle,
    load_parents,
    mentions,
    record_sets,
    substitute,
    substitute_script,
    unambiguous,
)
from examples.experimental.cua_synth.substrate import Substrate, World, WorldContext


def rebinds(ctx: WorldContext, parent: TaskRecord) -> list[dict]:
    """Each sibling a parent's record can move to: the old id in its oracle and verifier, the new nowhere, both
    unambiguous in the world state."""
    scripts = (parent.oracle.source, parent.verifier.source)
    everything = "\n".join([parent.instruction, *scripts, *(p.script.source for p in parent.probes)])
    state, api = ctx.state_schema, ctx.script_api
    found = []
    for path, records in record_sets(state):
        bound = [i for i in records if all(mentions(s, i) for s in scripts)]
        if len(bound) != 1 or not unambiguous(state, path, bound[0], api):
            continue
        found += [
            {"collection": path, "from": bound[0], "to": i}
            for i in records
            if i != bound[0] and not mentions(everything, i) and unambiguous(state, path, i, api)
        ]
    return found


def rebind(parent: TaskRecord, old: str, new: str) -> Candidate:
    """The parent with `old` replaced by `new` everywhere, plus the parent's own oracle as a wrong-entity probe."""
    probes = [p.model_copy(update={"script": substitute_script(p.script, old, new)}) for p in parent.probes]
    original = Probe(name=f"original_{old}"[:60], kind="wrong_entity", script=parent.oracle)
    return Candidate(
        instruction=substitute(parent.instruction, old, new),
        verifier=substitute_script(parent.verifier, old, new),
        oracle=substitute_script(parent.oracle, old, new),
        probes=[*probes, original],
        reset=parent.reset,
    )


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
