"""Parameter variation (MobileGym-style): an admitted parent task rebound to another real record in its world.

Where the substrate offers `slots`/`fill`, each entity slot of the parent is rebound structurally to each sibling
record (binding "structural"). Otherwise the model is shown the parent and asked to rebind an entity or value and
keep the operation (binding "model"). Either way the gate decides; the D5 audit reports how faithful variants are.
"""

import json
import random
from collections.abc import Iterator

from examples.experimental.cua_synth.record import Candidate, Probe, TaskRecord
from examples.experimental.cua_synth.strategies.common import (
    PlannedRequest,
    at,
    cycle,
    has_slots,
    load_parents,
    plan_line,
)
from examples.experimental.cua_synth.strategy import candidate_prompt
from examples.experimental.cua_synth.substrate import Substrate, World, WorldContext


def structural_variants(substrate: Substrate, ctx: WorldContext, parent: TaskRecord) -> list[tuple[dict, Candidate]]:
    """Each (rebind, candidate) the substrate's `fill` makes from the parent's entity slots and their siblings."""
    out = []
    for slot in substrate.slots(parent):
        siblings = at(ctx.state_schema, slot.collection)
        if slot.kind != "entity" or not isinstance(siblings, dict):
            continue
        for sibling in siblings:
            if str(sibling) == slot.current:
                continue
            cand = substrate.fill(parent, {slot.name: str(sibling)}, {})
            if cand is not None:
                original = Probe(name=f"original_{slot.current}"[:60], kind="wrong_entity", script=parent.oracle)
                rebind = {"slot": slot.name, "collection": slot.collection, "from": slot.current, "to": str(sibling)}
                out.append((rebind, cand.model_copy(update={"probes": [*cand.probes, original]})))
    return out


class ParameterVariation:
    name = "parameter_variation"

    def __init__(self, parents: list[str] | str):
        self._loaded = load_parents([parents] if isinstance(parents, str) else list(parents))
        self._by_id: dict[str, TaskRecord] = {}

    def requests(
        self, substrate: Substrate, worlds: list[World], count: int, rng: random.Random
    ) -> Iterator[PlannedRequest]:
        contexts = {w.id: substrate.world_context(w.id) for w in worlds}
        parents = [p for p in self._loaded if p.world_id in contexts]
        if not parents:
            raise ValueError("parameter_variation found no admitted parent task on a train world")
        self._by_id = {p.id: p for p in parents}
        jobs = []
        for p in parents:
            built = structural_variants(substrate, contexts[p.world_id], p) if has_slots(substrate) else []
            jobs += [(p, rebind, cand) for rebind, cand in built] or [(p, None, None)]
        for parent, rebind, cand in cycle(jobs, count, rng):
            plan = {"world_id": parent.world_id, "parent": parent.id, "rebind": rebind}
            if cand is not None:
                yield PlannedRequest(world_id=parent.world_id, messages=[], strategy=self.name, parent_task=parent.id,
                                     binding="structural", plan=plan, candidate=cand)  # fmt: skip
            else:
                messages = candidate_prompt(contexts[parent.world_id], _ask(parent) + "\n\n" + plan_line(plan))
                yield PlannedRequest(world_id=parent.world_id, messages=messages, strategy=self.name,
                                     parent_task=parent.id, binding="model", plan=plan)  # fmt: skip

    def screen(self, request: PlannedRequest, candidate: Candidate) -> str | None:
        """A model-written variant must change the parent's instruction, oracle and verifier."""
        if request.binding != "model":
            return None
        parent = self._by_id[request.parent_task]
        if (
            candidate.instruction.strip() == parent.instruction.strip()
            or candidate.oracle == parent.oracle
            or candidate.verifier == parent.verifier
        ):
            return "unchanged_parent"
        return None


def _ask(parent: TaskRecord) -> str:
    shown = parent.model_dump(include={"instruction", "verifier", "oracle", "probes"})
    return (
        f"Here is an existing task in this world:\n{json.dumps(shown, indent=1)}\n\n"
        "Write a parameter variation of it: keep the operation it asks for, but rebind its entity or target value to "
        "a different real record or value in the world state above. Regenerate the verifier, oracle and probes for the "
        "new binding, and include a wrong_entity or wrong_value probe that does the original task unchanged."
    )
