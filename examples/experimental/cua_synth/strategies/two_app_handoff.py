"""Two-app handoff: a value read in app A decides the correct write in app B, within one world that holds both apps.

The strategy, not the model, picks the source: a record and field in A's part of the world state, its value, and a
sibling record's different value. The model writes the task with that value only as a placeholder; the strategy fills
it in, so the verifier expects exactly the value A holds, and builds the wrong-value probe from the oracle itself.
"""

import itertools
import random
from collections.abc import Iterator

from examples.experimental.cua_synth.record import Candidate, Probe, Script
from examples.experimental.cua_synth.strategies.common import PlannedRequest, cycle, mentions, plan_line, record_sets
from examples.experimental.cua_synth.strategy import candidate_prompt
from examples.experimental.cua_synth.substrate import Substrate, World, WorldContext

PLACEHOLDER = "{{VALUE}}"
WRONG_PROBE = "wrong_value_from_a"


def sources(ctx: WorldContext, app: str) -> list[dict]:
    """Every (record, field) in a collection under `app` whose value a sibling record's same field does not share."""
    names = {app, app.split(":")[-1]}
    found = []
    for path, records in record_sets(ctx.state_schema):
        if not names & {str(p) for p in path}:
            continue
        id_field = path[-1][2:] if str(path[-1]).startswith("*.") else None
        for rid, record in records.items():
            for field, value in record.items():
                if field == id_field or not isinstance(value, (str, int)) or len(str(value)) < 2:
                    continue
                other = next(
                    (r[field] for k, r in records.items() if k != rid and _differs(r.get(field), value)), None
                )
                if other is not None:
                    found.append({"collection": path, "record": rid, "field": field, "value": value, "wrong": other})
    return found


def _differs(other, value) -> bool:
    return isinstance(other, (str, int)) and len(str(other)) >= 2 and str(other) != str(value)


class TwoAppHandoff:
    name = "two_app_handoff"

    def requests(
        self, substrate: Substrate, worlds: list[World], count: int, rng: random.Random
    ) -> Iterator[PlannedRequest]:
        contexts = {w.id: substrate.world_context(w.id) for w in worlds}
        jobs = [
            {"world_id": w, "read_app": a, "write_app": b, "source": src}
            for w, ctx in contexts.items()
            for a, b in itertools.permutations(ctx.apps, 2)
            for src in sources(ctx, a)
        ]
        if not jobs:
            raise ValueError("two_app_handoff found no train world with two apps and a readable record in one of them")
        for plan in cycle(jobs, count, rng):
            shown = {**plan, "source": {k: v for k, v in plan["source"].items() if k not in ("value", "wrong")}}
            yield PlannedRequest(
                world_id=plan["world_id"],
                messages=candidate_prompt(contexts[plan["world_id"]], _ask(shown) + "\n\n" + plan_line(shown)),
                strategy=self.name,
                plan=plan,
            )

    def screen(self, request: PlannedRequest, candidate: Candidate) -> Candidate | str:
        """Fill the source value into the templates and add the oracle-with-a-sibling's-value probe."""
        src = request.plan["source"]
        if not (PLACEHOLDER in candidate.oracle.source and PLACEHOLDER in candidate.verifier.source):
            return "no_value_placeholder"
        if PLACEHOLDER in candidate.instruction or mentions(candidate.instruction, str(src["value"])):
            return "instruction_states_value"
        if not mentions(candidate.instruction, src["record"]):
            return "source_record_unnamed"
        value, wrong = str(src["value"]), str(src["wrong"])
        probes = [
            p.model_copy(update={"script": _fill(p.script, value)}) for p in candidate.probes if p.name != WRONG_PROBE
        ]
        probes.append(Probe(name=WRONG_PROBE, kind="wrong_value", script=_fill(candidate.oracle, wrong)))
        return candidate.model_copy(
            update={
                "verifier": _fill(candidate.verifier, value),
                "oracle": _fill(candidate.oracle, value),
                "probes": probes,
            }
        )


def _fill(script: Script, value: str) -> Script:
    return script.model_copy(update={"source": script.source.replace(PLACEHOLDER, value)})


def _ask(plan: dict) -> str:
    a, b, src = plan["read_app"], plan["write_app"], plan["source"]
    return (
        f"Write a two-app handoff task: the agent must read the {src['field']!r} of record {src['record']!r} in "
        f"{a} (the collection at {src['collection']} in the world state above) and use that value to make the correct "
        f"write in {b}. The instruction names {a}, the record and the field, but never states the value. Wherever the "
        f"verifier, oracle or probes need the value, write exactly {PLACEHOLDER} instead of it; it is filled in for you. "
        f"The verifier checks that {b} holds {PLACEHOLDER} where the instruction asks, and that nothing else changed. "
        f"A probe that makes the same write with another {a} record's value is added for you, so do not write one."
    )
