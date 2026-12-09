"""Two-app handoff: a value read in app A decides the correct write in app B, within one world that holds both apps."""

import itertools
import random
from collections.abc import Iterator

from examples.experimental.cua_synth.record import Candidate
from examples.experimental.cua_synth.strategies.common import PlannedRequest, cycle, plan_line, probe_named
from examples.experimental.cua_synth.strategy import candidate_prompt
from examples.experimental.cua_synth.substrate import Substrate, World

# Required probes: a write-only verifier admits `a_source_changed`, and a value-blind one admits `wrong_value_from_a`.
REQUIRED_PROBES = (("wrong_value_from_a", "wrong_value"), ("a_source_changed", "unrelated_write"))


class TwoAppHandoff:
    name = "two_app_handoff"
    train_only = True

    def requests(
        self, substrate: Substrate, worlds: list[World], count: int, rng: random.Random
    ) -> Iterator[PlannedRequest]:
        contexts = {w.id: substrate.world_context(w.id) for w in worlds}
        jobs = [
            {"world_id": w, "read_app": a, "write_app": b}
            for w, ctx in contexts.items()
            for a, b in itertools.permutations(ctx.apps, 2)
        ]
        if not jobs:
            raise ValueError("two_app_handoff found no train world whose context lists two or more apps")
        for plan in cycle(jobs, count, rng):
            ask = _ask(plan["read_app"], plan["write_app"]) + "\n\n" + plan_line(plan)
            yield PlannedRequest(
                world_id=plan["world_id"],
                messages=candidate_prompt(contexts[plan["world_id"]], ask),
                strategy=self.name,
                plan=plan,
            )

    def screen(self, request: PlannedRequest, candidate: Candidate) -> str | None:
        for name, kind in REQUIRED_PROBES:
            if not probe_named(candidate, name, kind):
                return f"no_{name}_probe"
        return None


def _ask(a: str, b: str) -> str:
    return (
        f"Write a two-app handoff task: the agent must look up a value in {a} and use it to make the correct write in "
        f"{b}. The instruction says where in {a} to find the value but never states the value itself, and the value "
        f"must be one only that {a} record holds. The verifier must check both sides: the read, that the {a} record "
        f"the value comes from still holds it (the agent reads {a}, it does not edit it), and the write, that {b} holds "
        f"exactly that value where the instruction asks. Besides any other probes, include these two by these exact "
        f"names:\n"
        f'- name "wrong_value_from_a", kind wrong_value: makes the {b} write with a value taken from a different '
        f"{a} record than the one the instruction points to;\n"
        f'- name "a_source_changed", kind unrelated_write: makes the correct {b} write but also changes the {a} '
        f"record the value comes from."
    )
