"""Two-app handoff: a value read in app A decides the correct write in app B, within one world that holds both apps."""

import itertools
import json
import random
from collections.abc import Iterator

from examples.experimental.cua_synth.record import Candidate, Script
from examples.experimental.cua_synth.strategies.common import PlannedRequest, cycle, plan_line, state_vocab, tokens
from examples.experimental.cua_synth.strategy import candidate_prompt
from examples.experimental.cua_synth.substrate import Substrate, World

# Required probes: a write-only verifier admits `a_source_changed`, and a value-blind one admits `wrong_value_from_a`.
REQUIRED_PROBES = (("wrong_value_from_a", "wrong_value"), ("a_source_changed", "unrelated_write"))
# Least share of words a value swap shares with the oracle: the same write, not a different operation.
SWAP_OVERLAP = 0.5


class TwoAppHandoff:
    name = "two_app_handoff"

    def __init__(self):
        self._values: dict[str, set[str]] = {}

    def requests(
        self, substrate: Substrate, worlds: list[World], count: int, rng: random.Random
    ) -> Iterator[PlannedRequest]:
        contexts = {w.id: substrate.world_context(w.id) for w in worlds}
        self._values = {w: state_vocab(ctx.state_schema) for w, ctx in contexts.items()}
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
        """Both required probes exist under their names and kinds, and their scripts do what the names say."""
        probes = {(p.name, p.kind): p.script for p in candidate.probes}
        for name, kind in REQUIRED_PROBES:
            if (name, kind) not in probes:
                return f"no_{name}_probe"
        if not _extends(candidate.oracle, probes["a_source_changed", "unrelated_write"]):
            return "a_source_changed_not_oracle_plus_edit"
        swap = probes["wrong_value_from_a", "wrong_value"]
        if not _value_swap(candidate.oracle, swap, self._values[request.world_id]):
            return "wrong_value_from_a_not_a_value_swap"
        return None


def _ops(script: Script) -> list | None:
    try:
        ops = json.loads(script.source)
    except ValueError:
        return None
    return ops if isinstance(ops, list) else None


def _extends(oracle: Script, probe: Script) -> bool:
    """The probe runs the oracle verbatim and something more: the correct B write, kept, plus the edit to A."""
    if probe.lang != oracle.lang:
        return False
    base, more = _ops(oracle), _ops(probe)
    if base is not None and more is not None:
        n = len(base)
        return len(more) > n and any(more[i : i + n] == base for i in range(len(more) - n + 1))
    return oracle.source.strip() in probe.source and len(probe.source.strip()) > len(oracle.source.strip())


def _value_swap(oracle: Script, probe: Script, world_values: set[str]) -> bool:
    """The oracle's write with its value replaced by another value the world holds."""
    old, new = tokens(oracle.source), tokens(probe.source)
    added, removed = new - old, old - new
    overlap = len(old & new) / len(old | new) if old | new else 0.0
    return probe.lang == oracle.lang and bool(removed) and bool(added & world_values) and overlap >= SWAP_OVERLAP


def _ask(a: str, b: str) -> str:
    return (
        f"Write a two-app handoff task: the agent must look up a value in {a} and use it to make the correct write in "
        f"{b}. The instruction says where in {a} to find the value but never states the value itself, and the value "
        f"must be one only that {a} record holds. The verifier must check both sides: the read, that the {a} record "
        f"the value comes from still holds it (the agent reads {a}, it does not edit it), and the write, that {b} holds "
        f"exactly that value where the instruction asks. Besides any other probes, include these two by these exact "
        f"names:\n"
        f'- name "wrong_value_from_a", kind wrong_value: the oracle\'s script with only the written value replaced by '
        f"the value a different {a} record holds;\n"
        f'- name "a_source_changed", kind unrelated_write: the oracle\'s script verbatim, then a change to the {a} '
        f"record the value comes from."
    )
