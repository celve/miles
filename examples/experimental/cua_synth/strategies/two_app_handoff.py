"""Two-app handoff: a value read in app A decides the correct write in app B, within one world that holds both apps.

Where the substrate offers `slots`/`fill` and an admitted parent writes a value in exactly one app B, the value slot is
filled structurally with a real value of a record in another app A, bound to A's frozen start; `wrong_value_from_a` is
the same fill with a sibling record's value (binding "structural"). Otherwise the model writes the task for an ordered
app pair, and must include a `wrong_value` probe (binding "model"). Either way the gate decides.
"""

import itertools
import random
import re
from collections import Counter
from collections.abc import Iterator
from typing import Any

from examples.experimental.cua_synth.record import Candidate, Probe, TaskRecord
from examples.experimental.cua_synth.strategies.common import (
    PlannedRequest,
    at,
    cycle,
    has_slots,
    load_parents,
    mentions,
    plan_line,
    record_sets,
    strings,
)
from examples.experimental.cua_synth.strategy import candidate_prompt
from examples.experimental.cua_synth.substrate import Substrate, World, WorldContext


def sources(ctx: WorldContext, app: str, written: str, avoid: str = "") -> list[dict]:
    """Records in `app`'s own part of the state (its `app_paths` entry) whose field value has the written value's
    shape and a sibling's different value; none when the adapter does not say where the app's state is."""
    if app not in ctx.app_paths:
        return []
    state = at(ctx.state_schema, ctx.app_paths[app])
    texts = strings(state)
    found = []
    for _, records in record_sets(state):
        for rid, record in records.items():
            if sum(mentions(t, rid) for t in texts) != 1:  # the instruction names the record by id: it must be unique
                continue
            for field, value in record.items():
                if not _fits(value, written) or str(value) == rid or mentions(avoid, str(value)):
                    continue
                other = next(
                    (r[field] for k, r in records.items() if k != rid and _fits(r.get(field), written)
                     and str(r[field]) != str(value)),
                    None,
                )  # fmt: skip
                if other is not None:
                    found.append({"record": rid, "field": field, "value": str(value), "wrong": str(other)})
    return found


def _fits(value: Any, written: str) -> bool:
    return isinstance(value, (str, int)) and len(str(value)) >= 2 and str(value).isdigit() == written.isdigit()


def structural_handoffs(substrate: Substrate, ctx: WorldContext, parent: TaskRecord) -> list[tuple[dict, Candidate]]:
    """Each (plan, candidate) from a parent whose slots all sit in one app B, its value slots filled from another app."""
    slots = substrate.slots(parent)
    apps = {s.app for s in slots}
    if parent.reset or len(apps) != 1 or not apps <= set(ctx.apps):
        return []
    (write_app,) = apps
    out = []
    for slot in (s for s in slots if s.kind == "value"):
        for read_app in (a for a in ctx.apps if a != write_app):
            for src in sources(ctx, read_app, slot.current, avoid=parent.instruction):
                phrase = {slot.name: f"the {src['field']} of {src['record']} in {read_app}"}
                cand = substrate.fill(parent, {slot.name: src["value"]}, phrase)
                wrong = substrate.fill(parent, {slot.name: src["wrong"]}, phrase)
                if cand is None or wrong is None:
                    continue
                probes = [
                    Probe(name="wrong_value_from_a", kind="wrong_value", script=wrong.oracle),
                    Probe(name="original_value", kind="wrong_value", script=parent.oracle),
                ]
                plan = {"read_app": read_app, "write_app": write_app, "slot": slot.name, "source": src}
                out.append((plan, cand.model_copy(update={"probes": [*cand.probes, *probes]})))
    return out


class TwoAppHandoff:
    name = "two_app_handoff"

    def __init__(self, parents: list[str] | str | None = None):
        self._loaded = load_parents([parents] if isinstance(parents, str) else list(parents or []))
        self._apps: dict[str, list[str]] = {}

    def requests(
        self, substrate: Substrate, worlds: list[World], count: int, rng: random.Random
    ) -> Iterator[PlannedRequest]:
        contexts = {w.id: substrate.world_context(w.id) for w in worlds}
        self._apps = {w: ctx.apps for w, ctx in contexts.items()}
        jobs = []
        for world, ctx in contexts.items():
            built = []
            if has_slots(substrate):
                for p in (p for p in self._loaded if p.world_id == world):
                    built += [(world, p.id, plan, cand) for plan, cand in structural_handoffs(substrate, ctx, p)]
            pairs = [
                (world, None, {"read_app": a, "write_app": b}, None) for a, b in itertools.permutations(ctx.apps, 2)
            ]
            jobs += built or pairs
        if not jobs:
            raise ValueError("two_app_handoff found no train world whose context lists two or more apps")
        for world, parent, plan, cand in cycle(jobs, count, rng):
            plan = {"world_id": world, **plan}
            if cand is not None:
                yield PlannedRequest(world_id=world, messages=[], strategy=self.name, parent_task=parent,
                                     binding="structural", plan=plan, candidate=cand)  # fmt: skip
            else:
                ask = _ask(plan["read_app"], plan["write_app"]) + "\n\n" + plan_line(plan)
                yield PlannedRequest(world_id=world, messages=candidate_prompt(contexts[world], ask),
                                     strategy=self.name, binding="model", plan=plan)  # fmt: skip

    def screen(self, request: PlannedRequest, candidate: Candidate) -> str | None:
        """A model-written handoff names two of the world's apps and carries a `wrong_value` probe."""
        if request.binding != "model":
            return None
        named = _named_apps(candidate.instruction, self._apps[request.world_id])
        if len(named) < 2:
            return "fewer_than_two_apps"
        if not any(p.kind == "wrong_value" for p in candidate.probes):
            return "no_wrong_value_probe"
        return None


def _named_apps(text: str, apps: list[str]) -> set[str]:
    """Apps the text names: full ids, or a short name (after ":") that only one app has, longest mention first and
    each stretch of text counted once."""
    short = Counter(a.split(":")[-1].lower() for a in apps)
    names = [(a, a) for a in apps] + [(a.split(":")[-1], a) for a in apps if short[a.split(":")[-1].lower()] == 1]
    spans = [
        (m.start(), m.end(), app)
        for name, app in names
        for m in re.finditer(rf"(?<![\w-]){re.escape(name)}(?![\w-])", text, re.IGNORECASE)
    ]
    taken: list[tuple[int, int]] = []
    named = set()
    for start, end, app in sorted(spans, key=lambda s: s[0] - s[1]):
        if all(end <= a or start >= b for a, b in taken):
            taken.append((start, end))
            named.add(app)
    return named


def _ask(a: str, b: str) -> str:
    return (
        f"Write a two-app handoff task: the agent must look up a value in {a} and use it to make the correct write in "
        f"{b}. The instruction names both apps by their ids exactly as written here, {a} and {b} (in a non-English "
        f"instruction, put each id in parentheses after the app's name), and says where in {a} to find the value, but never states the "
        f"value, and the value must be one only that {a} record holds. The verifier checks that {b} holds exactly that "
        f"value where the instruction asks, and the oracle reads the value from {a} when it runs, never as a literal. Include a probe of kind wrong_value that makes the same {b} write with a "
        f"value other than the one {a} holds, such as a different {a} record's value."
    )
