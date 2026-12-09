"""Two-app handoff: a value read in app A decides the correct write in app B, within one world that holds both apps.

No model writes the task. A gated parent that writes a literal into exactly one app B supplies the operation and its
fixed destination; the strategy replaces that literal with a real value of a record in another app A (bound to A's
frozen start state) and builds the probes from the parent's own oracle: the same B write with a sibling A record's
value, and with the parent's original value.
"""

import random
import re
from collections.abc import Iterator
from typing import Any

from examples.experimental.cua_synth.record import Candidate, Probe, TaskRecord
from examples.experimental.cua_synth.strategies.common import (
    PlannedRequest,
    cycle,
    load_parents,
    mentions,
    positions,
    record_sets,
    substitute,
    substitute_script,
)
from examples.experimental.cua_synth.substrate import Substrate, World, WorldContext

_LITERAL = re.compile(r"\"([^\"\\]{2,})\"|'([^'\\]{2,})'")


def operand(parent: TaskRecord, ctx: WorldContext) -> str | None:
    """The one quoted literal the parent's oracle writes: in its verifier and instruction, absent from the world."""
    found = {a or b for a, b in _LITERAL.findall(parent.oracle.source)}
    written = [
        c
        for c in sorted(found)
        if mentions(parent.verifier.source, c)
        and mentions(parent.instruction, c)
        and not positions(ctx.state_schema, c)
        and not mentions(ctx.script_api, c)
    ]
    return written[0] if len(written) == 1 else None


def _subtrees(state: Any, app: str) -> list:
    names = {app, app.split(":")[-1]}
    if isinstance(state, dict):
        here = [v for k, v in state.items() if k in names]
        return here + [t for k, v in state.items() if k not in names for t in _subtrees(v, app)]
    return []


def _keys(state: Any) -> set[str]:
    if isinstance(state, dict):
        return {str(k).lower() for k in state}.union(*map(_keys, state.values()))
    if isinstance(state, list):
        return set().union(*map(_keys, state))
    return set()


def _words(state: Any) -> set[str]:
    """Keys and record ids: the words a script that touches this part of the state names."""
    return _keys(state) | {i.lower() for _, records in record_sets(state) for i in records}


def touched_apps(parent: TaskRecord, ctx: WorldContext) -> list[str]:
    """The apps whose own words (not shared with another app) the parent's oracle or verifier names."""
    words = {app: set().union(*map(_words, _subtrees(ctx.state_schema, app))) for app in ctx.apps}
    text = set(re.findall(r"\w+", (parent.oracle.source + "\n" + parent.verifier.source).lower()))
    return [
        app
        for app, own in words.items()
        if text & (own - set().union(*(w for other, w in words.items() if other != app)))
    ]


def sources(ctx: WorldContext, app: str, parent: TaskRecord, written: str) -> list[dict]:
    """Records in `app` with a field whose value has the written literal's shape and a sibling's different value."""
    everything = "\n".join([parent.instruction, parent.oracle.source, parent.verifier.source])
    found = []
    for state in _subtrees(ctx.state_schema, app):
        for _, records in record_sets(state):
            for rid, record in records.items():
                for field, value in record.items():
                    if not _fits(value, written) or str(value) == rid or mentions(everything, str(value)):
                        continue
                    other = next(
                        (r[field] for k, r in records.items() if k != rid and _fits(r.get(field), written)
                         and str(r[field]) != str(value) and not mentions(everything, str(r[field]))),
                        None,
                    )  # fmt: skip
                    if other is not None:
                        found.append({"record": rid, "field": field, "value": str(value), "wrong": str(other)})
    return found


def _fits(value: Any, written: str) -> bool:
    return isinstance(value, (str, int)) and len(str(value)) >= 2 and str(value).isdigit() == written.isdigit()


def handoff(parent: TaskRecord, written: str, read_app: str, src: dict) -> Candidate:
    where = f"the {src['field']} of {src['record']} in {read_app}"
    probes = [
        p.model_copy(update={"script": substitute_script(p.script, written, src["value"])}) for p in parent.probes
    ]
    probes += [
        Probe(
            name="wrong_value_from_a",
            kind="wrong_value",
            script=substitute_script(parent.oracle, written, src["wrong"]),
        ),
        Probe(name="original_value", kind="wrong_value", script=parent.oracle),
    ]
    return Candidate(
        instruction=substitute(parent.instruction, written, where),
        verifier=substitute_script(parent.verifier, written, src["value"]),
        oracle=substitute_script(parent.oracle, written, src["value"]),
        probes=probes,
    )


class TwoAppHandoff:
    name = "two_app_handoff"

    def __init__(self, parents: list[str] | str):
        self._loaded = load_parents([parents] if isinstance(parents, str) else list(parents))

    def jobs(self, contexts: dict[str, WorldContext]) -> list[tuple]:
        jobs = []
        for parent in self._loaded:
            ctx = contexts.get(parent.world_id)
            if ctx is None or parent.reset or len(ctx.apps) < 2:
                continue
            written, touched = operand(parent, ctx), touched_apps(parent, ctx)
            if written is None or len(touched) != 1:
                continue
            for app in ctx.apps:
                if app != touched[0]:
                    jobs += [(parent, written, app, touched[0], src) for src in sources(ctx, app, parent, written)]
        return jobs

    def requests(
        self, substrate: Substrate, worlds: list[World], count: int, rng: random.Random
    ) -> Iterator[PlannedRequest]:
        jobs = self.jobs({w.id: substrate.world_context(w.id) for w in worlds})
        if not jobs:
            raise ValueError("two_app_handoff found no train-world parent writing one literal into one of two apps")
        for parent, written, read_app, write_app, src in cycle(jobs, count, rng):
            plan = {"world_id": parent.world_id, "parent": parent.id, "read_app": read_app, "write_app": write_app,
                    "operand": written, "source": src}  # fmt: skip
            yield PlannedRequest(
                world_id=parent.world_id,
                messages=[],
                strategy=self.name,
                parent_task=parent.id,
                plan=plan,
                candidate=handoff(parent, written, read_app, src),
            )
