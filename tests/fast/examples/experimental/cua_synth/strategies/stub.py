"""Fake worlds with several apps, a fixed split, and a stub generator that answers each strategy's plan correctly."""

import json

from examples.experimental.cua_synth.fake import FakeSubstrate, checks, set_ops
from examples.experimental.cua_synth.generator import Completion
from examples.experimental.cua_synth.splits import SplitFile
from examples.experimental.cua_synth.strategies.common import read_plan
from examples.experimental.cua_synth.substrate import World, WorldContext

WORLDS = {
    "office-a": (
        "office",
        {
            "crm": {"contacts": {"alice": {"phone": "111", "city": "Paris"}, "bob": {"phone": "222", "city": "Oslo"}}},
            "mail": {"drafts": {"d1": {"to": "x@a.org", "body": "hi"}, "d2": {"to": "y@b.org", "body": "yo"}}},
        },
    ),
    "shop-a": ("shop", {"store": {"items": {"apple": {"price": 3, "stock": 10}, "pear": {"price": 4, "stock": 0}}}}),
    "vault-a": (
        "vault",
        {
            "crm": {"contacts": {"zed": {"phone": "999", "city": "Lima"}, "yan": {"phone": "888", "city": "Rome"}}},
            "mail": {"drafts": {"d9": {"to": "z@c.org", "body": "secret"}}},
        },
    ),
}
HELD_OUT_SECRET = "Forward Zed's secret dossier to yan."
EXAMPLES = {"office-a": ["Change Alice's city to Nice."], "vault-a": [HELD_OUT_SECRET]}
SPLITS = SplitFile(
    seed="test",
    held_out_fraction=0.34,
    families={"office": "train", "shop": "train", "vault": "held_out"},
    worlds={w: fam for w, (fam, _) in WORLDS.items()},
)


class OfficeSubstrate(FakeSubstrate):
    """The core fake, with each top-level key of a world's state listed as an app."""

    def __init__(self):
        super().__init__(WORLDS)

    def world_context(self, world_id: str) -> WorldContext:
        family, start = self.worlds[world_id]
        return WorldContext(
            world=World(id=world_id, family=family),
            description=f"A {family} world with apps {sorted(start)}.",
            state_schema={"start_state": start},
            apps=sorted(start),
            example_tasks=EXAMPLES.get(world_id, []),
            script_api="kv-ops / kv-checks, as the core fake documents",
        )


def leaves(node, path=()):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from leaves(v, path + (k,))
    else:
        yield list(path), node


def _probe(name, kind, script):
    return {"name": name, "kind": kind, "script": script.model_dump()}


def _set_task(path, value, probes):
    return {
        "instruction": f"Set {'/'.join(path)} to {value}.",
        "verifier": checks({"path": path, "equals": value}, {"only_changed": [path]}).model_dump(),
        "oracle": set_ops((path, value)).model_dump(),
        "probes": probes,
    }


def answer(plan: dict, start: dict, prompt: str = "") -> dict:
    """A correct candidate for the plan on the fake world whose start state is `start`."""
    if "rebind" in plan:
        rb = plan["rebind"]
        coll = rb["collection"][1:]  # the fake's state_schema wraps its state in "start_state"
        parent = prompt.partition("Here is an existing task")[2].partition("Write a parameter variation")[0].lower()
        record = _at(start, coll)[rb["to"]]
        field = next((k for k in record if k in parent), next(iter(record)))
        path, wrong = coll + [rb["to"], field], coll + [rb["from"], field]
        return _set_task(path, "v2", [_probe("orig", "wrong_entity", set_ops((wrong, "v2")))])
    if "mode" in plan:
        (p1, _), (p2, _) = list(leaves(start))[:2]
        if plan["mode"] == "intermediate":
            return _set_task(p1, "done", [_probe("slip", "wrong_value", set_ops((p1, "dome")))])
        task = _set_task(p1, "done", [_probe("half", "partial", set_ops((p1, "done")))])
        task["verifier"] = checks({"path": p1, "equals": "done"}, {"path": p2, "equals": "done"}).model_dump()
        task["oracle"] = set_ops((p1, "done"), (p2, "done")).model_dump()
        return task
    read = list(leaves(start[plan["read_app"]], (plan["read_app"],)))
    (a1, v1) = read[0]
    v2 = next(v for p, v in read[1:] if p[-1] == a1[-1])
    b = next(leaves(start[plan["write_app"]], (plan["write_app"],)))[0]
    return {
        "instruction": f"Copy the value at {'/'.join(a1)} into {'/'.join(b)}.",
        "verifier": checks(
            {"path": b, "equals": v1}, {"path": a1, "unchanged": True}, {"only_changed": [b]}
        ).model_dump(),
        "oracle": set_ops((b, v1)).model_dump(),
        "probes": [
            _probe("wrong_value_from_a", "wrong_value", set_ops((b, v2))),
            _probe("a_source_changed", "unrelated_write", set_ops((b, v1), (a1, "x"))),
            _probe("no_write", "partial", set_ops()),
        ],
    }


def _at(state, path):
    for k in path:
        state = state[k]
    return state


class StubClient:
    """A ChatClient stand-in: reads the plan line from the prompt and answers it; records every prompt."""

    model = "stub"

    def __init__(self, substrate: FakeSubstrate, mutate=None):
        self.substrate, self.mutate, self.prompts = substrate, mutate, []

    def complete(self, messages):
        user = messages[-1]["content"]
        self.prompts.append(user)
        plan = read_plan(user)
        cand = answer(plan, self.substrate.worlds[plan["world_id"]][1], user)
        cand["instruction"] += f" (request {len(self.prompts)})"
        if self.mutate is not None:
            cand = self.mutate(cand)
        return Completion(text=json.dumps(cand), prompt_tokens=100, completion_tokens=10)
