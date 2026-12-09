"""Pieces the three strategies share: a request that carries its plan, plan rendering, and cycling through jobs."""

import json
import random
import re
from collections.abc import Iterator, Sequence
from typing import Any

from examples.experimental.cua_synth.record import Candidate
from examples.experimental.cua_synth.strategy import Request
from pydantic import Field

ID_FIELDS = ("name", "title", "username", "email", "slug", "key", "sku", "code", "id")


class PlannedRequest(Request):
    """A request plus the structured plan its prompt was built from, which `screen` reads back."""

    plan: dict[str, Any] = Field(default_factory=dict)


def plan_line(plan: dict) -> str:
    """The plan as the prompt's last line, so a reader (or a stub generator) can recover it."""
    return "Plan: " + json.dumps(plan, sort_keys=True, ensure_ascii=False)


def read_plan(text: str) -> dict:
    match = re.search(r"^Plan: (\{.*\})$", text, re.MULTILINE)
    if match is None:
        raise ValueError("no plan line in the prompt")
    return json.loads(match.group(1))


def cycle(jobs: Sequence, count: int, rng: random.Random) -> Iterator:
    """Yield `count` jobs, each full pass over `jobs` in a fresh shuffled order."""
    if not jobs:
        return
    order: list = []
    for _ in range(count):
        if not order:
            order = list(jobs)
            rng.shuffle(order)
        yield order.pop()


def entity_sets(state: Any, path: tuple = ()) -> list[tuple[list, list[str]]]:
    """Every collection of sibling records in a JSON state, as (path, record ids).

    A dict of two or more dicts sharing a field is keyed by its keys; a list of two or more dicts by their first shared id
    field.
    """
    found: list[tuple[list, list[str]]] = []
    if isinstance(state, dict):
        records = list(state.values())
        if len(records) >= 2 and all(isinstance(v, dict) for v in records) and set.intersection(*map(set, records)):
            found.append((list(path), [str(k) for k in state]))
        for k, v in state.items():
            found += entity_sets(v, path + (k,))
    elif isinstance(state, list):
        dicts = [x for x in state if isinstance(x, dict)]
        if len(dicts) >= 2 and len(dicts) == len(state):
            for field in ID_FIELDS:
                ids = [d.get(field) for d in dicts]
                if all(isinstance(i, (str, int)) for i in ids) and len(set(ids)) == len(ids):
                    found.append((list(path) + [f"*.{field}"], [str(i) for i in ids]))
                    break
        for i, v in enumerate(state):
            found += entity_sets(v, path + (i,))
    return found


def mentions(text: str, ident: str) -> bool:
    """Whole-token, case-insensitive: `bob` is in "Bob's phone" but not in "bobcat"."""
    return re.search(rf"(?<![\w-]){re.escape(ident)}(?![\w-])", text, re.IGNORECASE) is not None


def substitute(text: str, old: str, new: str) -> str:
    return re.sub(rf"(?<![\w-]){re.escape(old)}(?![\w-])", new, text, flags=re.IGNORECASE)


def tokens(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def state_vocab(state: Any, *, values: bool = True) -> set[str]:
    """Every word in a JSON state's keys, and in its scalar values unless `values=False`."""
    if isinstance(state, dict):
        inner = (state_vocab(v, values=values) for v in state.values())
        return set().union(tokens(" ".join(map(str, state))), *inner)
    if isinstance(state, list):
        return set().union(*(state_vocab(v, values=values) for v in state))
    return tokens(str(state)) if values and isinstance(state, (str, int, float)) else set()


def probe_named(candidate: Candidate, name: str, kind: str) -> bool:
    return any(p.name == name and p.kind == kind for p in candidate.probes)
