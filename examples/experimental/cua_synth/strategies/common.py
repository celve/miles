"""Pieces the three strategies share: a request that carries its plan, plan rendering, and cycling through jobs."""

import builtins
import json
import keyword
import random
import re
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from examples.experimental.cua_synth.record import Script, TaskRecord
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


def record_sets(state: Any, path: tuple = ()) -> list[tuple[list, dict[str, dict]]]:
    """Every collection of sibling records in a JSON state, as (path, {record id: record}).

    A dict of two or more dicts sharing a field is keyed by its keys; a list of two or more dicts by their first shared
    id field (the path then ends in `*.<field>`).
    """
    found: list[tuple[list, dict[str, dict]]] = []
    if isinstance(state, dict):
        records = list(state.values())
        if len(records) >= 2 and all(isinstance(v, dict) for v in records) and set.intersection(*map(set, records)):
            found.append((list(path), {str(k): v for k, v in state.items()}))
        for k, v in state.items():
            found += record_sets(v, path + (k,))
    elif isinstance(state, list):
        dicts = [x for x in state if isinstance(x, dict)]
        if len(dicts) >= 2 and len(dicts) == len(state):
            for field in ID_FIELDS:
                ids = [d.get(field) for d in dicts]
                if all(isinstance(i, (str, int)) for i in ids) and len(set(ids)) == len(ids):
                    found.append((list(path) + [f"*.{field}"], {str(d[field]): d for d in dicts}))
                    break
        for i, v in enumerate(state):
            found += record_sets(v, path + (i,))
    return found


def entity_sets(state: Any) -> list[tuple[list, list[str]]]:
    """Every collection of sibling records in a JSON state, as (path, record ids)."""
    return [(path, list(records)) for path, records in record_sets(state)]


def mentions(text: str, ident: str) -> bool:
    """Whole-token, case-insensitive: `bob` is in "Bob's phone" but not in "bobcat"."""
    return re.search(rf"(?<![\w-]){re.escape(ident)}(?![\w-])", text, re.IGNORECASE) is not None


def substitute(text: str, old: str, new: str) -> str:
    """Replace whole-token `old` with the literal `new`, keeping a capitalized or upper-case match's case."""

    def keep_case(m: re.Match) -> str:
        found = m.group(0)
        if found.isupper() and not old.isupper():
            return new.upper()
        if found[:1].isupper() and not old[:1].isupper():
            return new[:1].upper() + new[1:]
        return new

    return re.sub(rf"(?<![\w-]){re.escape(old)}(?![\w-])", keep_case, text, flags=re.IGNORECASE)


def substitute_script(script: Script, old: str, new: str) -> Script:
    return script.model_copy(update={"source": substitute(script.source, old, new)})


def load_parents(paths: list[str]) -> list[TaskRecord]:
    """Admitted train-split `TaskRecord`s from JSONL files (an admitted.jsonl, or re-admitted upstream tasks)."""
    parents = []
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if line.strip():
                rec = TaskRecord.model_validate_json(line)
                if rec.split == "train" and rec.gate is not None and rec.gate.status == "admitted":
                    parents.append(rec)
    return parents


def positions(state: Any, ident: str, path: tuple = ()) -> set[tuple]:
    """Every place `ident` occurs as a whole token in a JSON state: (path, "key") or (path, "value")."""
    found = set()
    if isinstance(state, dict):
        for k, v in state.items():
            if mentions(str(k), ident):
                found.add((path + (k,), "key"))
            found |= positions(v, ident, path + (k,))
    elif isinstance(state, list):
        for i, v in enumerate(state):
            found |= positions(v, ident, path + (i,))
    elif isinstance(state, (str, int, float)) and mentions(str(state), ident):
        found.add((path, "value"))
    return found


def unambiguous(state: Any, collection: list, rid: str, script_api: str) -> bool:
    """`rid` names only that record: it occurs nowhere in the state but as its id, nor in the script API or Python."""
    if keyword.iskeyword(rid) or rid in vars(builtins) or mentions(script_api, rid):
        return False
    if str(collection[-1]).startswith("*."):
        field, base = collection[-1][2:], tuple(collection[:-1])
        index = next(i for i, d in enumerate(_at(state, base)) if str(d.get(field)) == rid)
        allowed = {(base + (index, field), "value")}
    else:
        allowed = {(tuple(collection) + (next(k for k in _at(state, tuple(collection)) if str(k) == rid),), "key")}
    return positions(state, rid) == allowed


def _at(state: Any, path: tuple) -> Any:
    for key in path:
        state = state[key]
    return state
