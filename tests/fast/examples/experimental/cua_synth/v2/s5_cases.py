"""Fixture rollouts and fixture judge and repair replies for the S5 tests, built on the real r4 parity traces.

A rollout is a parity trace copied into ``rollouts/<n>/{trace,rollout.json}`` (the layout agreed with S4) with its end
bundle edited; a fixture judge answers each request from the changes it shows, as a model would from its prompt.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import re
from collections.abc import Callable
from pathlib import Path

from examples.experimental.cua_synth.calls import CallLog
from examples.experimental.cua_synth.generator import Completion, CostLedger, Generator
from examples.experimental.cua_synth.v2.admit import Rollout
from examples.experimental.cua_synth.v2.bundle import Bundle, Trace
from examples.experimental.cua_synth.v2.tries import ROLLOUT_SCHEMA

from tests.fast.examples.experimental.cua_synth.v2 import author_cases as cases

PNG = b"\x89PNG\r\n\x1a\n fixture"
DONE = "notes.todos[id=xt_1].completed"
OTHER = "notes.todos[id=xt_2].completed"
WORD_COUNT = "notes.settings.showWordCount"
VIEW_MODE = "notes.settings.notesViewMode"  # a settings field no probe of a todo candidate targets


class FakeChat:
    """An OpenAI-compatible endpoint stand-in: each request is answered by ``answer(body, images)``."""

    def __init__(self, answer: Callable[[dict, int], dict], model: str = "fixture"):
        self.answer, self.model, self.requests = answer, model, []

    def complete(self, messages: list[dict]) -> Completion:
        user = messages[-1]["content"]
        text = user[0]["text"] if isinstance(user, list) else user
        images = sum(p.get("type") == "image_url" for p in user) if isinstance(user, list) else 0
        body = json.loads(text)
        self.requests.append({"messages": messages, "body": body, "images": images})
        return Completion(text=json.dumps(self.answer(body, images)), prompt_tokens=10, completion_tokens=5)


def generator(answer: Callable[[dict, int], dict], log: Path, model: str = "fixture") -> tuple[Generator, FakeChat]:
    chat = FakeChat(answer, model)
    return Generator(chat, CostLedger(), CallLog(log)), chat


def changes(body: dict) -> dict:
    return {c["path"]: c["after"] for c in body["changes"]}


def todo_judge(tolerate=(), overrides: Callable[[dict], dict | None] = lambda body: None):
    """Tick off 明天去车站 (xt_1): completed when xt_1 is done and nothing else changed but its stamp and ``tolerate``."""

    def answer(body: dict, images: int) -> dict:
        if (special := overrides(body)) is not None:
            return special
        seen = changes(body)
        extra = [p for p in seen if p not in (DONE, "notes.todos[id=xt_1].updatedAt", *tolerate)]
        if seen.get(DONE) is True and not extra:
            return {"verdict": "completed", "reason": "the to-do is ticked off"}
        return {"verdict": "failed", "reason": f"missing or extra changes: {extra or 'the to-do is not ticked'}"}

    return answer


def write_rollout(
    folder: Path,
    n: int,
    edit: Callable[[Bundle, Bundle], Bundle] | None = None,
    *,
    trace_id: str = "notes.todo_done",
    actor: str = "policy",
    reward: float = 0.0,
    eligible: bool = True,
    exit_status: str = "done",
    valid: bool = True,
    record: dict | None = None,
    reset: Callable[[Bundle], Bundle] | None = None,
) -> Rollout:
    """``rollouts/<n>`` from a parity trace, its end bundle replaced by ``edit(start, end)``, every bundle passed through
    ``reset`` when the episode ran from another reset, and, after the freeze, its ``record`` the one the episode ran.
    """
    path = Path(folder) / str(n)
    cases.write_trace(trace_id, path / "trace")
    for saved in (path / "trace").glob("*.json.gz") if reset else ():
        reset(Bundle.load(saved)).save(saved)
    if record is not None:
        meta = json.loads((path / "trace" / "trace.json").read_text())
        (path / "trace" / "trace.json").write_text(json.dumps({**meta, "record": record}, ensure_ascii=False))
    trace = Trace.load(path / "trace")
    if edit is not None:
        edit(trace.start, trace.end).save(path / "trace" / "end.json.gz")
    (path / "trace" / "frames").mkdir(exist_ok=True)
    for frame in {0, *(b.frame for b in trace.steps)}:
        (path / "trace" / "frames" / f"{frame}.png").write_bytes(PNG)
    body = {"schema": ROLLOUT_SCHEMA, "rollout_id": str(n), "actor": actor, "model": "fixture", "checkpoint": "iter_39",
            "valid": valid, "infra_error": None if valid else "sandbox", "exit_status": exit_status, "reward": reward,
            "eligible": eligible, "state_success": reward == 1.0, "answer": "done", "steps": len(trace.steps),
            "record_digest": "sha256:fixture", "pillar1": {"gate": None}}  # fmt: skip
    (path / "rollout.json").write_text(json.dumps(body))
    return Rollout.load(path)


def edited(*, todos: dict | None = None, settings: dict | None = None, stamp: int | None = None):
    """An end edit: set ``todos`` ({id: completed}), notes ``settings`` fields, or xt_1's stamp."""

    def edit(start: Bundle, end: Bundle) -> Bundle:
        sources = copy.deepcopy(dict(end.sources))
        notes = sources["apps"]["notes"]
        for row in notes["todos"]:
            if row["id"] in (todos or {}):
                row["completed"] = todos[row["id"]]
            if stamp is not None and row["id"] == "xt_1":
                row["updatedAt"] = stamp
        notes["settings"].update(settings or {})
        return dataclasses.replace(end, sources=sources)

    return edit


def other_reset(bundle: Bundle, shift: int = 54_321) -> Bundle:
    """``bundle`` as a later MobileGym reset seeds it: its directories' ids and the root's stamps come from the clock."""
    sources = copy.deepcopy(dict(bundle.sources))
    stamped = re.sub(r"dir_(\d{13})_", lambda m: f"dir_{int(m[1]) + shift}_", json.dumps(sources["os"]["fileSystem"]))
    sources["os"]["fileSystem"] = json.loads(stamped)
    root = next(r for r in sources["os"]["fileSystem"]["nodes"] if r["id"] == "root")
    root["createdAt"] += shift
    root["modifiedAt"] += shift
    return dataclasses.replace(bundle, sources=sources)


def untouched(start: Bundle, end: Bundle) -> Bundle:
    return dataclasses.replace(end, sources=copy.deepcopy(dict(start.sources)))


def wrong_record(start: Bundle, end: Bundle) -> Bundle:
    return edited(todos={"xt_1": False, "xt_2": True})(start, end)


def explorer_judge(explorer_changes: dict, tolerate=()):
    """Completed when the state changed exactly as the explorer's did, give or take ``tolerate`` and stamps."""

    def answer(body: dict, images: int) -> dict:
        seen = {p: v for p, v in changes(body).items() if not p.endswith("updatedAt") and p not in tolerate}
        same = seen == {p: v for p, v in explorer_changes.items() if not p.endswith("updatedAt")}
        return {"verdict": "completed" if same else "failed", "reason": "fixture"}

    return answer


def answered(text: str):
    """An end edit: the explorer's end state, with another final answer."""

    def edit(start: Bundle, end: Bundle) -> Bundle:
        return end.with_episode(dataclasses.replace(end.episode, answer=text))

    return edit
