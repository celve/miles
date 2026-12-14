"""S3: the author call, which turns an explorer's trimmed trace into an instruction and a spec (design §3 S3).

The author sees what the explorer did and what changed: the key frames, the action list, the material diff
(``diff.material`` of the trimmed trace) and the planner's cell. It writes an ``AuthorReply``; ``Generator.ask`` logs the
call under stage ``author`` and refuses a reply the compiler cannot compile against the trace's start state, so a
refused reply is in the call log with its error.

    spec = author(generator, trace_dir, masks, brief)       # brief: the planner's CellBrief for the try
    trace = Trace.load(trace_dir)
    verifier = compile_spec(spec, trace.start, trace.last)
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

from examples.experimental.cua_synth.generator import Generator
from examples.experimental.cua_synth.v2.bundle import Trace
from examples.experimental.cua_synth.v2.diff import Change, Masks, diff, material
from examples.experimental.cua_synth.v2.planner import CellBrief
from examples.experimental.cua_synth.v2.spec import AuthorReply, DesktopAuthorReply, Spec, compile_spec

STAGE = "author"
MAX_KEY_FRAMES = 6
MAX_TEXT = 300

SYSTEM = """You write a task for a phone-use agent from a real try. An agent was given a cell (an app and an operation)
and changed the app; you see its screenshots, its actions and the exact state change it made. State the user request
this change fulfils, and a spec of the change that fixed code turns into the task's checker.

Rules:
- The instruction asks for the change as a user would. Put every name, title or text it uses to set or find a record in
  double quotes. Bind each quoted text and each number in "literals" to the entry it states: "to": "value" for the
  value an entry sets or matches, "to": "key" for the key that names a row. A binding must equal what it binds (a
  path may be named by its file name, an hour and minute key by "H:MM"). Every row entry has a key binding, and every
  text or number an entry sets is bound or, for a setting's plain word value, written as that word.
- One entry per changed field below. "required": the instruction asks for it. "incidental": a consequence the
  instruction does not ask for (a mirror the system keeps). "forbidden": the explorer did it but the task must not.
  Any change you do not list is forbidden, and a new row's unlisted fields must stay as the explorer left them. List
  each field once: entries never overlap, and an incidental field is a single value or a record added or removed whole.
  A field you forbid on a new row is one the row holds; a new row always has a required field.
- entity "field": the path is the field itself, with no row selector. "row": an existing row of the list at path,
  chosen by "key", its natural key fields (a name, a title, a time), never a generated id or an owner field (the
  acting user is added for you). "new_row": a field of a row the try added ("row" names it when several
  were added). "member": a value "added" to or "removed" from a list of plain values.
- value: {"target": <value>} for what the instruction sets, or {"discovered": "<apps|os>:<path>"} for a value copied
  from the start state, which must be on screen.
- match: "exact", or "any_of" with "options" when the instruction itself names each option.
- Never require a draft (text in a box that was not submitted, a field named *Draft).
Reply with one JSON object only."""

SYSTEM_DESKTOP = """You write a task for a desktop-use agent from a real try. An agent was given a cell (an app and an operation)
on an Ubuntu desktop and changed it; you see its screenshots, its actions and the exact change it made to documents, app
config files and gsettings. State the user request this change fulfils, and a spec of the change that fixed code turns
into the task's checker.

Rules:
- The instruction asks for the change as a user would. When it changes a document it says to save it: every app is
  closed without saving once the task ends. Put every text the task types or a document must hold in double quotes, and
  bind each quoted text and each number in "literals" to the entry whose value it states ("to": "value"). A setting
  turned on or off needs no stated value; a word value (grid, dark) appears as that word.
- One entry per changed path below: "source" is the change's source ("files", "config" or "gsettings") and "path" its
  path exactly as shown. "required": the instruction asks for it. "incidental": a consequence the instruction does not
  ask for. "forbidden": the explorer did it but the task must not. Any change you do not list is forbidden. List each
  path once, except a document's members.
- A document (a "files" path) is its paragraphs or lines: entity "member", one entry per paragraph the task adds
  ("change": "added") or removes ("removed"), its text as {"target": ...}; a new document's paragraphs are all added. A
  config or gsettings value is entity "field" with {"target": <the new value exactly as shown, quotes included>}. A file
  deleted is entity "field" with {"target": null}. A document with a required paragraph is checked whole, in the order
  the explorer left it: require each paragraph it added or removed, and say where each added one goes. A presentation's
  paragraph is led by its slide and placeholder ("slide 1 title: Roadmap"): the target keeps that lead, the instruction
  names the place and quotes only the text after it. An office document's {"format"} and {"slide"} items are its
  structure: they come with its paragraphs and are never entries.
- match: "exact", or "any_of" with "options" when the instruction itself names each option.
- Values are targets, never "discovered".
Reply with one JSON object only."""


def author(
    generator: Generator,
    trace_dir: Path,
    masks: Masks,
    brief: CellBrief,
    *,
    actor: dict | None = None,
    call_id: str | None = None,
) -> Spec:
    trace = Trace.load(trace_dir)
    app = app_of(brief.cell_id)

    def compiles(reply: AuthorReply) -> AuthorReply:
        compile_spec(Spec.from_reply(reply, app, actor), trace.start, trace.last)
        return reply

    reply = generator.ask(
        messages(trace, trace_dir, masks, brief),
        reply_model(trace.family),
        stage=STAGE,
        call_id=call_id,
        context={"trace": str(trace_dir), "cell_id": brief.cell_id, "try_id": brief.try_id},
        check=compiles,
    )
    return Spec.from_reply(reply, app, actor)


def reply_model(family: str) -> type[AuthorReply]:
    return DesktopAuthorReply if family == "desktop" else AuthorReply


def app_of(cell_id: str) -> str:
    """The app of a planner cell id, ``<substrate>/<family>/<app>/<operation>``."""
    parts = cell_id.split("/")
    if len(parts) != 4:
        raise ValueError(f"cell id {cell_id!r} is not <substrate>/<family>/<app>/<operation>")
    return parts[2]


def messages(trace: Trace, trace_dir: Path, masks: Masks, brief: CellBrief) -> list[dict]:
    changes = material(diff(trace.start, trace.last), masks)
    body = {
        "cell": {"id": brief.cell_id, "operation": brief.wording},
        "actions": [_action(i + 1, a) for i, a in enumerate(trace.actions)],
        "changes": [describe(c) for c in changes],
        "reply_schema": reply_model(trace.family).model_json_schema(),
    }
    content: list[dict[str, Any]] = [{"type": "text", "text": json.dumps(body, ensure_ascii=False, indent=1)}]
    for frame in key_frames(trace, masks):
        png = Path(trace_dir) / "frames" / f"{frame}.png"
        if png.exists():
            content.append({"type": "text", "text": f"screenshot {frame}"})
            url = "data:image/png;base64," + base64.b64encode(png.read_bytes()).decode()
            content.append({"type": "image_url", "image_url": {"url": url}})
    system = SYSTEM_DESKTOP if trace.family == "desktop" else SYSTEM
    return [{"role": "system", "content": system}, {"role": "user", "content": content}]


def key_frames(trace: Trace, masks: Masks) -> list[int]:
    """``change_frames``, at most ``MAX_KEY_FRAMES``: the first, the earliest changes, and the last."""
    frames = change_frames(trace, masks)
    return frames if len(frames) <= MAX_KEY_FRAMES else [*frames[: MAX_KEY_FRAMES - 1], frames[-1]]


def change_frames(trace: Trace, masks: Masks) -> list[int]:
    """The first screen (frame 0, before any action), each frame where the material change moved, and the last."""
    bundles = [*trace.steps, *([trace.end] if trace.end else [])]
    frames, seen = [0], frozenset()
    for i, bundle in enumerate(bundles):
        now = frozenset(c.signature() for c in material(diff(trace.start, bundle), masks))
        if bundle.frame is not None and (now != seen or i == len(bundles) - 1):
            frames.append(bundle.frame)
        seen = now
    return list(dict.fromkeys(frames))


def _action(step: int, action: Any) -> dict:
    return {"step": step, **(action or {})}


def describe(change: Change) -> dict:
    """A change as the author and the judge read it, long values cut short."""
    out = {"source": change.source, "path": change.path, "kind": change.kind}
    out |= {"before": _short(change.before), "after": _short(change.after)}
    if change.added or change.removed:
        out |= {"added": _short(list(change.added)), "removed": _short(list(change.removed))}
    return out


def _short(value: Any) -> Any:
    text = json.dumps(value, ensure_ascii=False, default=str)
    return value if len(text) <= MAX_TEXT else text[:MAX_TEXT] + "…"
