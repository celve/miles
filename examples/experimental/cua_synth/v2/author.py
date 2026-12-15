"""S3: the author call, which turns an explorer's trimmed trace into an instruction and a spec (design §3 S3).

The author sees what the explorer did and what changed: the key frames, the action list, the material diff
(``diff.material`` of the trimmed trace) and the planner's cell. It writes an ``AuthorReply``; ``Generator.ask`` logs the
call under stage ``author`` and refuses a reply the compiler cannot compile against the trace's start state, so a
refused reply is in the call log with its error.

    spec = author(generator, trace_dir, masks, brief)       # brief: the planner's CellBrief for the try
    trace = Trace.load(trace_dir)
    verifier = compile_spec(spec, trace.start, trace.last, trace.steps)
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

from examples.experimental.browser_page.recipes.mobilegym.mobilegym_synth import resolve
from examples.experimental.cua_synth.generator import Generator, InvalidCandidate
from examples.experimental.cua_synth.v2 import desktop_spec
from examples.experimental.cua_synth.v2.bundle import Bundle, Trace
from examples.experimental.cua_synth.v2.diff import Change, Masks, diff, material, render
from examples.experimental.cua_synth.v2.frames import load_frames, shown_on
from examples.experimental.cua_synth.v2.planner import CellBrief
from examples.experimental.cua_synth.v2.spec import (
    AuthorReply,
    DesktopAuthorReply,
    Spec,
    SpecError,
    _generated,
    compile_spec,
    counterparty_fields,
    natural_key,
    quoted_ids,
    table,
    task_record,
)

STAGE = "author"
# asks after a refused or unparsed reply, each told why the last one failed
MAX_RETRIES = 2
MAX_KEY_FRAMES = 6
MAX_TEXT = 300

SYSTEM = """You write a task for a phone-use agent from a real try. An agent was given a cell (an app and an operation)
and changed the app; you see its screenshots, its actions and the exact state change it made. State the user request
this change fulfils, and a spec of the change that fixed code turns into the task's checker.

Rules:
- The instruction asks for the change as a user would. Put every name, title or text it uses to set or find a record in
  double quotes. Bind each quoted text and each number in "literals" to the entry it states: "to": "value" for the
  value an entry sets or matches, "to": "key" for the key that names a row, "to": "label" for on-screen text the user
  reads to find the place (a menu, a section, a toggle's name) that is no value of the app's state, before or after;
  a label is checked on a screenshot and states no entry (give it entry 0). A text the state holds (an app's name, a
  contact, a title) is never a label: bind it to the entry it states, or leave it unquoted when it only says where to
  go. Never quote an id the app keeps internally (a post id, "my_post_1", a city id): name the item by what the screen
  shows. A text naming the row an entry's path selects by its id (the chat a message is sent in) is that entry's "key". A value or key binding must equal what it binds (a
  path may be named by its file name, an hour and minute key by "H:MM"). Every row has a key binding on one of its entries, and every
  text or number an entry sets is bound or, for a setting's plain word value, written as that word.
- One entry per changed field below. "required": the instruction asks for it. "incidental": a consequence the
  instruction does not ask for (a mirror the system keeps). "forbidden": a change the task must not make; outside a new
  row, never one the explorer made, since the verifier must pass its run. Any change you do not list is forbidden. A new row's unlisted references, kind and lists keep the explorer's values
  and its other fields are free, so require each one the instruction states, a date or time said in words included. List
  each field once: entries never overlap, and an incidental field is a single value or a record added or removed whole.
  A field you forbid on a new row is one the row holds; a new row always has a required field. A new row that copies an
  existing item (a liked song from its track) requires one field naming it; its other copied fields stay pinned with
  it. Never require a time the app shows relative to now ("刚刚", "3分钟前", "just now").
- entity "field": the path is the field itself, with no row selector. "row": an existing row of the list at path,
  chosen by "key", its natural key fields (a name, a title, a time, or one level deep, as a chat's "user.name", when the
  row's own fields tell it from no other), never a generated id or an owner field (the
  acting user is added for you). A change below whose path selects a row by a generated id ([id=...]) gives that
  row's natural key as "row_key": write a "row" entry on the list path (no selector) with that key, its field as
  "field", and quote the key's text in the instruction. "new_row": a field of a row the try added ("row" names it when several
  were added). "removed_row": a row the try removed whole from the list at path, chosen by "key" as a "row" entry is
  (its "row_key" below), with no field and no value; quote the key's text in the instruction and bind it with "to":
  "key". "member": a value "added" to or "removed" from a list of plain values, written as its "value", with no
  field. A changed field's start value may be said unbound ("from level 2 to level 3").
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
- The instruction asks for the change as a user would, stated positively: one target for each change, with no
  negation (not, don't, never, avoid, keep, leave) and no alternatives (A or B) unless the entry lists them as options.
  When it changes a document it says to save it: every app is closed without saving once the task ends. Put every text the task types or a document must hold in double quotes, and
  bind each quoted text and each number in "literals" to the entry whose value it states ("to": "value"). A setting
  turned on or off needs no stated value, but say which (turn on, enable, turn off, disable, uncheck), never by an
  action on what it names: "delete the browsing history" does not untick Browsing history. A word value (grid, dark)
  appears as that word.
- A removed paragraph is stated by quoting it, by quoting a word changed inside it (change the word "Draft" to
  "Final"), or, when the task replaces or deletes all of a document's text, by saying so (replace the text with "...").
- One entry per changed path below: "source" is the change's source ("files", "config" or "gsettings") and "path" its
  path exactly as shown. "required": the instruction asks for it. "incidental": a value the app writes by itself (a
  timestamp, a field it fills in from another), never a setting the explorer changed, which the instruction asks for
  as a required entry. "forbidden": the explorer did it but the task must not. Any change you do not list is
  forbidden. List each path once, except a document's members.
- A document (a "files" path) is its paragraphs or lines: entity "member", one entry per paragraph the task adds
  ("change": "added") or removes ("removed"), its text as {"target": ...}; a new document's paragraphs are all added. A
  config or gsettings value is entity "field" with {"target": <the new value exactly as shown, quotes included>}. A file
  deleted is entity "field" with {"target": null}. A document with a required paragraph is checked whole, in the order
  the explorer left it: require each paragraph it added or removed, and say where each added one goes. A presentation's
  paragraph is led by its slide and placeholder ("slide 1 title: Roadmap"): the target keeps that lead, the instruction
  names the place and quotes only the text after it. An office document's {"format"} and {"slide"} items are its
  structure: they come with its paragraphs and are never entries.
- A setting's "label" is what the app shows for it: an instruction that requires the setting names it by that label,
  and a setting with options by its option's label, never by its config key or stored value: say "set <label> to
  <option>", without describing the value it had. A quoted label or option needs no binding. A setting whose label
  is null cannot be required.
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
    if trace.family == "desktop":
        changes = material(diff(trace.start, trace.last), masks)
        if changes and len(bad := desktop_spec.inexpressible(changes)) == len(changes):
            raise desktop_spec.Inexpressible(f"every change is an object no entry can state: {bad}")
    asked = messages(trace, trace_dir, masks, brief)
    frames = load_frames(trace_dir)
    context = {"trace": str(trace_dir), "cell_id": brief.cell_id, "try_id": brief.try_id}
    last: list[AuthorReply] = []

    def spec_of(reply: AuthorReply) -> Spec:
        spec = Spec.from_reply(reply, app, actor)
        return desktop_spec.as_stored(spec, trace.last) if trace.family == "desktop" else spec

    def compiles(reply: AuthorReply) -> AuthorReply:
        last[:] = [reply]
        spec = spec_of(reply)
        task_record(spec, compile_spec(spec, trace.start, trace.last, trace.steps), trace.record)
        if hidden := [t for t in quoted_ids(spec, trace.start, trace.last) if shown_on(frames, t) is None]:
            raise SpecError(
                f"the instruction quotes {hidden}, an internal id no screen shows: name the item by what the screen"
                " shows (its title, name or text) and quote that instead"
            )
        return reply

    for attempt in range(MAX_RETRIES + 1):
        last.clear()
        try:
            reply = generator.ask(
                asked, reply_model(trace.family), stage=STAGE, call_id=call_id if attempt == 0 else None,
                context={**context, "attempt": attempt}, check=compiles,
            )  # fmt: skip
            return spec_of(reply)
        except (InvalidCandidate, SpecError) as e:
            if attempt == MAX_RETRIES:
                raise
            asked = [*asked, *_retry(last[0] if last else None, e)]
    raise AssertionError("unreachable")


def _retry(reply: AuthorReply | DesktopAuthorReply | None, error: Exception) -> list[dict]:
    """The refused reply as the author's turn and the refusal as the next ask, so the author fixes what failed."""
    raw = error.raw if isinstance(error, InvalidCandidate) else None
    said = reply.model_dump_json(by_alias=True) if reply is not None else str(raw or "(no reply object)")
    why = f"That reply was refused: {type(error).__name__}: {error}. Write the whole reply again, fixing that."
    return [{"role": "assistant", "content": said}, {"role": "user", "content": why}]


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
        "changes": [
            {**describe(c), **(_label(c) if trace.family == "desktop" else _row_key(c, trace.start))} for c in changes
        ],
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


def _label(change: Change) -> dict:
    """A desktop setting's label as the app shows it, ``{"label": None}`` for a setting with none."""
    if change.source == "files":
        return {}
    label = desktop_spec.label_of(change.source, change.keys)
    return {"label": f"{label['label']} ({label['where']})" if label else None}


def _row_key(change: Change, start: Bundle) -> dict:
    """The natural key of the innermost row the change's path selects by a generated id, or by its key in a map keyed
    by its rows' ids, as ``{"row_key": ...}``."""
    for i in reversed(range(1, len(change.keys))):
        step = change.keys[i]
        container = resolve(start.sources.get(change.source), render(change.keys[:i]))
        if isinstance(step, tuple) and _generated(step[0]):
            rows = table(container)
            row = next((r for r in rows or [] if isinstance(r, dict) and str(r.get(step[0])) == str(step[1])), None)
        elif isinstance(step, str) and isinstance(container, dict) and table(container) is not None:
            rows, row = table(container), container.get(step)
        else:
            continue
        other = counterparty_fields(change.source, change.keys[:i])
        key = natural_key(row, rows, other) if row is not None else None
        return {"row_key": key} if key else {}
    return {}


def _short(value: Any) -> Any:
    text = json.dumps(value, ensure_ascii=False, default=str)
    return value if len(text) <= MAX_TEXT else text[:MAX_TEXT] + "…"
