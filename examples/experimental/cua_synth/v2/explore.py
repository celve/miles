"""S1 explore (design §3): a planner cell, explored live on the family's X11 training template, saved as a trimmed trace.

A try runs Pillar 1's own episode loop (``pillar1.agent.run_episode``) on ``x11.open_screen(..., evidence=dir)``: the
training action space, screen size, turn cap and system prompt, with screenshots the only thing the model sees. Its
task text is the explorer prompt, built from the planner's ``CellBrief`` alone (D5). Each frame's screenshot and its
on-screen text with boxes are saved beside the bundles for the author and the visibility rule; the text is read over
DevTools from inside the sandbox and never shown to the model.

After the episode the trace is judged against the app's no-op masks, and the first that holds drops the try, booked
against its cell with ``Planner.fail``:

| drop | when |
| --- | --- |
| ``seed_invalid`` | a seeded start patch fails ``check_record`` or the scope check, or replaces other than whole lists
that stay the same across unseeded resets (``comparable``); or, after the episode, the seeded start differs from the
unseeded one by other than one added or edited row, or a text it must show is no value written in that row or is
already in the unseeded start (``seed_row``, ``Seed.problem``) |
| ``seed_unseen`` | a seed's text is not a whole, untruncated, uncovered text on the start screen, or the app's unseeded
start screen shows it (``witnessed``); a seed shown only later is deferred |
| ``empty`` | the masked change is navigation only (``diff.drop_reason``) |
| ``second_app`` | an app other than the cell's may have written it (``diff.drop_reason``) |
| ``too_deep`` | the trimmed trajectory takes more than 70% of the turn cap |
| ``infra`` | the sandbox or model endpoint failed on the try and on ``INFRA_RERUNS`` reruns at the same seed |
| ``setup:app_launch`` | the app's no-op masks cannot be learned: the launcher's search does not reopen it, or no desktop reset launches it (a harness gap, not rerun) |

A kept try stays pending in the planner, for the author and S6 to ``accept`` with its change signature. Its directory,
``<out>/tries/<try id>/``, holds ``raw/`` (the trace as the harness wrote it), ``trace/`` (start, the steps up to the
trimmed depth, and an end bundle of that step's state), each with ``frames/<n>.png`` and ``frames/<n>.json``, and
``explore.json``. A dropped try keeps ``raw/`` and ``explore.json``.

    python -m examples.experimental.cua_synth.v2.explore probe <out> --base-url URL --tries 50 [--concurrency 4]
    python -m examples.experimental.cua_synth.v2.explore report <out>

Needs the AgentENV variables (``E2B_API_URL``, ``E2B_SANDBOX_URL``, ``E2B_API_KEY_FILE``), the MobileGym template this
checkout builds, and ``MOBILEGYM_ROOT`` for the offline judge. A desktop cell (``--inventory inventory/desktop.json
--allow-provisional``) runs on ``scalecua-desktop-home-d6345b87a8``: its app launched on a seed document
(``DESKTOP_APPS``, ``desktop_parity.reset``, never ``open``), the settle step taking the end bundle, frames saved without
text, the template's volatile masks from ``desktop_masks.json`` (refused on another template), and no seeds.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import dataclasses
import json
import re
import shlex
import shutil
import statistics
import time
import traceback
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import httpx
from examples.experimental.browser_page.episode import _chat
from examples.experimental.browser_page.sandbox import SandboxSpec
from examples.experimental.cua_synth.calls import CallLog, ModelCall
from examples.experimental.cua_synth.runtime_catalog import RuntimeTaskRecord
from examples.experimental.cua_synth.v2 import desktop_parity, desktop_spec, parity, split_policy
from examples.experimental.cua_synth.v2.bundle import Bundle, BundleError, Episode, Trace, TraceWriter, write_atomic
from examples.experimental.cua_synth.v2.diff import (
    Key,
    Masks,
    NoopRun,
    diff,
    drop_reason,
    learn_masks,
    learn_reset_masks,
    material,
    render,
    taken,
    trim,
)
from examples.experimental.cua_synth.v2.inventory import INVENTORY_DIR, Cell, Inventory
from examples.experimental.cua_synth.v2.planner import COMPOUND_SHARE, MAX_DEPTH_SHARE, CellBrief, Planner, Try
from examples.experimental.pillar1 import agent, records, transport
from examples.experimental.pillar1.records import MobileGymTask, RecordError, Task
from examples.experimental.pillar1.x11 import TURN_CAPS, open_screen
from examples.experimental.pillar1.x11_chrome import session as x11_chrome

from miles.rollout.agentic.errors import InfraAbort

SCHEMA = "cua_synth.v2.explore/1"
FRAME_SCHEMA = "cua_synth.v2.frame/1"
STAGE = "explore"
INFRA_RERUNS = 2
SANDBOX_TTL_S = 1200
APP_LAUNCH = "setup:app_launch"
# each desktop app a cell explores, by the ``desktop_parity`` reset that launches it on its seed document
DESKTOP_APPS = {
    "writer": "writer",
    "impress": "impress",
    "text_editor": "gedit",
    "vlc": "vlc",
    "gimp": "gimp",
    "chrome": "chrome",
}
_FIELD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
DROPS = ("seed_invalid", "seed_unseen", "empty", "second_app", "too_deep", "infra", APP_LAUNCH)

# Every text node and filled field on the page, with its box in X11 screen pixels (the page is the whole --app
# window, scaled by the device scale factor); text that is hidden, fully clipped, covered by another layer at its
# centre, or in a password field is left out, and cut-off text is truncated.
_PAGE_JS = r"""
  const s = devicePixelRatio, x0 = screenX, y0 = screenY + (outerHeight - innerHeight) * s
  const screenBox = r => [x0 + r.left * s, y0 + r.top * s, x0 + r.right * s, y0 + r.bottom * s].map(Math.round)
  const visible = e => !e.checkVisibility || e.checkVisibility({opacityProperty: true, visibilityProperty: true})
  const clip = (e, r) => {
    let box = {left: 0, top: 0, right: innerWidth, bottom: innerHeight}, cut = false
    // body's overflow belongs to the viewport (CSS overflow propagation): its own box, 0 tall here, clips nothing
    for (let a = e; a && a !== document.body && a !== document.documentElement; a = a.parentElement) {
      const st = getComputedStyle(a)
      if (st.textOverflow === 'ellipsis' && a.scrollWidth > a.clientWidth) cut = true
      if (st.overflowX !== 'visible' || st.overflowY !== 'visible') {
        const b = a.getBoundingClientRect()
        box = {left: Math.max(box.left, b.left), top: Math.max(box.top, b.top),
               right: Math.min(box.right, b.right), bottom: Math.min(box.bottom, b.bottom)}
      }
    }
    const inside = r.left >= box.left - 1 && r.top >= box.top - 1 && r.right <= box.right + 1 && r.bottom <= box.bottom + 1
    const shown = r.right > box.left && r.bottom > box.top && r.left < box.right && r.top < box.bottom
    if (!shown) return null
    const x = (Math.max(r.left, box.left) + Math.min(r.right, box.right)) / 2
    const y = (Math.max(r.top, box.top) + Math.min(r.bottom, box.bottom)) / 2
    const hit = document.elementFromPoint(x, y)
    const onTop = hit && (hit === e || e.contains(hit) || hit.contains(e))
    return onTop ? {truncated: cut || !inside, x, y, hit} : null
  }
"""
FRAME_JS = (
    "(() => {"
    + _PAGE_JS
    + r"""  const texts = []
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT)
  for (let n; (n = walker.nextNode());) {
    const text = n.textContent.replace(/\s+/g, ' ').trim(), e = n.parentElement
    if (!text || !e || !visible(e)) continue
    const range = document.createRange(); range.selectNodeContents(n)
    const r = range.getBoundingClientRect()
    if (r.width < 1 || r.height < 1) continue
    const c = clip(e, r)
    if (c) texts.push({text, box: screenBox(r), truncated: c.truncated})
  }
  for (const e of document.querySelectorAll('input:not([type=password]):not([type=hidden]), textarea')) {
    const text = (e.value || '').replace(/\s+/g, ' ').trim(), r = e.getBoundingClientRect()
    if (!text || !visible(e) || r.width < 1 || r.height < 1) continue
    const c = clip(e, r)
    if (c) texts.push({text, box: screenBox(r), truncated: c.truncated || e.scrollWidth > e.clientWidth})
  }
  return {viewport: [Math.round(innerWidth * s), Math.round(innerHeight * s)], texts}
})()"""
)
# MobileGym's declared navigation controls on screen (``data-trigger``, its DOM tagging contract; a control that
# changes state carries ``data-action`` instead), each with its id, params, box and the screen point a tap hits it at:
# the centre of its visible part, kept only where that point hits the trigger itself or what it holds, with no
# ``data-action`` on the hit or above it, whose handler the tap's event would reach
TRIGGERS_JS = (
    "(() => {"
    + _PAGE_JS
    + r"""  const acted = (hit, e) => !e.contains(hit) || hit.closest('[data-action]') !== null
  const triggers = []
  for (const e of document.querySelectorAll('[data-trigger]')) {
    const r = e.getBoundingClientRect()
    if (!visible(e) || r.width < 1 || r.height < 1) continue
    const c = clip(e, r)
    if (!c || acted(c.hit, e)) continue
    triggers.push({id: e.dataset.trigger, params: e.dataset.triggerParams || null, box: screenBox(r),
                   point: [Math.round(x0 + c.x * s), Math.round(y0 + c.y * s)]})
  }
  return {triggers}
})()"""
)
# the system back the apps' own back controls route to (os/hooks/useTriggerGestures.ts), not the edge swipe, which a
# reader takes as a page turn
BACK_JS = "(() => { window.__OS__.handleBack(); return true })()"


def _page_cmd(js: str) -> str:
    """A shell command that prints ``js`` evaluated on the page, run as root in the sandbox beside the guest server's
    own DevTools client."""
    py = f"""import asyncio, json, aiohttp, cdp
async def main():
    async with aiohttp.ClientSession() as http:
        tabs = await cdp.list_tabs(http)
        async with cdp.open_tab(http, tabs[0]) as page:
            print(json.dumps(await page.evaluate({json.dumps(js)}, 30), ensure_ascii=False))
asyncio.run(main())
"""
    return f"PYTHONPATH=/opt/x11-chrome:/opt/x11-chrome/lib python3 -c {shlex.quote(py)}"


_FRAME_CMD = _page_cmd(FRAME_JS)
_TRIGGERS_CMD = _page_cmd(TRIGGERS_JS)
_BACK_CMD = _page_cmd(BACK_JS)


class FrameReadError(InfraAbort):
    """The in-sandbox DevTools read of the frame text failed: an infra failure while learning masks or reopening an
    app, and a recorded gap in an episode's frames."""


class MaskError(RuntimeError):
    """The app's no-op runs could not be made: the launcher's search never brought it to the front."""


class IncompleteTrace(BundleError):
    """A trace whose end was never captured, or whose capture logged an error: its last state is not the episode's."""


def complete(path: Path) -> Trace:
    """The trace at ``path``, refused unless its end bundle was captured with no capture error."""
    trace = Trace.load(path)
    if trace.end is None or trace.errors:
        raise IncompleteTrace(f"{path}: end captured: {trace.end is not None}; errors: {list(trace.errors)[:3]}")
    return trace


@dataclass(frozen=True)
class Seed:
    """Data written before a try: a ``__SIM__`` start patch of the cell's app, and the texts that must show on screen."""

    patch: dict
    shown: tuple[str, ...]

    def __post_init__(self):
        shown = self.shown
        if not isinstance(self.patch, dict) or not isinstance(shown, tuple) or not shown:
            raise ValueError(f"a seed is a patch and at least one text it shows, not {self.patch!r}, {shown!r}")
        if not all(isinstance(t, str) and t.strip() for t in shown):
            raise ValueError(f"a seed's texts are non-blank strings, not {shown!r}")

    @classmethod
    def from_dict(cls, body: dict) -> Seed:
        shown = body.get("shown")
        if not isinstance(shown, list):
            raise ValueError(f'a seed is {{"patch": {{...}}, "shown": ["text", ...]}}, not {body!r}')
        return cls(body.get("patch"), tuple(shown))

    def problem(self, written: list[str], unseeded: dict) -> str | None:
        """Why a sighting of ``shown`` would not show the seeded row: a text that is not one of the values ``written``
        in it (or a whole line of one), or that the unseeded start state (its sources) already holds."""
        values = {_words(line) for v in written for line in (v, *v.splitlines())}
        stock = [_words(v) for v in _strings(unseeded)]
        for text in self.shown:
            if _words(text) not in values:
                return f"{text!r} is no value the seed writes in its row"
            if any(_words(text) in v for v in stock):
                return f"{text!r} is already in the unseeded start state"
        return None


def _words(text: str) -> str:
    return " ".join(text.split())


def _strings(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        value = list(value.values())
    return [s for v in value for s in _strings(v)] if isinstance(value, list) else []


def comparable(patch: dict, reset: Masks) -> str | None:
    """Why the seeded start could not be compared soundly with the unseeded one, or None: a seed patch replaces whole
    lists of one app by plain field name (``{"apps": {app: {field: [rows]}}}``), none of which differs between
    unseeded resets, so every difference in them is the patch's; other patch syntax is refused, not modelled."""
    apps = patch.get("apps")
    if set(patch) != {"apps"} or not isinstance(apps, dict) or len(apps) != 1:
        return f'a seed patch is {{"apps": {{app: {{field: [rows]}}}}}}, not {list(patch)}'
    ((app, fields),) = apps.items()
    if not isinstance(fields, dict) or not fields:
        return f"a seed patch replaces at least one list of {app}"
    for name, rows in fields.items():
        if not _FIELD.fullmatch(name) or not isinstance(rows, list):
            return f"a seed patch replaces whole lists by plain field name, not {app}.{name} = {type(rows).__name__}"
        if any(source == "apps" and keys[:2] == (app, name)[: len(keys)] for source, keys in reset.patterns):
            return f"apps:{app}.{name} differs between unseeded resets, so the seeded start cannot be compared there"
    return None


def seed_row(seeded: Bundle, unseeded: Bundle, reset: Masks) -> tuple[tuple[str, tuple[Key, ...]], list[str]]:
    """The one list row a ``comparable`` seed patch added or edited, as ``(source, keys)``, and the strings it wrote
    there: the seeded start against the unseeded one, less what differs between resets. ``ValueError`` when the patch
    changed anything else, since a second record it writes could stand in for this one on screen."""
    changes = material(diff(unseeded, seeded), reset)
    rows = {_row(c.source, c.keys) for c in changes}
    where = [f"{c.source}:{c.path} ({c.kind})" for c in changes][:6]
    if len(rows) != 1 or None in rows:
        raise ValueError(f"the seed changes {len(changes)} paths, not one added or edited row: {where}")
    (row,) = rows
    if any(c.kind == "removed" and c.keys == row[1] for c in changes):
        raise ValueError(f"the seed removes the row {where}")
    return row, [s for c in changes for s in _strings(c.after)]


def _row(source: str, keys: tuple[Key, ...]) -> tuple[str, tuple[Key, ...]] | None:
    selectors = [i for i, k in enumerate(keys) if isinstance(k, tuple)]
    return (source, keys[: selectors[-1] + 1]) if selectors else None


# ---- the try's prompt, record and task -------------------------------------------------------------------------


def explore_prompt(brief: CellBrief) -> str:
    """The explorer's task text: the cell's wording, its accepted changes, value seeds and a depth target only."""
    desktop = brief.cell_id.startswith("desktop/")
    lines = [f"Explore this {'computer' if desktop else 'phone'} as a curious user would: {brief.wording}."]
    if brief.goals == 1 and desktop:
        lines.append("Make one real change and save it, not just a look around. Stay in this one app.")
    elif brief.goals == 1:
        lines.append("Make one real change that is saved in the app, not just a look around. Stay in this one app.")
    else:
        lines.append(
            f"Make {brief.goals} related real changes in this one session, each saved in the app, not just a look"
            " around: for example two settings on the same screen, a new item and two of its details, or an edit and"
            " a setting it calls for. Stay in this one app."
        )
    if brief.memory:
        lines.append("These changes were already made in earlier sessions; make a different kind of change:")
        lines += [f"- {m}" for m in brief.memory]
    lines.append(f"When you need to type something, use values such as: {', '.join(brief.value_seeds)}.")
    aim = "a change that takes" if brief.goals == 1 else "changes that take"
    lines.append(
        f"Aim for {aim} about {brief.depth_target} steps{'' if brief.goals == 1 else ' in all'}, then call done."
    )
    return "\n".join(lines)


def explore_record(cell: Cell, brief: CellBrief, seed: Seed | None = None) -> RuntimeTaskRecord:
    """A v2 record for the try: the cell's app reset with its seed patches, or a desktop app launched on its document
    (``DESKTOP_APPS``); its verifier is a placeholder, as the change is read from the trace, never judged."""
    if cell.substrate == "desktop":
        return _desktop_record(cell, brief, seed)
    if cell.substrate != "mobilegym":
        raise ValueError(f"{cell.id}: {cell.substrate} cells are not explored")
    reset: dict[str, Any] = {"apps": [cell.app]}
    if seed is not None:
        reset["patches"] = [seed.patch]
    verifier = {"assertions": [{"path": cell.app, "op": "nonempty"}], "expected_changes": []}
    return RuntimeTaskRecord(
        id=f"cua_synth:explore-{_slug(brief.try_id)}",
        template=records.mobilegym_pin(),
        instruction=explore_prompt(brief),
        reset=reset,
        verify={"lang": "mobilegym-assert", "source": json.dumps(verifier), "reward": "success"},
        split="train",
        family=cell.family,
    )


def _desktop_record(cell: Cell, brief: CellBrief, seed: Seed | None) -> RuntimeTaskRecord:
    if seed is not None:
        raise RecordError(f"{cell.id}: a desktop try is not seeded")
    if not launchable(cell):
        raise MaskError(f"{cell.id}: no reset launches {cell.app} on the desktop template")
    desktop_spec.check_template(desktop_parity.TEMPLATE)
    return RuntimeTaskRecord(
        id=f"cua_synth:explore-{_slug(brief.try_id)}",
        template=desktop_parity.TEMPLATE,
        instruction=explore_prompt(brief),
        reset=desktop_parity.reset(DESKTOP_APPS[cell.app]),
        verify={"lang": "python-reward", "source": 'print("REWARD: 0.0")\n', "reward": "success"},
        split="train",
        family=cell.family,
    )


def launchable(cell: Cell) -> bool:
    """Whether a reset can launch the cell's app on its substrate's template; the planner never hands out the others."""
    return cell.substrate != "desktop" or cell.app in DESKTOP_APPS


def explore_task(record: RuntimeTaskRecord, t: Try) -> Task:
    """The record materialized as training does (``check_record`` and the scope check included), its task row
    carrying the try's frozen seed. A bare MobileGym task's start state does not read the seed; it is recorded."""
    task = records.materialize(record)
    if not isinstance(task, MobileGymTask):
        return task
    return MobileGymTask(task.record, {**task.task, "task_seed": t.seed}, task.template, task.reward)


def _slug(try_id: str) -> str:
    return try_id.replace("/", "__").replace("#", "-")


# ---- frames ----------------------------------------------------------------------------------------------------


async def read_frame(session: x11_chrome.ChromeSession) -> dict:
    """The page's on-screen text with boxes, read over DevTools from inside the sandbox."""
    result = await session.run(_FRAME_CMD, user="root", timeout_s=60)
    if result.exit_code:
        raise FrameReadError(
            "FrameReadFailed", f"frame text read exited {result.exit_code}: {(result.stderr or '')[-500:]}"
        )
    return json.loads(result.stdout)


async def read_triggers(session: x11_chrome.ChromeSession) -> list[dict]:
    """The navigation triggers on screen (``TRIGGERS_JS``), read as ``read_frame`` reads text."""
    result = await session.run(_TRIGGERS_CMD, user="root", timeout_s=60)
    if result.exit_code:
        raise FrameReadError(
            "FrameReadFailed", f"trigger read exited {result.exit_code}: {(result.stderr or '')[-500:]}"
        )
    return json.loads(result.stdout)["triggers"]


class FramedScreen:
    """A Pillar 1 screen that also saves each observed frame's screenshot and on-screen text under ``frames``; the
    frame number is the guest's (``Bundle.frame``): 0 at the first observe, one more per action."""

    def __init__(self, screen, frames: Path):
        self._screen, self.frames, self.frame = screen, frames, -1
        # what run_episode reads of a screen
        self.family, self.size, self.max_turns = screen.family, screen.size, screen.max_turns
        self.instruction, self.session, self.act = screen.instruction, screen.session, screen.act
        self.end_episode = screen.end_episode
        self.errors: list[str] = []
        frames.mkdir(parents=True, exist_ok=True)

    async def observe(self, action) -> bytes:
        png = await self._screen.observe(action)
        self.frame += 1
        (self.frames / f"{self.frame}.png").write_bytes(png)
        if self.family == "desktop":
            return png  # a desktop frame has no DevTools page to read text from
        try:
            body = await read_frame(self._screen.session)
        except Exception as e:
            if isinstance(e, InfraAbort) and not isinstance(e, FrameReadError):
                raise
            self.errors.append(f"frame {self.frame}: {type(e).__name__}: {e}"[:500])
            return png
        frame = {"schema": FRAME_SCHEMA, "frame": self.frame, "viewport": body["viewport"], "texts": body["texts"]}
        (self.frames / f"{self.frame}.json").write_text(json.dumps(frame, ensure_ascii=False))
        return png


def witnessed(frames: Path, stock_frame: dict, text: str) -> bool:
    """Whether the start screen shows ``text`` as a whole, untruncated text and the app's unseeded start screen holds
    it nowhere: the two resets differ only by the seed's one row (``seed_row``), so the text on screen is that row's.
    """
    start = frames / "0.json"
    if not start.exists():
        return False
    texts = json.loads(start.read_text())["texts"]
    shown = any(_words(t["text"]) == _words(text) and not t["truncated"] for t in texts)
    return shown and not any(_words(text) in _words(t["text"]) for t in stock_frame["texts"])


# ---- judging and trimming a trace ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Assessment:
    drop: str | None
    scope: str | None  # ``diff.drop_reason`` alone: None when the change is non-empty and the cell's app's
    cut: int | None  # ``diff.trim``: None when only the end bundle shows the whole change
    depth: int  # actions in the trimmed trajectory
    changes: tuple[str, ...]  # the masked change, ``source:path``
    seen: dict[str, int | None] = field(default_factory=dict)  # each seed text and the frame it showed on (0 or None)


def max_depth(family: str) -> int:
    return int(TURN_CAPS[family] * MAX_DEPTH_SHARE)


def assess(
    trace: Trace, masks: Masks, app: str, seed: Seed | None, frames: Path, stock_frame: dict | None = None
) -> Assessment:
    """The try's drop, if any, in ``DROPS`` order, with its trimmed depth and masked change; a seed counts as seen only
    on the start screen against the app's unseeded one (``witnessed``), a sighting the author always gets."""
    changes = material(diff(trace.start, trace.last), masks)
    paths = tuple(f"{c.source}:{c.path}" for c in changes)
    cut = trim(trace, masks)
    depth = taken(trace) if cut is None else cut
    shown = seed.shown if seed is not None else ()
    seen = {text: 0 if witnessed(frames, stock_frame, text) else None for text in shown}
    scope = drop_reason(trace, masks, [app])
    if any(frame is None for frame in seen.values()):
        drop = "seed_unseen"
    else:
        drop = scope or ("too_deep" if depth > max_depth(trace.family) else None)
    return Assessment(drop, scope, cut, depth, paths, seen)


def _last_bundle(trace: Trace, cut: int | None) -> Bundle:
    if cut is None:
        return trace.last
    return next((b for b in trace.steps if b.step == cut), trace.start)


def write_trimmed(trace: Trace, cut: int | None, raw: Path, dest: Path) -> Trace:
    """``trace`` cut to its first ``cut`` actions (``diff.trim``), ending on the state after the last of them as a
    finished episode (a synthetic ``COMPLETE``; the raw episode is kept in ``meta.raw_episode``), or whole with its own
    end for None; the frames those bundles show are copied along."""
    kept = list(trace.steps) if cut is None else [b for b in trace.steps if b.step <= cut]
    last = _last_bundle(trace, cut)
    writer = TraceWriter(dest, family=trace.family, record=trace.record, template=trace.template)
    writer.add(trace.start)
    for bundle in kept:
        writer.add(bundle)
    raw_episode = None if trace.end is None or trace.end.episode is None else dataclasses.asdict(trace.end.episode)
    meta = {**{k: v for k, v in last.meta.items() if k != "action"}, "trimmed_from": len(trace.steps)}
    if cut is None:
        writer.add(dataclasses.replace(trace.end, meta={**trace.end.meta, "trimmed_from": len(trace.steps)}))
    else:
        episode = Episode("COMPLETE", len(kept), "")
        writer.add(
            Bundle(
                family=trace.family,
                kind="end",
                sources=last.sources,
                step=len(kept),
                frame=last.frame,
                episode=episode,
                meta={**meta, "raw_episode": raw_episode},
            )
        )
    frames = dest / "frames"
    frames.mkdir(exist_ok=True)
    for n in range(0, (last.frame if last.frame is not None else 0) + 1):
        for suffix in (".png", ".json"):
            if (source := raw / "frames" / f"{n}{suffix}").exists():
                shutil.copyfile(source, frames / source.name)
    return Trace.load(dest)


# ---- volatile masks ----------------------------------------------------------------------------------------------


SEARCH = ("搜索", "Search")  # the launcher's search capsule, by locale
NOOP_KINDS = ("still", "wait", "reopen")
TAB_BAR_TOP = 1150  # a trigger whose box starts below this sits in the app's bottom tab bar
BROWSE_WAIT_S = 1.0


class MaskStore:
    """Each app's no-op masks, learned once per run from ``NOOP_KINDS`` on fresh resets (left alone; left over a
    minute; home and reopened through the launcher's search) and saved at ``<out>/masks/<app>.json``, with what a
    fourth reset, ``browse``d, changed beyond them and ``diff.NAVIGATION`` as ``navigation_candidates`` in its meta:
    never masked, since a tap can still write a task's state, but listed for ``NAVIGATION`` (``report``); beside the
    app's
    stock state (``<app>.stock.json``: the first run's unseeded start and its start screen's text); every no-op run's
    sandbox seconds, failed
    ones included, add up in ``setup_s.json``."""

    def __init__(self, out: Path, spec: SandboxSpec):
        self.dir, self.spec = out / "masks", spec
        self._locks: dict[str, asyncio.Lock] = {}

    def path(self, app: str) -> Path:
        return self.dir / f"{app}.json"

    def stock(self, app: str) -> dict:
        """The app at an unseeded reset: its own store (``app``), the os store and the start screen (``frame``)."""
        if app in DESKTOP_APPS:
            return {"frame": {"texts": []}}
        return json.loads((self.dir / f"{app}.stock.json").read_text())

    def unseeded(self, app: str) -> tuple[Bundle, Masks]:
        """The start bundle of the app's unseeded reset (the "still" no-op run, as ``stock``) and the paths that differ
        between its no-op runs' resets (``learn_reset_masks``), read from the runs ``get`` saved."""
        runs = []
        for kind in ("still", "wait", "reopen"):
            trace = complete(self.dir / "noop" / app / kind)
            runs.append(NoopRun(trace.start, trace.last, opened_app=kind == "reopen"))
        return runs[0].start, learn_reset_masks(runs, family="mobilegym", app=app)

    def setup_s(self) -> dict[str, float]:
        path = self.dir / "setup_s.json"
        return json.loads(path.read_text()) if path.exists() else {}

    async def get(self, cell: Cell, task: Task) -> Masks:
        if cell.substrate == "desktop":
            desktop_spec.check_template(task.record.template)
            return desktop_spec.masks()
        async with self._locks.setdefault(cell.app, asyncio.Lock()):
            saved = self.dir / f"{cell.app}.stock.json"
            if self.path(cell.app).exists() and saved.exists() and "frame" in json.loads(saved.read_text()):
                masks = Masks.from_dict(json.loads(self.path(cell.app).read_text()))
                # a draft of this store learned masks from the browse run too (meta ``kinds``): relearned
                if "browse" not in masks.meta.get("kinds", ()):
                    return masks
            screen: dict = {}
            runs = [await self._noop(cell, task, kind, screen) for kind in NOOP_KINDS]
            masks = learn_masks(runs, family="mobilegym", app=cell.app, template=task.template)
            browsed = await self._noop(cell, task, "browse", screen)
            found = sorted({f"{c.source}:{c.path}" for c in material(diff(browsed.start, browsed.end), masks)})
            masks = Masks(masks.patterns, {**masks.meta, "navigation_candidates": found})
            start = runs[0].start.sources
            stock = {"app": start["apps"].get(cell.app), "os": start["os"], "frame": screen}
            write_atomic(saved, json.dumps(stock, ensure_ascii=False).encode())
            write_atomic(self.path(cell.app), json.dumps(masks.to_dict(), ensure_ascii=False, indent=1).encode())
            return masks

    async def _noop(self, cell: Cell, task: MobileGymTask, kind: str, screen: dict) -> NoopRun:
        evidence = self.dir / "noop" / cell.app / kind
        if evidence.exists():
            shutil.rmtree(evidence)
        started = time.monotonic()
        try:
            async with x11_chrome.open_session(task, self.spec, evidence=evidence) as session:
                await session.observe()
                if kind == "still":
                    screen.update(await read_frame(session))
                if kind == "wait":
                    await parity.act(session, "wait", {"seconds": parity.NOOP_WAIT_S})
                elif kind == "reopen":
                    await reopen(session, cell)
                elif kind == "browse":
                    await browse(session, cell)
                await session.verify(None, "max_turns")
        finally:
            spent = self.setup_s()
            spent[cell.app] = round(spent.get(cell.app, 0.0) + time.monotonic() - started, 1)
            self.dir.mkdir(parents=True, exist_ok=True)
            write_atomic(self.dir / "setup_s.json", json.dumps(spent, sort_keys=True).encode())
        trace = complete(evidence)
        return NoopRun(trace.start, trace.last, opened_app=kind in ("reopen", "browse"))


async def reopen(session: x11_chrome.ChromeSession, cell: Cell) -> None:
    """Home, then the app again through the launcher's search, as a user reaches any app on any page; refused unless
    the app is in front afterwards."""
    await parity.act(session, *parity.HOME)
    await parity.act(session, "click", _centre(await read_frame(session), SEARCH, "the launcher's search"))
    await parity.act(session, "type", {"text": cell.app})
    names = app_names(cell)
    await parity.act(session, "click", _centre(await read_frame(session), names, f"a search result {names}"))
    await parity.act(session, "wait", {"seconds": 2.0})
    front = ((await session.client.snapshot()).get("state") or {}).get("os", {}).get("activeAppId")
    if front != cell.app:
        raise MaskError(f"{cell.app}: the launcher's search brought {front!r} to the front")


async def browse(session: x11_chrome.ChromeSession, cell: Cell) -> None:
    """Reopen the app, then visit its main screens: each tab of its bottom tab bar (the start screen alone when it has
    none), and from each, its first list item (a trigger with params) and its first other trigger, each left again by
    the system back. Only declared navigation is tapped (``TRIGGERS_JS``), each found again on the screen it is tapped
    on; it stops where it cannot get back or a tab is gone, and an app that tags no trigger is only reopened."""
    await reopen(session, cell)
    triggers = await read_triggers(session)
    tabs = sorted((t for t in triggers if t["box"][1] >= TAB_BAR_TOP), key=lambda t: t["box"][0])
    tapped: set[str] = set()
    for tab in tabs or [None]:
        if tab is not None:
            here = [t for t in await read_triggers(session) if (t["id"], t["params"]) == (tab["id"], tab["params"])]
            if not here:
                return
            await _tap(session, here[0])
        home = await _where(session)
        for item in (True, False):
            pick = _opening(await read_triggers(session), tapped, item)
            if pick is None:
                continue
            tapped.add(pick["id"])
            await _tap(session, pick)
            if not await _return(session, cell, home):
                return


def _opening(triggers: list[dict], tapped: set[str], item: bool) -> dict | None:
    """A screen's first not yet tapped list item (a trigger with params) or other trigger, the tab bar and back left
    out."""
    fresh = [t for t in triggers if t["box"][1] < TAB_BAR_TOP and t["id"] != "system.back" and t["id"] not in tapped]
    return next((t for t in fresh if bool(t["params"]) == item), None)


async def _tap(session: x11_chrome.ChromeSession, trigger: dict) -> None:
    x, y = trigger["point"]
    await parity.act(session, "click", {"x": x, "y": y})
    await parity.act(session, "wait", {"seconds": BROWSE_WAIT_S})


async def _where(session: x11_chrome.ChromeSession) -> tuple[str | None, str]:
    snapshot = await session.client.snapshot()
    front = ((snapshot.get("state") or {}).get("os") or {}).get("activeAppId")
    return front, json.dumps(snapshot.get("route") or {}, sort_keys=True)


async def _return(session: x11_chrome.ChromeSession, cell: Cell, home: tuple[str | None, str]) -> bool:
    """Back to the screen ``home`` names by the system back, reopening the app if that left it; False after three."""
    for _ in range(3):
        if await _where(session) == home:
            return True
        await _back(session)
        await parity.act(session, "wait", {"seconds": BROWSE_WAIT_S})
        if (await _where(session))[0] != cell.app:
            await reopen(session, cell)
    return await _where(session) == home


async def _back(session: x11_chrome.ChromeSession) -> None:
    result = await session.run(_BACK_CMD, user="root", timeout_s=60)
    if result.exit_code:
        raise FrameReadError(
            "FrameReadFailed", f"system back exited {result.exit_code}: {(result.stderr or '')[-500:]}"
        )


def app_names(cell: Cell) -> tuple[str, ...]:
    """The names the launcher shows for the app: either half of ``app_name`` ("Phone (电话)")."""
    english, _, rest = cell.app_name.partition(" (")
    return tuple(sorted({cell.app_name, english, rest.removesuffix(")")} - {""}))


def _centre(frame: dict, texts: tuple[str, ...], what: str) -> dict:
    for t in frame["texts"]:
        if t["text"] in texts and not t["truncated"]:
            x0, y0, x1, y1 = t["box"]
            return {"x": (x0 + x1) // 2, "y": (y0 + y1) // 2}
    raise MaskError(f"no {what} on screen")


# ---- the explorer ------------------------------------------------------------------------------------------------


def _image_refs(messages: list[dict]) -> list[dict]:
    """``messages`` with each screenshot replaced by the frame file it is: Pillar 1 sends the start screen with its task
    turn and one screen per observation turn, so the n-th user turn carries frame n."""
    out, turn = [], -1
    for m in messages:
        turn += m.get("role") == "user"
        if isinstance(m.get("content"), list):
            ref = {"type": "text", "text": f"<image frames/{turn}.png>"}
            m = {**m, "content": [ref if p.get("type") == "image_url" else p for p in m["content"]]}
        out.append(m)
    return out


class Explorer:
    """Runs the planner's tries: each on a fresh sandbox, judged, booked and saved under ``out``."""

    def __init__(
        self,
        out: Path,
        planner: Planner,
        *,
        base_url: str,
        request_kwargs: dict | None = None,
        seeds: dict[str, Seed] | None = None,
        spec: SandboxSpec | None = None,
        log: CallLog | None = None,
        masks: MaskStore | None = None,
    ):
        self.out, self.planner, self.base_url = Path(out), planner, base_url
        self.request_kwargs = dict(request_kwargs or {})
        self.seeds = MappingProxyType(dict(seeds or {}))
        self.spec = spec or SandboxSpec(ttl_s=SANDBOX_TTL_S, metadata={"recipe": "cua_synth_explore"})
        self.log = log or CallLog(self.out / "calls.jsonl")
        self.masks = masks or MaskStore(self.out, self.spec)
        self.config = agent.Config.from_env()

    def cell(self, cell_id: str) -> Cell:
        return next(c for c in self.planner.cells() if c.id == cell_id)

    async def run_try(self) -> dict | None:
        """Hand out and run the next try; its ``explore.json``, or None when no cell is eligible."""
        handed = self.planner.next_try()
        if handed is None:
            return None
        return await self.explore(*handed)

    async def explore(self, t: Try, brief: CellBrief) -> dict:
        cell, seed = self.cell(t.cell_id), self.seeds.get(t.cell_id)
        home = self.out / "tries" / _slug(t.id)
        row: dict[str, Any] = {
            "schema": SCHEMA,
            "try_id": t.id,
            "cell_id": t.cell_id,
            "attempt": t.attempt,
            "seed": t.seed,
            "seeded": None if seed is None else {"patch": seed.patch, "shown": list(seed.shown)},
            "goals": brief.goals,
            "compound_share": self.planner.state.compound_share,
            "calls": 0,
            "sandbox_s": 0.0,
            "infra": [],
        }
        try:
            record = explore_record(cell, brief, seed)
            task = explore_task(record, t)
            verifier = self.config.verifier(record)
        except RecordError as e:
            return self._close(t, home, {**row, "drop": "seed_invalid", "error": str(e)})
        except MaskError as e:
            return self._close(t, home, {**row, "drop": APP_LAUNCH, "error": str(e)})
        row["template"] = task.record.template
        bare = explore_task(explore_record(cell, brief), t)
        for attempt in range(INFRA_RERUNS + 1):
            try:
                masks = await self.masks.get(cell, bare)
                stock = self.masks.stock(cell.app)
                if seed is not None:
                    unseeded, reset = self.masks.unseeded(cell.app)
                    if why := comparable(seed.patch, reset):
                        return self._close(t, home, {**row, "drop": "seed_invalid", "error": why})
                episode = await self._episode(t, record, task, verifier, home, row, attempt)
                trace = complete(home / "raw")
                break
            except MaskError as e:
                return self._close(t, home, {**row, "drop": APP_LAUNCH, "error": str(e)})
            except (InfraAbort, BundleError, OSError, httpx.HTTPError) as e:
                row["infra"].append(f"attempt {attempt}: {type(e).__name__}: {e}"[:1000])
                traceback.print_exc()
        else:
            return self._close(t, home, {**row, "drop": "infra"})
        row |= {
            "exit_status": episode["exit_status"],
            "turns": episode["pillar1"]["turns"],
            "actions": episode["pillar1"]["actions"],
            "steps": len(trace.steps),
        }
        a = assess(trace, masks, cell.app, seed, home / "raw" / "frames", stock["frame"])
        row |= {"depth": a.depth, "changes": list(a.changes), "seen": a.seen, "scope": a.scope, "drop": a.drop}
        if seed is not None:
            try:
                (source, keys), written = seed_row(trace.start, unseeded, reset)
                row["seed_row"] = f"{source}:{render(keys)}"
                if why := seed.problem(written, unseeded.sources):
                    raise ValueError(why)
            except ValueError as e:
                return self._close(t, home, {**row, "drop": "seed_invalid", "error": str(e)})
        if a.drop is None:
            write_trimmed(trace, a.cut, home / "raw", home / "trace")
        return self._close(t, home, row)

    async def _episode(
        self, t: Try, record, task: MobileGymTask, verifier, home: Path, row: dict, attempt: int
    ) -> dict:
        raw = home / "raw"
        if raw.exists():
            raw.rename(home / f"raw.attempt-{attempt - 1}")
        started = time.monotonic()
        answered: dict = {}

        async def keep(response: httpx.Response) -> None:
            await response.aread()
            answered.update(status=response.status_code, body=response.text)

        try:
            async with (
                open_screen(task, self.spec, evidence=raw) as screen,
                httpx.AsyncClient(
                    base_url=self.base_url, timeout=None, limits=transport.limits(), event_hooks={"response": [keep]}
                ) as policy,
            ):
                framed = FramedScreen(screen, raw / "frames")
                turn = 0

                async def chat(messages: list[dict], first: bool) -> dict | None:
                    nonlocal turn
                    turn += 1
                    reply, error, facts, attempts = None, None, {}, transport.Attempts()
                    answered.clear()
                    try:
                        reply = await transport.resending(
                            lambda: _chat(policy, messages, self.request_kwargs, first=first),
                            transport.STATELESS_RESENDS,
                            attempts,
                        )
                        error = None if reply is not None else "context-length refusal"
                        return reply
                    except InfraAbort as e:
                        error, facts = f"{e.exit_status}: {e}", transport.ended(e)
                        raise
                    finally:
                        row["calls"] += 1 + len(attempts.lost)
                        usage, model = _usage(answered.get("body")), str(self.request_kwargs.get("model", "default"))
                        context = {"try_id": t.id, "cell_id": t.cell_id, "attempt": attempt, "turn": turn}
                        # each resent attempt is a row of its own, stamped at its end as the turn's row is
                        for lost in attempts.lost:
                            self.log.write(
                                ModelCall(
                                    stage=STAGE,
                                    model=model,
                                    messages=_image_refs(messages),
                                    wall_s=lost.wall_s,
                                    error=f"ModelCallFailed: chat request: {lost.error}",
                                    started_at=lost.ended_at,
                                    context={**context, **lost.context()},
                                )
                            )
                        self.log.write(
                            ModelCall(
                                stage=STAGE,
                                model=model,
                                messages=_image_refs(messages),
                                reply=(reply or {}).get("content"),
                                response=answered.get("body"),
                                status=answered.get("status"),
                                prompt_tokens=usage.get("prompt_tokens") or 0,
                                completion_tokens=usage.get("completion_tokens") or 0,
                                wall_s=round(time.monotonic() - attempts.began, 3),
                                error=error,
                                context={**context, "retries": attempts.resent, **facts},
                            )
                        )

                try:
                    return await agent.run_episode(framed, record, verifier, chat, coordinates=self.config.coordinates)
                except BaseException:
                    # the end bundle is captured as the screen closes; this is how the episode ended
                    screen.end_episode("ERROR", None)
                    raise
                finally:
                    row["frame_errors"] = framed.errors
        finally:
            row["sandbox_s"] = round(row["sandbox_s"] + time.monotonic() - started, 1)

    def _close(self, t: Try, home: Path, row: dict) -> dict:
        # an infra failure is booked against the cell too (the LIN-3983 Manager's call), so it counts toward stuck
        if row["drop"] is not None:
            self.planner.fail(t.id, row["drop"])
        home.mkdir(parents=True, exist_ok=True)
        (home / "explore.json").write_text(json.dumps(row, ensure_ascii=False, indent=1))
        return row


def _usage(body: str | None) -> dict:
    try:
        return json.loads(body or "{}").get("usage") or {}
    except (ValueError, AttributeError):
        return {}


# ---- the probe ---------------------------------------------------------------------------------------------------


def report(*outs: Path) -> dict:
    """Per cell and overall: tries, the in-scope non-empty diff rate over episodes that ran (an ``exit_status``, a
    ``seed_invalid`` found after the episode included; a non-empty masked change in the cell's app alone, whatever else
    dropped the try), diff size and trimmed depth over those, drop reasons, and
    explorer calls and sandbox seconds per try, overall and ``by_goals`` (single tries against compound ones); ``setup`` lists apart each cell a harness gap kept from running, and
    ``mask_setup_s`` each app's no-op runs, failed ones included, which no try's sandbox seconds include, and
    ``navigation_candidates`` what each app's browse run changed beyond its masks, for ``diff.NAVIGATION``."""
    rows = [json.loads(p.read_text()) for out in outs for p in sorted((Path(out) / "tries").glob("*/explore.json"))]

    def summary(rows: list[dict]) -> dict:
        ran = [r for r in rows if "exit_status" in r]
        scoped = [r for r in ran if r["scope"] is None]

        def mean(values):
            return round(statistics.fmean(values), 2) if values else None

        return {
            "tries": len(rows),
            "ran": len(ran),
            "kept": sum(r["drop"] is None for r in rows),
            "in_scope_nonempty_rate": round(len(scoped) / len(ran), 3) if ran else None,
            "diff_size": mean([len(r["changes"]) for r in scoped]),
            "depth": mean([r["depth"] for r in scoped]),
            "drops": dict(sorted(Counter(r["drop"] for r in rows if r["drop"]).items())),
            "calls_per_try": mean([r["calls"] for r in rows]),
            "sandbox_s_per_try": mean([r["sandbox_s"] for r in rows]),
        }

    cells: dict[str, list[dict]] = {}
    for r in rows:
        cells.setdefault(r["cell_id"], []).append(r)
    goals = {r.get("goals", 1) for r in rows}
    setup = {r["cell_id"]: r["drop"] for r in rows if (r["drop"] or "").startswith("setup:")}
    setup_s: dict[str, float] = {}
    for out in outs:
        for app, seconds in MaskStore(Path(out), SandboxSpec()).setup_s().items():
            setup_s[app] = setup_s.get(app, 0.0) + seconds
    candidates: dict[str, set[str]] = {}
    for out in outs:
        for path in sorted((Path(out) / "masks").glob("*.json")):
            if found := json.loads(path.read_text()).get("meta", {}).get("navigation_candidates"):
                candidates.setdefault(path.stem, set()).update(found)
    return {
        "overall": summary(rows),
        "by_goals": {str(n): summary([r for r in rows if r.get("goals", 1) == n]) for n in sorted(goals)},
        "mask_setup_s": dict(sorted(setup_s.items())),
        "navigation_candidates": {app: sorted(found) for app, found in sorted(candidates.items())},
        "setup": dict(sorted(setup.items())),
        "cells": {c: summary(rs) for c, rs in sorted(cells.items())},
    }


def load_seeds(path: Path | None) -> dict[str, Seed]:
    """``{cell id: {"patch": {...}, "shown": [...]}}``: every try of the cell starts with that one seed."""
    if path is None:
        return {}
    seeds = json.loads(Path(path).read_text())
    if several := sorted(cid for cid, seed in seeds.items() if isinstance(seed, list)):
        raise ValueError(f"one seed per cell, not a list: {several[:5]}")
    return {cid: Seed.from_dict(seed) for cid, seed in seeds.items()}


def open_planner(
    out: Path,
    *,
    run_seed: str,
    inventory: Path | None = None,
    allow_provisional: bool = False,
    compound_share: float | None = None,
) -> Planner:
    inv = Inventory.load(inventory or INVENTORY_DIR / "mobilegym.json")
    splits = split_policy.load_or_create(out / "split.json", [inv])
    return Planner.open(
        out / "planner.json",
        [inv],
        splits,
        run_seed=run_seed,
        allow_provisional=allow_provisional,
        compound_share=compound_share,
        launchable=launchable,
    )


def add_compound_share(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--compound-share",
        type=float,
        default=None,
        help=f"the share of each cell's tries that ask for 2 or 3 related changes, fixed for the run (0 to 1); default"
        f" {COMPOUND_SHARE} for a new run, the saved share on resume",
    )


async def probe(explorer: Explorer, tries: int, concurrency: int) -> list[dict]:
    """Up to ``tries`` new tries, ``concurrency`` at once, each printed as it closes."""
    rows: list[dict] = []
    started = 0

    async def worker():
        nonlocal started
        while started < tries:
            started += 1
            row = await explorer.run_try()
            if row is None:
                return
            rows.append(row)
            print(json.dumps({k: row.get(k) for k in ("try_id", "drop", "depth", "changes", "calls")}), flush=True)

    await asyncio.gather(*(worker() for _ in range(concurrency)))
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    run = sub.add_parser("probe", help="run tries with no author, then print the report")
    run.add_argument("out", type=Path)
    run.add_argument("--base-url", required=True, help="the explorer model's OpenAI-compatible endpoint")
    run.add_argument("--model", default="default")
    run.add_argument("--temperature", type=float, default=None)
    run.add_argument("--max-tokens", type=int, default=None)
    run.add_argument("--tries", type=int, default=50)
    run.add_argument("--concurrency", type=int, default=4, help="sandboxes at once")
    run.add_argument("--run-seed", default="p2-probe")
    run.add_argument("--inventory", type=Path, default=None, help="default: the MobileGym one; inventory/desktop.json")
    run.add_argument(
        "--allow-provisional", action="store_true", help="hand out provisional cells (the desktop stub's)"
    )
    run.add_argument("--seeds", type=Path, default=None, help='{cell id: {"patch": {...}, "shown": [...]}}')
    add_compound_share(run)
    show = sub.add_parser("report", help="print the report of a run")
    show.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    if args.mode == "probe":
        if args.concurrency < 1 or args.tries < 1:
            parser.error("--tries and --concurrency must be at least 1")
        args.out.mkdir(parents=True, exist_ok=True)
        kwargs = {"model": args.model, "temperature": args.temperature, "max_tokens": args.max_tokens}
        explorer = Explorer(
            args.out,
            open_planner(
                args.out,
                run_seed=args.run_seed,
                inventory=args.inventory,
                allow_provisional=args.allow_provisional,
                compound_share=args.compound_share,
            ),
            base_url=args.base_url,
            request_kwargs={k: v for k, v in kwargs.items() if v is not None},
            seeds=load_seeds(args.seeds),
            spec=SandboxSpec(ttl_s=SANDBOX_TTL_S, max_live=args.concurrency, metadata={"recipe": "cua_synth_explore"}),
        )
        with contextlib.closing(explorer.log):
            asyncio.run(probe(explorer, args.tries, args.concurrency))
    summary = report(args.out)
    (args.out / "report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
