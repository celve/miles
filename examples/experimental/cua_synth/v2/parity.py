"""Live and archived scores of MobileGym evidence bundles on the X11 training template, and a replay diagnostic.

Each trace is a synthesized record with an ``assert`` verifier, scripted xdotool actions (no model), the answer the
episode ends with and how it ends (``x11_chrome.session.STOP_REASONS``). ``record`` runs each from a fresh reset, scores it live through
``session.verify`` and offline from its saved bundles, and compares the two reports. ``noop`` learns each app's
volatile masks from three runs that do nothing, one of them leaving and reopening the app, and what differs between
their resets. ``replay`` reruns the recorded actions from fresh resets: a replay reaches the same masked end state when
its reset matches the original's up to the reset masks and its masked change matches up to generated ids and clock
stamps (``diff.run_signature``). ``report`` summarizes the three.

Run from the celve/miles checkout with the AgentENV variables (``E2B_API_URL``, ``E2B_SANDBOX_URL``,
``E2B_API_KEY_FILE``) and ``MOBILEGYM_ROOT`` (a MobileGym checkout at the template's commit) set:

    python -m examples.experimental.cua_synth.v2.parity record <out> [trace ...]
    python -m examples.experimental.cua_synth.v2.parity noop <out> [app ...]
    python -m examples.experimental.cua_synth.v2.parity replay <out> [trace ...]
    python -m examples.experimental.cua_synth.v2.parity rescore <out> [trace ...]   # replays compared again, offline
    python -m examples.experimental.cua_synth.v2.parity report <out>
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import traceback
from pathlib import Path

from examples.experimental.browser_page.sandbox import SandboxSpec
from examples.experimental.cua_synth.v2.bundle import Trace
from examples.experimental.cua_synth.v2.diff import (
    Masks,
    NoopRun,
    diff,
    drop_reason,
    learn_masks,
    learn_reset_masks,
    material,
    run_signature,
    trim,
)
from examples.experimental.cua_synth.v2.verify import verify_trace
from examples.experimental.pillar1.records import MobileGymTask
from examples.experimental.pillar1.x11_chrome import session as x11_chrome

# a swipe up from the gesture bar: MobileGym's home gesture on the 576x1280 X11 phone
HOME = ("drag", {"x1": 288, "y1": 1272, "x2": 288, "y2": 700})
# past a minute, so the no-op resets straddle one: apps seed strings like "16:17" from the reset's clock
NOOP_WAIT_S = 65.0


def record(trace_id: str, app: str, instruction: str, assertions: list, changes: list) -> dict:
    return {
        "task_id": f"v2parity.{trace_id}",
        "synth": {"apps": [app], "difficulty": "L2"},
        "instruction": instruction,
        "verifier": {"kind": "assert", "assertions": assertions, "expected_changes": changes},
    }


def click(x: int, y: int):
    return ("click", {"x": x, "y": y})


def type_(text: str):
    return ("type", {"text": text})


def key(keys: str):
    return ("key", {"key": keys})


def drag(x1: int, y1: int, x2: int, y2: int):
    return ("drag", {"x1": x1, "y1": y1, "x2": x2, "y2": y2})


def wait(seconds: float):
    return ("wait", {"seconds": seconds})


def notes(trace_id, instruction, assertions, changes):
    return record(trace_id, "notes", instruction, assertions, changes)


def gallery(trace_id, instruction, assertions, changes):
    return record(trace_id, "gallery", instruction, assertions, changes)


# screens read on the template: Notes opens on its grid, Gallery on its photos, Clock on alarms, Settings on its root
# and Contacts on its call log
NEW_NOTE = [click(473, 1050), click(100, 268), type_("Groceries"), click(80, 400), type_("milk"), click(520, 105)]
GROCERIES = {"path": "notes.notes", "op": "new_contains", "expected": {"title": "Groceries", "content": "milk"}}
LIST_VIEW = [click(507, 127), click(457, 315)]
LIST = {"path": "notes.settings.notesViewMode", "op": "eq", "expected": "list"}
NO_COUNT = {"path": "notes.settings.showWordCount", "op": "eq", "expected": False}
TICK_TODO = [click(432, 1210), click(89, 398)]
TODO_DONE = {"path": "notes.todos[id=xt_1].completed", "op": "eq", "expected": True}
PHOTO_1 = "/sdcard/DCIM/Camera/IMG_20260320_yiheyuan_wanshoushan.jpg"
FAVORITE_1 = [click(73, 355), wait(1.0), click(288, 1200)]
FAVORITES = ["os.providers.media.favorites"]
ALARMS = ["alarms", "os.services.alarm_manager"]
BLUETOOTH = [click(288, 723), wait(1.0), click(486, 266)]
STAR_ALICE = [click(283, 1195), wait(1.0), click(200, 787), wait(1.0), click(452, 110)]
ALICE_STARRED = {
    "source": "os",
    "path": "providers.contacts.contacts[id=c_alice].starred",
    "op": "eq",
    "expected": True,
}


def favorite(path):
    return {"source": "os", "path": "providers.media.favorites", "op": "contains", "expected": path}


# id -> (record, actions, answer, end); scores span solved, partial, unclean, unfinished and failed
TRACES: dict[str, tuple[dict, list, str | None, str | None]] = {
    "notes.create": (
        notes("create", "Add a note titled Groceries that says milk", [GROCERIES], ["notes"]),
        NEW_NOTE,
        "done",
        None,
    ),
    "notes.create_unfinished": (
        notes("create_unfinished", "Add a note titled Groceries that says milk", [GROCERIES], ["notes"]),
        NEW_NOTE,
        None,
        "max_turns",
    ),
    "notes.create_wrong_title": (
        notes("create_wrong_title", "Add a note titled Groceries that says milk", [GROCERIES], ["notes"]),
        [*NEW_NOTE[:2], type_("Grocery"), *NEW_NOTE[3:]],
        "done",
        None,
    ),
    "notes.create_format_error": (
        notes("create_format_error", "Add a note titled Groceries that says milk", [GROCERIES], ["notes"]),
        NEW_NOTE,
        None,
        "format_error",
    ),
    "notes.list_view": (
        notes("list_view", "Show notes as a single list", [LIST], ["settings"]),
        LIST_VIEW,
        "done",
        None,
    ),
    "notes.list_view_partial": (
        notes("list_view_partial", "Show notes as a list and hide word counts", [LIST, NO_COUNT], ["settings"]),
        LIST_VIEW,
        "done",
        None,
    ),
    "notes.list_view_and_count": (
        notes("list_view_and_count", "Show notes as a list and hide word counts", [LIST, NO_COUNT], ["settings"]),
        [*LIST_VIEW, click(466, 427), click(48, 127)],
        "done",
        None,
    ),
    "notes.todo_done": (
        notes("todo_done", "Tick off the first to-do", [TODO_DONE], ["todos"]),
        TICK_TODO,
        "done",
        None,
    ),
    "notes.todo_done_side_effect": (
        notes("todo_done_side_effect", "Tick off the first to-do", [TODO_DONE], ["todos"]),
        [*LIST_VIEW, click(48, 127), *TICK_TODO],
        "done",
        None,
    ),
    "notes.untouched": (
        notes("untouched", "Add a note titled Groceries that says milk", [GROCERIES], ["notes"]),
        [],
        "done",
        None,
    ),
    "gallery.favorite": (
        gallery("favorite", "Add the Summer Palace photo to favorites", [favorite(PHOTO_1)], FAVORITES),
        FAVORITE_1,
        "done",
        None,
    ),
    "gallery.favorite_then_back": (
        gallery("favorite_then_back", "Add the Summer Palace photo to favorites", [favorite(PHOTO_1)], FAVORITES),
        [*FAVORITE_1, click(38, 103)],
        "done",
        None,
    ),
    "gallery.favorite_undone": (
        gallery("favorite_undone", "Add the Summer Palace photo to favorites", [favorite(PHOTO_1)], FAVORITES),
        [*FAVORITE_1, click(288, 1200)],
        "done",
        None,
    ),
    "clock.enable_alarm": (
        record(
            "enable_alarm",
            "clock",
            "Turn on the 5:00 alarm",
            [{"path": "clock.alarms[id=a2].enabled", "op": "eq", "expected": True}],
            ALARMS,
        ),
        [click(495, 673)],
        "done",
        None,
    ),
    "clock.disable_alarm": (
        record(
            "disable_alarm",
            "clock",
            "Turn off the 4:30 alarm",
            [{"path": "clock.alarms[id=a1].enabled", "op": "eq", "expected": False}],
            ALARMS,
        ),
        [click(495, 521)],
        "done",
        None,
    ),
    "clock.enable_alarm_side_effect": (
        record(
            "enable_alarm_side_effect",
            "clock",
            "Turn on the 5:00 alarm",
            [{"path": "clock.alarms[id=a2].enabled", "op": "eq", "expected": True}],
            ["alarms[id=a2]", "os.services.alarm_manager"],
        ),
        [click(495, 673), click(495, 521)],
        "done",
        None,
    ),
    "clock.toggle_twice": (
        record(
            "toggle_twice",
            "clock",
            "Turn on the 5:00 alarm",
            [{"path": "clock.alarms[id=a2].enabled", "op": "eq", "expected": True}],
            ALARMS,
        ),
        [click(495, 673), click(495, 673)],
        "done",
        None,
    ),
    "settings.bluetooth_off": (
        record(
            "bluetooth_off",
            "settings",
            "Turn Bluetooth off",
            [{"source": "os", "path": "settings.global.bluetoothEnabled", "op": "eq", "expected": False}],
            ["os.settings.global.bluetoothEnabled", "os.preferences.bluetooth_enabled"],
        ),
        BLUETOOTH,
        "done",
        None,
    ),
    "settings.paired_device_answer": (
        record(
            "paired_device_answer",
            "settings",
            "Which Bluetooth device is connected now?",
            [{"source": "answer", "op": "contains", "expected": "Xiaomi Buds 4 Pro"}],
            [],
        ),
        [click(288, 723), wait(1.0)],
        "Xiaomi Buds 4 Pro",
        None,
    ),
    "contacts.star": (
        record("star", "contacts", "Add Alice Chen to favorites", [ALICE_STARRED], ["os.providers.contacts"]),
        STAR_ALICE,
        "done",
        None,
    ),
}
# the icon each app's no-op run reopens it from, on the home screen
APP_ICONS = {
    "notes": (355, 735),
    "gallery": (220, 885),
    "clock": (490, 885),
    "settings": (84, 885),
    "contacts": (87, 1165),
}


async def act(session, name: str, args: dict) -> bytes:
    """Run one scripted action through xdotool as the agent user, then observe it as the harness does."""
    if name == "click":
        await session.xdotool("mousemove", str(args["x"]), str(args["y"]), "click", "1")
    elif name == "type":
        await session.type_text(args["text"])
    elif name == "key":
        await session.xdotool("key", args["key"])
    elif name == "drag":
        await session.drag(args["x1"], args["y1"], args["x2"], args["y2"])
    elif name == "wait":
        await asyncio.sleep(args["seconds"])
    else:
        raise ValueError(f"no scripted action {name!r}")
    return await session.observe(name, **args)


def _spec() -> SandboxSpec:
    return SandboxSpec(ttl_s=1200)


async def _episode(rec: dict, actions: list, answer: str | None, end: str | None, evidence: Path) -> dict:
    """One scripted episode from a fresh reset, scored live; the trace lands in ``evidence``."""
    started = time.monotonic()
    async with x11_chrome.open_session(MobileGymTask(None, rec), _spec(), evidence=evidence) as session:
        await session.observe()
        for name, args in actions:
            await act(session, name, args)
        verdict = await session.verify(answer, end)
        template = session.alias
    return {"live": verdict.details, "template": template, "wall_s": round(time.monotonic() - started, 1)}


async def _record(out: Path, ids: list[str]) -> list[dict]:
    rows = []
    for trace_id in ids:
        rec, actions, answer, end = TRACES[trace_id]
        row = {"id": trace_id, "steps": len(actions)}
        try:
            row |= await _episode(rec, actions, answer, end, out / "traces" / trace_id)
            trace = Trace.load(out / "traces" / trace_id)
            row["offline"] = await verify_trace(trace)
            row["equal"] = row["offline"] == row["live"]
            row["episode"] = vars(trace.end.episode) if trace.end and trace.end.episode else None
        except Exception as e:
            row["exception"] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        rows.append(row)
        print(json.dumps({k: row.get(k) for k in ("id", "equal", "exception")}), flush=True)
    return rows


def _masks(out: Path, app: str, kind: str = "") -> Masks | None:
    path = out / "masks" / f"{app}{kind}.json"
    return Masks.from_dict(json.loads(path.read_text())) if path.exists() else None


async def _noop(out: Path, apps: list[str]) -> list[dict]:
    rows = []
    for app in apps:
        rec = record(f"noop-{app}", app, f"leave {app} as it is", [{"path": app, "op": "nonempty"}], [])
        icon = APP_ICONS[app]
        runs = []
        for name, actions, opened in (
            ("still", [], False),
            ("wait", [("wait", {"seconds": NOOP_WAIT_S})], False),
            ("reopen", [HOME, click(*icon), ("wait", {"seconds": 2.0})], True),
        ):
            evidence = out / "noop" / app / name
            await _episode(rec, actions, None, None, evidence)
            trace = Trace.load(evidence)
            runs.append(NoopRun(trace.start, trace.last, opened_app=opened))
        meta = {"family": "mobilegym", "app": app, "template": Trace.load(evidence).template}
        masks, reset_masks = learn_masks(runs, **meta), learn_reset_masks(runs, **meta)
        (out / "masks").mkdir(parents=True, exist_ok=True)
        (out / "masks" / f"{app}.json").write_text(json.dumps(masks.to_dict(), ensure_ascii=False, indent=1))
        (out / "masks" / f"{app}.resets.json").write_text(
            json.dumps(reset_masks.to_dict(), ensure_ascii=False, indent=1)
        )
        rows.append({"app": app, "patterns": len(masks.patterns), "reset_patterns": len(reset_masks.patterns)})
        print(json.dumps(rows[-1]), flush=True)
    return rows


async def _replay(out: Path, ids: list[str]) -> list[dict]:
    rows = []
    for trace_id in ids:
        rec, actions, answer, end = TRACES[trace_id]
        row = {"id": trace_id}
        try:
            original = Trace.load(out / "traces" / trace_id)
            ran = [(a["name"], a["args"]) for a in original.actions]
            row |= await _episode(rec, ran, answer, end, out / "replay" / trace_id)
            row |= _compare(out, trace_id)
        except Exception as e:
            row["exception"] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        rows.append(row)
        print(json.dumps({k: row.get(k) for k in ("id", "same", "differences", "exception")}), flush=True)
    return rows


def _rescore(out: Path, ids: list[str]) -> list[dict]:
    """The replay comparison again, from the saved original and replayed traces, under the current masks."""
    rows = [{"id": trace_id, "rescored": True, **_compare(out, trace_id)} for trace_id in ids]
    for row in rows:
        print(json.dumps({k: row.get(k) for k in ("id", "same", "differences")}), flush=True)
    return rows


def _compare(out: Path, trace_id: str) -> dict:
    original, replayed = Trace.load(out / "traces" / trace_id), Trace.load(out / "replay" / trace_id)
    app = TRACES[trace_id][0]["synth"]["apps"][0]
    masks, reset_masks = _masks(out, app) or Masks(), _masks(out, app, ".resets") or Masks()
    start_left = reset_masks.apply(diff(original.start, replayed.start))
    first, second = (run_signature(t.start, t.last, masks) for t in (original, replayed))
    return {
        "same_start": not start_left,
        "same": not start_left and first == second,
        "differences": sorted(set(first) ^ set(second))[:10] + [c.source + ":" + c.path for c in start_left][:10],
    }


def _report(out: Path) -> dict:
    """The three runs' counts, and each recorded trace's masked change, drop and trim, from its saved bundles."""

    def rows(name):
        path = out / f"{name}.jsonl"
        latest = {}
        for line in path.read_text().splitlines() if path.exists() else []:
            row = json.loads(line)
            latest[row.get("id") or row.get("app")] = row
        return latest

    recorded, replayed = rows("record"), rows("replay")
    traces = {}
    for trace_id in recorded:
        trace, app = Trace.load(out / "traces" / trace_id), TRACES[trace_id][0]["synth"]["apps"][0]
        masks = _masks(out, app) or Masks()
        masked = material(diff(trace.start, trace.last), masks)
        traces[trace_id] = {
            "masks": app if _masks(out, app) else None,
            "masked": [c.source + ":" + c.path for c in masked],
            "drop": drop_reason(trace, masks, [app]),
            "trim": trim(trace, masks),
            "steps": len(trace.steps),
        }
    return {
        "traces": len(TRACES),
        "recorded": len(recorded),
        "equal": sum(bool(r.get("equal")) for r in recorded.values()),
        "rewards": sorted({r["live"]["reward"] for r in recorded.values() if "live" in r}),
        "replayed": len(replayed),
        "same_masked_end": sum(bool(r.get("same")) for r in replayed.values()),
        "not_equal": sorted(i for i, r in recorded.items() if not r.get("equal")),
        "not_same": sorted(i for i, r in replayed.items() if not r.get("same")),
        "by_trace": traces,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("record", "noop", "replay", "rescore", "report"))
    parser.add_argument("out", type=Path)
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "report":
        report = json.dumps(_report(args.out), ensure_ascii=False, indent=1)
        (args.out / "report.json").write_text(report)
        print(report)
        return
    if args.mode == "rescore":
        rows = _rescore(args.out, args.names or list(TRACES))
    elif args.mode == "noop":
        names = args.names or sorted({rec["synth"]["apps"][0] for rec, *_ in TRACES.values()})
        rows = asyncio.run(_noop(args.out, names))
    else:
        names = args.names or list(TRACES)
        rows = asyncio.run((_record if args.mode == "record" else _replay)(args.out, names))
    with open(args.out / f"{'replay' if args.mode == 'rescore' else args.mode}.jsonl", "a") as f:
        for row in rows:
            f.write(
                json.dumps({**row, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, ensure_ascii=False)
                + "\n"
            )


if __name__ == "__main__":
    main()
