"""Live and archived scores of MobileGym evidence bundles on the X11 training template, and a replay diagnostic.

Each trace is a synthesized record with an ``assert`` verifier, scripted xdotool actions (no model) and the answer the
episode ends with (None: it never called done). ``record`` runs each from a fresh reset, scores it live through
``session.verify`` and offline from its saved bundles, and compares the two reports. ``noop`` learns each app's
volatile masks from three runs that do nothing, one of them leaving and reopening the app. ``replay`` reruns the
recorded actions from fresh resets and compares the masked end states. ``report`` summarizes the three.

Run from the celve/miles checkout with the AgentENV variables (``E2B_API_URL``, ``E2B_SANDBOX_URL``,
``E2B_API_KEY_FILE``) and ``MOBILEGYM_ROOT`` (a MobileGym checkout at the template's commit) set:

    python -m examples.experimental.cua_synth.v2.parity record <out> [trace ...]
    python -m examples.experimental.cua_synth.v2.parity noop <out> [app ...]
    python -m examples.experimental.cua_synth.v2.parity replay <out> [trace ...]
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
from examples.experimental.cua_synth.v2.diff import Masks, NoopRun, diff, drop_reason, learn_masks, trim
from examples.experimental.cua_synth.v2.verify import verify_trace
from examples.experimental.pillar1.records import MobileGymTask
from examples.experimental.pillar1.x11_chrome import session as x11_chrome

# a swipe up from the gesture bar: MobileGym's home gesture on the 576x1280 X11 phone
HOME = ("drag", {"x1": 288, "y1": 1272, "x2": 288, "y2": 700})
NOOP_WAIT_S = 10.0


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


# id -> (record, actions, answer); filled from screens read on the template
TRACES: dict[str, tuple[dict, list, str | None]] = {}
# the icon each app's no-op run reopens it from, on the home screen
APP_ICONS: dict[str, tuple[int, int]] = {}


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


async def _episode(rec: dict, actions: list, answer: str | None, evidence: Path) -> dict:
    """One scripted episode from a fresh reset, scored live; the trace lands in ``evidence``."""
    started = time.monotonic()
    async with x11_chrome.open_session(MobileGymTask(None, rec), _spec(), evidence=evidence) as session:
        await session.observe()
        for name, args in actions:
            await act(session, name, args)
        verdict = await session.verify(answer)
        template = session.alias
    return {"live": verdict.details, "template": template, "wall_s": round(time.monotonic() - started, 1)}


async def _record(out: Path, ids: list[str]) -> list[dict]:
    rows = []
    for trace_id in ids:
        rec, actions, answer = TRACES[trace_id]
        row = {"id": trace_id, "steps": len(actions)}
        try:
            row |= await _episode(rec, actions, answer, out / "traces" / trace_id)
            trace = Trace.load(out / "traces" / trace_id)
            row["offline"] = await verify_trace(trace)
            row["equal"] = row["offline"] == row["live"]
            row["episode"] = vars(trace.end.episode) if trace.end and trace.end.episode else None
            changes = diff(trace.start, trace.last)
            row["changes"] = [c.source + ":" + c.path for c in changes]
            app = rec["synth"]["apps"][0]
            if (masks := _masks(out, app)) is not None:
                masked = masks.apply(changes)
                row |= {"masked": [c.source + ":" + c.path for c in masked], "drop": drop_reason(masked, [app])}
                row["trim"] = trim(trace, masks)
        except Exception as e:
            row["exception"] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        rows.append(row)
        print(json.dumps({k: row.get(k) for k in ("id", "equal", "exception")}), flush=True)
    return rows


def _masks(out: Path, app: str) -> Masks | None:
    path = out / "masks" / f"{app}.json"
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
            await _episode(rec, actions, None, evidence)
            trace = Trace.load(evidence)
            runs.append(NoopRun(trace.start, trace.last, opened_app=opened))
        masks = learn_masks(runs, family="mobilegym", app=app, template=Trace.load(evidence).template)
        (out / "masks").mkdir(parents=True, exist_ok=True)
        (out / "masks" / f"{app}.json").write_text(json.dumps(masks.to_dict(), ensure_ascii=False, indent=1))
        rows.append({"app": app, "patterns": len(masks.patterns)})
        print(json.dumps(rows[-1]), flush=True)
    return rows


async def _replay(out: Path, ids: list[str]) -> list[dict]:
    rows = []
    for trace_id in ids:
        rec, actions, answer = TRACES[trace_id]
        row = {"id": trace_id}
        try:
            original = Trace.load(out / "traces" / trace_id)
            row |= await _episode(rec, [(a["name"], a["args"]) for a in original.actions], answer, out / "replay" / trace_id)
            replayed = Trace.load(out / "replay" / trace_id)
            masks = _masks(out, rec["synth"]["apps"][0]) or Masks()
            left = masks.apply(diff(original.last, replayed.last))
            row |= {"same": not left, "differences": [c.source + ":" + c.path for c in left][:20]}
        except Exception as e:
            row["exception"] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        rows.append(row)
        print(json.dumps({k: row.get(k) for k in ("id", "same", "differences", "exception")}), flush=True)
    return rows


def _report(out: Path) -> dict:
    def rows(name):
        path = out / f"{name}.jsonl"
        latest = {}
        for line in path.read_text().splitlines() if path.exists() else []:
            row = json.loads(line)
            latest[row.get("id") or row.get("app")] = row
        return latest

    recorded, replayed = rows("record"), rows("replay")
    return {
        "traces": len(TRACES),
        "recorded": len(recorded),
        "equal": sum(bool(r.get("equal")) for r in recorded.values()),
        "rewards": sorted({r["live"]["reward"] for r in recorded.values() if "live" in r}),
        "replayed": len(replayed),
        "same_masked_end": sum(bool(r.get("same")) for r in replayed.values()),
        "not_equal": sorted(i for i, r in recorded.items() if not r.get("equal")),
        "not_same": sorted(i for i, r in replayed.items() if not r.get("same")),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("record", "noop", "replay", "report"))
    parser.add_argument("out", type=Path)
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "report":
        print(json.dumps(_report(args.out), indent=1))
        return
    if args.mode == "noop":
        names = args.names or sorted({rec["synth"]["apps"][0] for rec, _, _ in TRACES.values()})
        rows = asyncio.run(_noop(args.out, names))
    else:
        names = args.names or list(TRACES)
        rows = asyncio.run((_record if args.mode == "record" else _replay)(args.out, names))
    with open(args.out / f"{args.mode}.jsonl", "a") as f:
        for row in rows:
            f.write(json.dumps({**row, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
