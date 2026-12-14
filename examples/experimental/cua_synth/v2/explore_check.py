"""The explorer's live check: scripted tries of the Notes create cell on the X11 MobileGym template, one per outcome.

    python -m examples.experimental.cua_synth.v2.explore_check <out> [--case name ...] [--concurrency 3]

Each case runs ``explore.Explorer`` on a one-cell planner with ``smoke.ScriptedPolicy`` as the model, so the
explorer's own loop, prompt, masks, drops, booking and trimmed trace are the ones the probe runs. A kept try's trimmed
trace must load, score 1.0 offline against the change it made, end on the trimmed step and carry its frames; a dropped
try must be booked against the cell with its reason. The Notes masks are learned once into ``<out>/masks``. Prints one
JSON line per case and exits 1 on any mismatch. Needs the AgentENV variables and ``MOBILEGYM_ROOT``, as ``explore``.
"""

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from examples.experimental.browser_page.sandbox import SandboxSpec
from examples.experimental.cua_synth.v2 import explore
from examples.experimental.cua_synth.v2.bundle import Trace
from examples.experimental.cua_synth.v2.explore import Explorer, MaskStore, Seed
from examples.experimental.cua_synth.v2.inventory import INVENTORY_DIR, Inventory
from examples.experimental.cua_synth.v2.planner import Planner
from examples.experimental.cua_synth.v2.smoke import DONE, WAIT, ScriptedPolicy, act
from examples.experimental.cua_synth.v2.verify import verify_trace

CELL = "mobilegym/notes/notes/create"
# the 576x1280 phone at the template, as parity read it: Notes opens on its grid
NEW_NOTE = act(
    "click(x=473, y=1050)",
    "click(x=100, y=268)",
    'type(text="Groceries")',
    "click(x=80, y=400)",
    'type(text="milk")',
    "click(x=520, y=105)",
)
# the note is saved as its text is typed: LIN-3986's parity trimmed these six actions to five
NOTE_DEPTH = 5
TO_CLOCK = act("drag(x1=288, y1=1272, x2=288, y2=700)", "click(x=490, y=885)", "wait(seconds=1)")
ALARM_ON = act("click(x=495, y=673)")
GROCERIES = {"path": "notes.notes", "op": "new_contains", "expected": {"title": "Groceries", "content": "milk"}}
# the Notes app's stock notes and to-dos at the template: a list patch replaces the stock list, so a seed repeats them
STOCK_NOTES = [
    {
        "id": "xn_1",
        "title": "购物清单",
        "content": "牛奶\n鸡蛋\n洗衣液",
        "updatedAt": 1770229500000,
        "folderId": "unfiled",
    },
    {
        "id": "xn_2",
        "title": "客户来电记录",
        "content": "合同寄出\n下周回电",
        "updatedAt": 1770228360000,
        "folderId": "call",
    },
    {
        "id": "xn_3",
        "title": "杭州旅行计划",
        "content": "西湖\n灵隐寺\n带充电器",
        "updatedAt": 1755518400000,
        "folderId": "unfiled",
    },
    {
        "id": "xn_4",
        "title": "租房待办",
        "content": "联系中介\n比较租金",
        "updatedAt": 1746964800000,
        "folderId": "unfiled",
    },
    {
        "id": "xn_5",
        "title": "阅读摘抄",
        "content": "活着\n喜欢的句子",
        "updatedAt": 1742212800000,
        "folderId": "unfiled",
    },
]
STOCK_TODOS = [
    {"id": "xt_1", "text": "明天去车站", "completed": False, "updatedAt": 1770558600000},
    {"id": "xt_2", "text": "给妈妈打电话", "completed": False, "updatedAt": 1770542100000},
    {"id": "xt_3", "text": "提交周报", "completed": True, "updatedAt": 1770488400000},
    {"id": "xt_4", "text": "预约牙医", "completed": False, "updatedAt": 1770462000000},
    {"id": "xt_5", "text": "整理会议纪要", "completed": True, "updatedAt": 1770396000000},
]
# a seeded note shows on the grid the episode starts on; a seeded to-do only on the To-do tab, which no case opens
SEEN = Seed(
    {
        "apps": {
            "notes": {
                "notes": [
                    {
                        "id": "xn_9",
                        "title": "周末聚餐",
                        "content": "王小明",
                        "updatedAt": 1770229600000,
                        "folderId": "unfiled",
                    },
                    *STOCK_NOTES,
                ]
            }
        }
    },
    ("周末聚餐",),
)
UNSEEN = Seed(
    {
        "apps": {
            "notes": {
                "todos": [
                    {"id": "xt_9", "text": "预约体检", "completed": False, "updatedAt": 1770558700000},
                    *STOCK_TODOS,
                ]
            }
        }
    },
    ("预约体检",),
)

# the hidden to-do's text is the note the explorer then types: its own typing is no sighting of the seed
TYPED = Seed(
    {"apps": {"notes": {"todos": [{**UNSEEN.patch["apps"]["notes"]["todos"][0], "text": "Groceries"}, *STOCK_TODOS]}}},
    ("Groceries",),
)
# the hidden to-do's text is a button of the new-note screen the explorer opens: UI text is no sighting of the seed
BUTTON_TEXT = Seed(
    {
        "apps": {
            "notes": {"todos": [{**UNSEEN.patch["apps"]["notes"]["todos"][0], "text": "创建思维笔记"}, *STOCK_TODOS]}
        }
    },
    ("创建思维笔记",),
)
# sol's combined patch (#272 round 5): the visible note's body would witness the hidden to-do, so it is two records
TWO_RECORDS = Seed(
    {
        "apps": {
            "notes": {
                "notes": SEEN.patch["apps"]["notes"]["notes"],
                "todos": [{**UNSEEN.patch["apps"]["notes"]["todos"][0], "text": "王小明"}, *STOCK_TODOS],
            }
        }
    },
    ("周末聚餐", "王小明"),
)
# a list patch replaces the stock list: leaving a stock note out deletes it, a second record
DROPS_STOCK_ROW = Seed({"apps": {"notes": {"notes": SEEN.patch["apps"]["notes"]["notes"][:2]}}}, ("周末聚餐",))
STOCK_TEXT = Seed(
    {
        "apps": {
            "notes": {
                "notes": [
                    {
                        "id": "xn_9",
                        "title": "购物清单",
                        "content": "王小明",
                        "updatedAt": 1770229600000,
                        "folderId": "unfiled",
                    },
                    *STOCK_NOTES,
                ]
            }
        }
    },
    ("购物清单",),
)


@dataclass(frozen=True)
class Case:
    name: str
    replies: list[str]
    drop: str | None
    seed: Seed | None = None
    depth: int | None = None  # a kept try's trimmed depth


CASES = {
    c.name: c
    for c in [
        Case("kept", [*NEW_NOTE, WAIT, WAIT, DONE], None, depth=NOTE_DEPTH),
        Case("kept_seeded", [*NEW_NOTE, DONE], None, seed=SEEN, depth=NOTE_DEPTH),
        Case("empty", [WAIT, DONE], "empty"),
        Case("second_app", [*NEW_NOTE, *TO_CLOCK, *ALARM_ON, DONE], "second_app"),
        Case("too_deep", [*[WAIT] * (explore.max_depth("mobilegym") - NOTE_DEPTH + 1), *NEW_NOTE, DONE], "too_deep"),
        Case("seed_unseen", [*NEW_NOTE, DONE], "seed_unseen", seed=UNSEEN),
        Case("seed_typed_by_explorer", [*NEW_NOTE, DONE], "seed_unseen", seed=TYPED),
        Case("seed_button_text", [*NEW_NOTE, DONE], "seed_unseen", seed=BUTTON_TEXT),
        # a seed whose text the stock notes already show proves nothing: the negative control of seed_unseen
        Case("seed_stock_text", [DONE], "seed_invalid", seed=STOCK_TEXT),
        Case("seed_two_records", [*NEW_NOTE, DONE], "seed_invalid", seed=TWO_RECORDS),
        Case("seed_drops_stock_row", [*NEW_NOTE, DONE], "seed_invalid", seed=DROPS_STOCK_ROW),
        Case(
            "seed_invalid",
            [DONE],
            "seed_invalid",
            seed=Seed({"apps": {"clock": {"alarms": []}}}, ("x",)),
        ),
    ]
}


def one_cell_planner(path: Path, run_seed: str) -> Planner:
    inv = Inventory.load(INVENTORY_DIR / "mobilegym.json")
    inv = inv.model_copy(update={"cells": (inv.cell(CELL),)})
    return Planner.open(path, [inv], {"notes": "train"}, run_seed=run_seed)


async def run_case(case: Case, out: Path, masks: MaskStore, spec: SandboxSpec) -> dict:
    home = out / "cases" / case.name
    home.mkdir(parents=True, exist_ok=True)
    planner = one_cell_planner(home / "planner.json", run_seed=case.name)
    with ScriptedPolicy(case.replies) as policy:
        explorer = Explorer(
            home,
            planner,
            base_url=policy.base_url,
            seeds={CELL: case.seed} if case.seed else {},
            spec=spec,
            masks=masks,
        )
        row = await explorer.run_try()
        explorer.log.close()
    problems = []
    if row["drop"] != case.drop:
        problems.append(f"drop: expected {case.drop}, got {row['drop']}")
    t = planner.state.tries[0]
    if case.drop is not None and (t.status, t.reason) != ("failed", case.drop):
        problems.append(f"the try is {t.status} ({t.reason}), not booked as {case.drop}")
    if case.drop is None:
        problems += await check_kept(case, row, home / "tries" / explore._slug(t.id), t.status)
    if policy.requests and "create something new" not in (policy.instruction or ""):
        problems.append("the model was not shown the cell's wording")
    return {"case": case.name, "ok": not problems, "problems": problems, **row}


async def check_kept(case: Case, row: dict, home: Path, status: str) -> list[str]:
    if row["drop"] is not None:
        return [f"{row['drop']}: {row.get('error')}"]
    problems = []
    if status != "pending":
        problems.append(f"a kept try stays pending for the author, not {status}")
    trace = Trace.load(home / "trace")
    record = {
        "task_id": "v2.explore_check",
        "synth": {"apps": ["notes"]},
        "instruction": "Add a note titled Groceries that says milk",
        "verifier": {"kind": "assert", "assertions": [GROCERIES], "expected_changes": ["notes"]},
    }
    report = await verify_trace(trace, record)
    if report["reward"] != 1.0:
        problems.append(f"the trimmed trace scores {report['reward']}, not 1.0")
    if (len(trace.steps), row["depth"]) != (case.depth, case.depth) or row["steps"] < case.depth:
        problems.append(f"trimmed to {len(trace.steps)} steps (depth {row['depth']}), not {case.depth}")
    frames = {p.name for p in (home / "trace" / "frames").iterdir()}
    if f"{trace.end.frame}.png" not in frames or f"{trace.end.frame}.json" not in frames:
        problems.append(f"frame {trace.end.frame} is missing from the trimmed trace")
    if not json.loads((home / "trace" / "frames" / "0.json").read_text())["texts"]:
        problems.append("the start frame's on-screen text is empty")
    if case.seed and any(frame is None for frame in row["seen"].values()):
        problems.append(f"seeded texts not seen: {row['seen']}")
    if case.seed and row.get("seed_row") != "apps:notes.notes[id=xn_9]":
        problems.append(f"the seed's one row is {row.get('seed_row')}, not the seeded note")
    return problems


async def check(out: Path, names: list[str], concurrency: int) -> list[dict]:
    spec = SandboxSpec(ttl_s=explore.SANDBOX_TTL_S, max_live=concurrency, metadata={"recipe": "cua_synth_explore"})
    masks = MaskStore(out, spec)
    gate = asyncio.Semaphore(concurrency)

    async def one(name: str) -> dict:
        async with gate:
            try:
                result = await run_case(CASES[name], out, masks, spec)
            except Exception as e:
                result = {"case": name, "ok": False, "problems": [f"{type(e).__name__}: {e}"]}
        print(
            json.dumps(
                {k: result.get(k) for k in ("case", "ok", "problems", "drop", "depth", "changes")}, ensure_ascii=False
            ),
            flush=True,
        )
        return result

    results = list(await asyncio.gather(*(one(n) for n in names)))
    (out / "results.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results))
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--case", action="append", choices=sorted(CASES), help="repeatable; default every case")
    parser.add_argument("--concurrency", type=int, default=3)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    results = asyncio.run(check(args.out, args.case or list(CASES), args.concurrency))
    report = explore.report(*(args.out / "cases" / r["case"] for r in results))
    print(json.dumps(report, ensure_ascii=False, indent=1))
    failed = [r["case"] for r in results if not r["ok"]]
    print(json.dumps({"cases": len(results), "failed": failed}))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
