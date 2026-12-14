"""The S4 live check: four candidates through ``tries.Tries`` on real MobileGym sandboxes with scripted endpoints in
place of the policy and solver, then the utility sample of what they were labelled.

    python -m examples.experimental.cua_synth.v2.tries_check <out>

Three candidates are the smoke's WeChat record (``smoke.wechat_record``) under their own instruction. The fourth is
authored: a scripted explorer episode on that record's reset saves its trace through ``agent.run(..., evidence=)``, a
fixed spec (``AUTHORED``) compiles against it (``spec.compile_spec``), and ``Candidate.from_authored`` makes the pending
row S4 runs. The scripted endpoint reads each request's instruction to pick that candidate's next episode script
(``smoke``'s replies; ``INFRA`` answers 503, ``STALL`` answers nothing before the actor's request deadline):

| candidate | policy episodes | solver episodes | expected |
| --- | --- | --- | --- |
| ``trainable`` | infra, success, no-op, format error, refusal | – | trainable, 1/4, one rerun |
| ``reserve`` | 4 no-ops | no-op, success | reserve, 0/4 then 1/2 |
| ``held`` | a stalled request, then infra on every attempt | – | held (infra), 3 reruns, 7 attempts |
| ``authored`` | success, 3 no-ops | – | trainable, 1/4, on the explorer's reset and the spec's instruction |

Every valid rollout's values are checked (reward, state, eligibility, the verifier's own score) and its trace with
``smoke.check_trace``, early exits included; an infra attempt's trace must record the abort; and every rollout's logged
chat requests (``calls.jsonl``) must be one per scripted reply, the last failing as the script does. The utility sample then
reruns one candidate per label at group size 8 (trainable: a success and 7 no-ops; reserve: a format error and 7
no-ops) and must report trainable mixed and non-constant, reserve constant in success yet non-constant in reward.
Episodes run one at a time per candidate. Prints one JSON line per check and exits 1 on any mismatch. Needs what the
smoke needs: the AgentENV variables, ``MOBILEGYM_ROOT`` and the MobileGym template this checkout builds.

``--substrate desktop`` runs the desktop candidate instead: a scripted live explorer try on the gedit edit cell
(``explore.Explorer``), authored by ``author.author`` from a scripted author endpoint, compiled to ``python-reward``,
passed through the S3.4 gate and static rules, then S4 as the ``authored`` row above (a success and 3 no-ops: trainable).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from examples.experimental.cua_synth.calls import CallLog, read_calls
from examples.experimental.cua_synth.generator import ChatClient, CostLedger, Generator
from examples.experimental.cua_synth.v2 import desktop_spec, gate, smoke, utility
from examples.experimental.cua_synth.v2.author import author
from examples.experimental.cua_synth.v2.bundle import Trace
from examples.experimental.cua_synth.v2.explore import Explorer
from examples.experimental.cua_synth.v2.frames import load_frames
from examples.experimental.cua_synth.v2.inventory import INVENTORY_DIR, Inventory
from examples.experimental.cua_synth.v2.planner import CellBrief, Planner
from examples.experimental.cua_synth.v2.spec import Spec, compile_spec, task_record
from examples.experimental.cua_synth.v2.tries import CALLS, Actor, Candidate, Tries, load_rollouts
from examples.experimental.pillar1 import agent, records

INFRA, STALL = "infra", "stall"
REQUEST_TIMEOUT_S = 30.0
SUCCESS = [*smoke.WECHAT_DONE, smoke.DONE]
NO_OP = [smoke.DONE]
FORMAT = [*smoke.WECHAT_DONE, smoke.NO_ACTION]
REFUSAL = [*smoke.WECHAT_DONE, None]
# per script: reward, state_success, eligible, verifier_score (smoke's WECHAT_CASES; None is not checked)
EXPECT = {
    "success": (1.0, True, True, 1.0),
    "no_op": (0.0, False, True, None),
    "format": (-1.0, True, False, 1.0),
    "refusal": (0.0, True, False, 0.5),
}
DESKTOP_SUCCESS = [*smoke.EDIT, *smoke.MILK, *smoke.SAVE, smoke.DONE]
EXPECT["desktop_success"] = (1.0, True, True, 1.0)
SCRIPTS = {
    "success": SUCCESS,
    "no_op": NO_OP,
    "format": FORMAT,
    "refusal": REFUSAL,
    "desktop_success": DESKTOP_SUCCESS,
}
PLAN = {
    "trainable": {"policy": [INFRA, "success", "no_op", "format", "refusal"]},
    "reserve": {"policy": ["no_op"] * 4, "solver": ["no_op", "success"]},
    "held": {"policy": [STALL] + [INFRA] * 6},
    "authored": {"policy": ["success"] + ["no_op"] * 3},
}
UTILITY = {"trainable": ["success"] + ["no_op"] * 7, "reserve": ["format"] + ["no_op"] * 7}
# The author's spec for the smoke's WeChat change: the photo is the app's to fill (a new row's list field is unpinnable).
AUTHORED = {
    "app": "wechat",
    "instruction": f"关闭微信的加好友验证，再把颐和园万寿山的照片发到朋友圈，配文为'{smoke.CAPTION}'",
    "entries": [
        {"class": "required", "path": "wechat.settings.privacy.friendConfirmation", "value": {"target": False}},
        {
            "class": "required",
            "path": "wechat.moments",
            "entity": "new_row",
            "field": "content",
            "value": {"target": smoke.CAPTION},
        },
        {"class": "incidental", "path": "wechat.moments", "entity": "new_row", "field": "images"},
    ],
    "literals": [{"text": smoke.CAPTION, "entry": 1}],
}


# the author's reply for the gedit try, written as the desktop prompt asks
DESKTOP_AUTHORED = {
    "instruction": 'Add "milk" on a new line at the end of the shopping list and save it.',
    "entries": [
        {
            "class": "required",
            "source": "files",
            "path": '["/home/user/Documents/list.txt"]',
            "entity": "member",
            "value": {"target": "milk"},
        }
    ],
    "literals": [{"text": "milk", "entry": 0}],
}
DESKTOP_CELL = "desktop/text_editor/text_editor/edit"
DESKTOP_POLICY = ["desktop_success"] + ["no_op"] * 3


class ScriptedEpisodes(smoke.ScriptedPolicy):
    """A chat endpoint that plays, for each instruction, its episode scripts in order: an episode starts at a request
    holding only the system prompt and the task turn, so each instruction's episodes must run one at a time."""

    def __init__(self, scripts: dict[str, list[str]], stall_s: float = 3 * REQUEST_TIMEOUT_S):
        super().__init__([])
        self.queues = {text: list(names) for text, names in scripts.items()}
        self.current: dict[str, tuple[str, int]] = {}
        self.played: dict[str, list[str]] = {text: [] for text in scripts}
        self.stall_s = stall_s

    def _answer(self, body: dict) -> tuple[int, dict | str]:
        texts = next(smoke._texts(m) for m in body["messages"] if m.get("role") == "user")
        text = texts[-1].removeprefix("Task: ") if texts else ""
        if text not in self.queues:
            return 500, f"no scripts for the instruction {text[:200]!r}"
        if len(body["messages"]) == 2:
            if not self.queues[text]:
                return 500, "the episode scripts ran out"
            self.current[text] = (self.queues[text].pop(0), 0)
            self.played[text].append(self.current[text][0])
        name, turn = self.current[text]
        self.current[text] = (name, turn + 1)
        if name == INFRA:
            return 503, "scripted infra failure"
        if name == STALL:
            time.sleep(self.stall_s)
            return 500, "the stalled reply came too late"
        replies = SCRIPTS[name]
        if turn >= len(replies):
            return 500, f"the {name} script has no reply for turn {turn + 1}"
        if replies[turn] is None:
            return 400, json.dumps({"object": "error", "message": smoke.REFUSAL})
        return 200, {"choices": [{"message": {"role": "assistant", "content": replies[turn]}}]}


def candidate(name: str) -> Candidate:
    record = smoke.wechat_record()
    record = record.model_copy(
        update={"id": f"{record.id}-s4-{name}", "instruction": f"{record.instruction}（{name}）"}
    )
    return Candidate(id=f"wechat-s4-{name}", record=record)


async def explore(trace: Path) -> Path:
    """An explorer's trace of the WeChat change: the smoke's success script on its record, saved by ``agent.run``."""
    row = records.prompt_row(smoke.wechat_record())
    with smoke.ScriptedPolicy(SUCCESS) as explorer:
        await agent.run(explorer.base_url, row["prompt"], metadata=row["metadata"], evidence=trace)
    return trace


def authored(explorer: Path) -> Candidate:
    spec = Spec.model_validate(AUTHORED)
    trace = Trace.load(explorer)
    return Candidate.from_authored(
        "wechat-s4-authored", spec, compile_spec(spec, trace.start, trace.last, trace.steps), explorer
    )


def _check(name: str, ok: bool, **facts) -> dict:
    return {"check": name, "ok": bool(ok), **facts}


async def check_rollouts(tries: Tries, c: Candidate, name: str, role: str, scripts: list[str]) -> list[dict]:
    """Each saved rollout of ``role`` against the script it played: values for a valid one, the abort for infra."""
    rows = [r for r in load_rollouts(tries.home(c.id)) if r["actor"] == role]
    checks = []
    for row, script in zip(rows, scripts, strict=False):
        trace = tries.home(c.id) / "rollouts" / row["rollout_id"] / "trace"
        problems = []
        if script in (INFRA, STALL):
            cause = "no reply within" if script == STALL else "503"
            error = str(row["infra_error"])
            if row["valid"] or not error.startswith("ModelCallFailed") or cause not in error:
                problems.append(f"expected a {cause} infra attempt, got valid={row['valid']} {row['infra_error']!r}")
            _, found = await smoke.check_trace(trace, None, row["infra_error"])
        else:
            got = (row["reward"], row["state_success"], row["eligible"], row["verifier_score"])
            want = EXPECT[script]
            if not row["valid"] or any(w is not None and g != w for g, w in zip(got, want, strict=True)):
                problems.append(f"expected {want}, got {got} (valid={row['valid']}, {row['infra_error']})")
            if not (trace / "frames" / "0.png").exists():
                problems.append("no frames saved")
            _, found = await smoke.check_trace(
                trace, {"exit_status": row["exit_status"], "pillar1": row["pillar1"]}, None
            )
        problems += found + call_problems(tries.home(c.id), row["rollout_id"], script)
        checks.append(_check(f"{name}/{role}/{row['rollout_id']}:{script}", not problems, problems=problems))
    if len(rows) != len(scripts):
        checks.append(_check(f"{name}/{role}/count", False, rollouts=len(rows), scripts=len(scripts)))
    return checks


def call_problems(home: Path, rollout_id: str, script: str) -> list[str]:
    """How the rollout's logged chat requests differ from its script's: one per reply played, the last one's error."""
    calls = [c for c in read_calls(home / CALLS) if c.context["rollout"] == f"rollouts/{rollout_id}"]
    want = 1 if script in (INFRA, STALL) else len(SCRIPTS[script])
    error = {INFRA: "ModelCallFailed", STALL: "ModelCallFailed", "refusal": "context-length refusal"}.get(script)
    last = calls[-1].error if calls else None
    if len(calls) != want or (error is None) != (last is None) or (error and not last.startswith(error)):
        return [f"logged {len(calls)} calls ending in {last!r}, not {want} ending in {error!r}"]
    return []


def label_checks(summaries: dict[str, dict], tries: Tries, cands: dict[str, Candidate]) -> list[dict]:
    """Each candidate's label, hold reason, policy and solver successes and reruns against what its scripts make."""
    want = {
        "trainable": ("trainable", None, 1, None, 1),
        "reserve": ("reserve", None, 0, 1, 0),
        "held": ("held", "infra", 0, None, 3),
        "authored": ("trainable", None, 1, None, 0),
    }
    checks = []
    for name, expected in want.items():
        s = summaries[name]
        got = (s["label"], s["reason"], s["policy"]["successes"], (s["solver"] or {}).get("successes"), s["reruns"])
        checks.append(_check(f"{name}/label", got == expected, got=got, summary=s))
    attempts = len(load_rollouts(tries.home(cands["held"].id)))
    checks.append(_check("held/attempts", attempts == 7, attempts=attempts))
    checks.append(_check("labels/checkpoint", all(s["checkpoint"] == "scripted-policy" for s in summaries.values())))
    return checks


def authored_checks(c: Candidate, explorer: Path) -> list[dict]:
    task = Trace.load(explorer).record
    want = {"apps": task["apps"], "patches": task["patches"]}
    return [
        _check("authored/reset_is_the_explorers", c.record.reset == want, reset=c.record.reset),
        _check("authored/template", c.record.template == records.mobilegym_pin(), template=c.record.template),
        _check("authored/instruction", c.record.instruction == AUTHORED["instruction"]),
    ]


async def run(out: Path) -> list[dict]:
    explorer = await explore(out / "explorer")
    cands = {n: candidate(n) for n in PLAN if n != "authored"} | {"authored": authored(explorer)}
    instruction = {n: c.record.instruction for n, c in cands.items()}
    policy = ScriptedEpisodes({instruction[n]: PLAN[n]["policy"] for n in PLAN})
    solver = ScriptedEpisodes({instruction[n]: PLAN[n].get("solver", []) for n in PLAN})
    checks = authored_checks(cands["authored"], explorer)
    with policy, solver:
        policy_actor = Actor("policy", policy.base_url, "scripted-policy", timeout_s=REQUEST_TIMEOUT_S)
        solver_actor = Actor("solver", solver.base_url, "scripted-solver", timeout_s=REQUEST_TIMEOUT_S)
        tries = Tries(out, policy_actor, solver_actor, concurrency=1)
        per = {n: Tries(out, policy_actor, solver_actor, concurrency=1) for n in PLAN}
        summaries = dict(zip(PLAN, await asyncio.gather(*(per[n].run(cands[n]) for n in PLAN)), strict=True))
        for summary in summaries.values():
            print(json.dumps(summary, ensure_ascii=False), flush=True)
        checks += label_checks(summaries, tries, cands)
        for n in PLAN:
            checks += await check_rollouts(tries, cands[n], n, "policy", PLAN[n]["policy"])
            if "solver" in PLAN[n]:
                checks += await check_rollouts(tries, cands[n], n, "solver", PLAN[n]["solver"])
        chosen, stale = utility.pick(out, 1, "tries-check", "scripted-policy")
        name_of = {c.id: n for n, c in cands.items()}
        for label, ids in chosen.items():
            for cid in ids:
                policy.queues[instruction[name_of[cid]]] += UTILITY[label]
        found = await utility.sample(Tries(out, policy_actor, concurrency=1), chosen, stale)
        complete = {"sampled": 1, "complete": 1, "incomplete": 0}
        want = {
            "trainable": complete | {"mixed_success": 1.0, "non_constant_reward": 1.0},
            "reserve": complete | {"mixed_success": 0.0, "non_constant_reward": 1.0},
            "easy": {"sampled": 0, "complete": 0, "incomplete": 0, "mixed_success": None, "non_constant_reward": None},
        }
        checks.append(_check("utility/report", found["labels"] == want and not stale, labels=found["labels"]))
        sampled = {cid: UTILITY[label] for label, ids in chosen.items() for cid in ids}
        played = {instruction[n]: PLAN[n]["policy"] + sampled.get(cands[n].id, []) for n in PLAN}
        checks.append(_check("scripts/played", policy.played == played, played=policy.played))
    for c in checks:
        print(json.dumps(c, ensure_ascii=False, default=str), flush=True)
    (out / "check.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False, default=str) + "\n" for c in checks))
    return checks


async def desktop_explore(out: Path) -> tuple[Path, list[dict]]:
    """The scripted explorer try on the gedit edit cell, through ``explore.Explorer`` on the desktop template."""
    cell = Inventory.load(INVENTORY_DIR / "desktop.json").cell(DESKTOP_CELL)
    inv = Inventory(substrate="desktop", version=1, cells=(cell.model_copy(update={"added_in": 1}),))
    planner = Planner.open(out / "planner.json", [inv], {cell.family: "train"}, run_seed="tries-check")
    with smoke.ScriptedPolicy(DESKTOP_SUCCESS) as model:
        row = await Explorer(out / "explore", planner, base_url=model.base_url).run_try()
    (home,) = (out / "explore" / "tries").iterdir()
    want = {"drop": None, "depth": 5, "changes": ['files:["/home/user/Documents/list.txt"]']}
    got = {k: row.get(k) for k in want}
    checks = [_check("desktop/explore", got == want, got=got, infra=row.get("infra"))]
    checks.append(_check("desktop/explore/frames", (home / "trace" / "frames" / "0.png").exists()))
    return home / "trace", checks


def desktop_author(out: Path, trace_dir: Path) -> tuple[Candidate, dict]:
    """The author call on the explorer's trace through a scripted endpoint, its spec compiled: the candidate S4 runs and
    the record S3.4 gates."""
    brief = CellBrief(try_id="desktop-check", cell_id=DESKTOP_CELL, wording="in gedit, change something that already exists",
                      memory=(), value_seeds=(), depth_target=4)  # fmt: skip
    log = CallLog(out / "author_calls.jsonl")
    with smoke.ScriptedPolicy([json.dumps(DESKTOP_AUTHORED)]) as model:
        generator = Generator(ChatClient(base_url=model.base_url, model="scripted-author"), CostLedger(), log)
        spec = author(generator, trace_dir, desktop_spec.masks(), brief)
    log.close()
    trace = Trace.load(trace_dir)
    verifier = compile_spec(spec, trace.start, trace.last, trace.steps)
    record = task_record(spec, verifier, dict(trace.record))
    return Candidate.from_authored("gedit-s4-authored", spec, verifier, trace_dir), record


async def desktop_run(out: Path) -> list[dict]:
    trace_dir, checks = await desktop_explore(out)
    candidate, record = desktop_author(out, trace_dir)
    trace = Trace.load(trace_dir)
    spec = Spec.model_validate(candidate.spec)
    report = await gate.offline_gate(spec, record, trace.start, trace.last, during=trace.steps)
    checks.append(_check("desktop/s3.4", report.passed, failed=[c.name for c in report.failed()]))
    rules = gate.static_rules(spec, trace, load_frames(trace_dir), masks=desktop_spec.masks())
    checks.append(_check("desktop/static_rules", all(r.ok for r in rules), rules=[r.detail for r in rules]))
    checks.append(_check("desktop/record", candidate.record.verify["lang"] == "python-reward"
                         and candidate.record.instruction == DESKTOP_AUTHORED["instruction"]))  # fmt: skip
    policy = ScriptedEpisodes({candidate.record.instruction: DESKTOP_POLICY})
    solver = ScriptedEpisodes({})
    with policy, solver:
        actors = (Actor("policy", policy.base_url, "scripted-policy", timeout_s=REQUEST_TIMEOUT_S),
                  Actor("solver", solver.base_url, "scripted-solver", timeout_s=REQUEST_TIMEOUT_S))  # fmt: skip
        tries = Tries(out, *actors, concurrency=1)
        summary = await tries.run(candidate)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        got = (summary["label"], summary["policy"]["successes"], summary["reruns"])
        checks.append(_check("desktop/label", got == ("trainable", 1, 0), got=got, summary=summary))
        checks += await check_rollouts(tries, candidate, "desktop", "policy", DESKTOP_POLICY)
    for c in checks:
        print(json.dumps(c, ensure_ascii=False, default=str), flush=True)
    (out / "check.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False, default=str) + "\n" for c in checks))
    return checks


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="a new directory for the candidates, rollouts and check.jsonl")
    parser.add_argument("--substrate", choices=("mobilegym", "desktop"), default="mobilegym")
    args = parser.parse_args(argv)
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"{args.out} is not empty; each check runs into a new directory")
    args.out.mkdir(parents=True, exist_ok=True)
    checks = asyncio.run(desktop_run(args.out) if args.substrate == "desktop" else run(args.out))
    failed = [c["check"] for c in checks if not c["ok"]]
    print(json.dumps({"checks": len(checks), "failed": failed}, ensure_ascii=False))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
