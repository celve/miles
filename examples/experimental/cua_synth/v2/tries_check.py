"""The S4 live check: three candidates through ``tries.Tries`` on real MobileGym sandboxes with scripted endpoints in
place of the policy and solver, then the utility sample of what they were labelled.

    python -m examples.experimental.cua_synth.v2.tries_check <out>

Each candidate is the smoke's WeChat record (``smoke.wechat_record``) under its own instruction, which the scripted
endpoint reads to pick the candidate's next episode script (``smoke``'s replies; ``INFRA`` answers 503, which aborts
the episode as an infra failure):

| candidate | policy episodes | solver episodes | expected |
| --- | --- | --- | --- |
| ``trainable`` | infra, success, no-op, format error, refusal | – | trainable, 1/4, one rerun |
| ``reserve`` | 4 no-ops | no-op, success | reserve, 0/4 then 1/2 |
| ``held`` | infra on every attempt | – | held (infra), 3 reruns, 7 attempts |

Every valid rollout's values are checked (reward, state, eligibility, the verifier's own score) and its trace with
``smoke.check_trace``, early exits included; an infra attempt's trace must record the abort. The utility sample then
reruns one candidate per label at group size 8 (trainable: a success and 7 no-ops; reserve: a format error and 7
no-ops) and must report trainable mixed and non-constant, reserve constant in success yet non-constant in reward.
Episodes run one at a time per candidate. Prints one JSON line per check and exits 1 on any mismatch. Needs what the
smoke needs: the AgentENV variables, ``MOBILEGYM_ROOT`` and the MobileGym template this checkout builds.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from examples.experimental.cua_synth.v2 import smoke, utility
from examples.experimental.cua_synth.v2.tries import Actor, Candidate, Tries, load_rollouts

INFRA = "infra"
SUCCESS = [*smoke.WECHAT_DONE, smoke.DONE]
NO_OP = [smoke.DONE]
FORMAT = [*smoke.WECHAT_DONE, smoke.NO_ACTION]
REFUSAL = [*smoke.WECHAT_DONE, None]
# per script: reward, state_success, eligible, verifier_score (smoke's WECHAT_CASES)
EXPECT = {
    "success": (1.0, True, True, 1.0),
    "no_op": (0.0, False, True, 0.0),
    "format": (-1.0, True, False, 1.0),
    "refusal": (0.0, True, False, 0.5),
}
SCRIPTS = {"success": SUCCESS, "no_op": NO_OP, "format": FORMAT, "refusal": REFUSAL}
PLAN = {
    "trainable": {"policy": [INFRA, "success", "no_op", "format", "refusal"]},
    "reserve": {"policy": ["no_op"] * 4, "solver": ["no_op", "success"]},
    "held": {"policy": [INFRA] * 7},
}
UTILITY = {"trainable": ["success"] + ["no_op"] * 7, "reserve": ["format"] + ["no_op"] * 7}


class ScriptedEpisodes(smoke.ScriptedPolicy):
    """A chat endpoint that plays, for each instruction, its episode scripts in order: an episode starts at a request
    holding only the system prompt and the task turn, so each instruction's episodes must run one at a time."""

    def __init__(self, scripts: dict[str, list[str]]):
        super().__init__([])
        self.queues = {text: list(names) for text, names in scripts.items()}
        self.current: dict[str, tuple[str, int]] = {}
        self.played: dict[str, list[str]] = {text: [] for text in scripts}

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


def _check(name: str, ok: bool, **facts) -> dict:
    return {"check": name, "ok": bool(ok), **facts}


async def check_rollouts(tries: Tries, name: str, role: str, scripts: list[str], start: int = 0) -> list[dict]:
    """Each saved rollout of ``role`` against the script it played: values for a valid one, the abort for infra."""
    rows = [r for r in load_rollouts(tries.home(candidate(name).id)) if r["actor"] == role]
    checks = []
    for row, script in zip(rows, scripts[start:], strict=False):
        trace = tries.home(candidate(name).id) / "rollouts" / row["rollout_id"] / "trace"
        problems = []
        if script == INFRA:
            if row["valid"] or not str(row["infra_error"]).startswith("ModelCallFailed"):
                problems.append(f"expected an infra attempt, got valid={row['valid']} {row['infra_error']!r}")
            _, found = await smoke.check_trace(trace, None, row["infra_error"])
        else:
            got = (row["reward"], row["state_success"], row["eligible"], row["verifier_score"])
            if not row["valid"] or got != EXPECT[script]:
                problems.append(f"expected {EXPECT[script]}, got {got} (valid={row['valid']}, {row['infra_error']})")
            if not (trace / "frames" / "0.png").exists():
                problems.append("no frames saved")
            _, found = await smoke.check_trace(
                trace, {"exit_status": row["exit_status"], "pillar1": row["pillar1"]}, None
            )
        problems += found
        checks.append(_check(f"{name}/{role}/{row['rollout_id']}:{script}", not problems, problems=problems))
    if len(rows) != len(scripts):
        checks.append(_check(f"{name}/{role}/count", False, rollouts=len(rows), scripts=len(scripts)))
    return checks


async def run(out: Path) -> list[dict]:
    names = list(PLAN)
    instruction = {n: candidate(n).record.instruction for n in names}
    policy = ScriptedEpisodes({instruction[n]: PLAN[n]["policy"] + UTILITY.get(n, []) for n in names})
    solver = ScriptedEpisodes({instruction[n]: PLAN[n].get("solver", []) for n in names})
    checks = []
    with policy, solver:
        actors = Actor("policy", policy.base_url, "scripted-policy"), Actor(
            "solver", solver.base_url, "scripted-solver"
        )
        per = {n: Tries(out, *actors, concurrency=1) for n in names}
        summaries = dict(zip(names, await asyncio.gather(*(per[n].run(candidate(n)) for n in names)), strict=True))
        for summary in summaries.values():
            print(json.dumps(summary, ensure_ascii=False), flush=True)
        trainable, reserve, held = summaries["trainable"], summaries["reserve"], summaries["held"]
        checks += [
            _check(
                "trainable/label",
                (trainable["label"], trainable["policy"]["successes"], trainable["reruns"], trainable["solver"])
                == ("trainable", 1, 1, None),
                summary=trainable,
            ),
            _check(
                "reserve/label",
                (reserve["label"], reserve["policy"]["successes"], reserve["solver"]["successes"], reserve["reruns"])
                == ("reserve", 0, 1, 0),
                summary=reserve,
            ),
            _check(
                "held/label",
                (held["label"], held["reason"], held["reruns"], held["solver"]) == ("held", "infra", 3, None)
                and len(load_rollouts(per["held"].home(candidate("held").id))) == 7,
                summary=held,
            ),
            _check("labels/checkpoint", all(s["checkpoint"] == "scripted-policy" for s in summaries.values())),
        ]
        for n in names:
            checks += await check_rollouts(per[n], n, "policy", PLAN[n]["policy"])
            if "solver" in PLAN[n]:
                checks += await check_rollouts(per[n], n, "solver", PLAN[n]["solver"])
        tries = Tries(out, Actor("policy", policy.base_url, "scripted-policy"), concurrency=1)
        found = await utility.sample(tries, utility.pick(out, 1, "tries-check"))
        want = {
            "trainable": {
                "sampled": 1,
                "complete": 1,
                "incomplete": 0,
                "mixed_success": 1.0,
                "non_constant_reward": 1.0,
            },
            "reserve": {
                "sampled": 1,
                "complete": 1,
                "incomplete": 0,
                "mixed_success": 0.0,
                "non_constant_reward": 1.0,
            },
            "easy": {"sampled": 0, "complete": 0, "incomplete": 0, "mixed_success": None, "non_constant_reward": None},
        }
        checks.append(_check("utility/report", found["labels"] == want, labels=found["labels"]))
        played = {instruction[n]: PLAN[n]["policy"] + UTILITY.get(n, []) for n in names}
        checks.append(_check("scripts/played", policy.played == played, played=policy.played))
    for c in checks:
        print(json.dumps(c, ensure_ascii=False, default=str), flush=True)
    (out / "check.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False, default=str) + "\n" for c in checks))
    return checks


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="a new directory for the candidates, rollouts and check.jsonl")
    args = parser.parse_args(argv)
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"{args.out} is not empty; each check runs into a new directory")
    args.out.mkdir(parents=True, exist_ok=True)
    checks = asyncio.run(run(args.out))
    failed = [c["check"] for c in checks if not c["ok"]]
    print(json.dumps({"checks": len(checks), "failed": failed}, ensure_ascii=False))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
