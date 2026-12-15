"""The end-to-end live check: the ``pipeline`` command on real MobileGym sandboxes with every model role scripted,
killed mid-S4 and resumed, then its emitted record taken through the §7 smoke path.

    python -m examples.experimental.cua_synth.v2.pipeline_check <out>

Four tries of the Notes create cell (one-cell inventory), each explorer episode a scripted note (``smoke.ScriptedPolicy``
replies, played in order); the author answers each try with its note's spec; the policy and solver play per-instruction
episode scripts; the judge is a fixture endpoint that calls a state completed when its only change is one new note with the request's
quoted title and content, calls the ``Books`` request ambiguous, and refuses repair requests:

| try | note | expected |
| --- | --- | --- |
| 1 | Groceries / milk | policy 2/4: emitted ``trainable``; the run is killed after its second rollout and resumed |
| 2 | Groceries / milk | ``dedup:duplicate`` of try 1, before S4 |
| 3 | Errands / bank | policy 0/4 and solver 0/2: ``s5:held`` |
| 4 | Books / novel | ``s5:dropped``: the judge calls the instruction ambiguous |

The first ``pipeline run`` (a subprocess) is killed (SIGKILL) once try 1's second rollout is saved; the second run of
the same command finishes try 1 from disk (S4 rerun after its interrupted rollouts, which the log keeps apart; its
explorer and author not rerun)
and runs tries 2–4. Then the emitted file must import through ``records.load_cua_synth`` with its manifest, the
reserve file hold nothing, every try have its synthesis log, and the emitted record, loaded, run through
``agent.run`` score 1.0 on a scripted success and 0.0 on a no-op. Prints one JSON line per check and exits 1 on any
mismatch. Needs the AgentENV variables and ``MOBILEGYM_ROOT``, as ``explore`` and ``tries``.

``--substrate desktop`` runs the desktop case instead: three tries of the gedit edit cell on the desktop template
(``--inventory`` of that one cell, ``--allow-provisional``), each explorer episode appending a word to the shopping list
and saving it, the author's spec the line it added, and a judge calling a state completed when its only change is the
request's quoted word added to that list:

| try | line | expected |
| --- | --- | --- |
| 1 | milk | policy 2/4: emitted ``trainable``, imported on its desktop template, and through ``agent.run`` |
| 2 | milk | ``dedup:duplicate`` of try 1 |
| 3 | bread | policy 1/4, then S5's confirming episode on the final record succeeds: emitted ``trainable`` |
| 4 | milk, bread | policy 0/4: ``s5:held`` |
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from examples.experimental.cua_synth.calls import read_calls
from examples.experimental.cua_synth.v2 import pipeline, smoke
from examples.experimental.cua_synth.v2.explore import _slug
from examples.experimental.cua_synth.v2.explore_check import CELL
from examples.experimental.cua_synth.v2.inventory import INVENTORY_DIR, Inventory
from examples.experimental.pillar1 import agent, records

NOTES = {1: ("Groceries", "milk"), 2: ("Groceries", "milk"), 3: ("Errands", "bank"), 4: ("Books", "novel")}
AMBIGUOUS = "Books"
# a new note's own fields besides its id and clock stamp, as Notes saves one made from its grid
NEW_NOTE = {"folderId": "unfiled"}
REQUEST_TIMEOUT_S = 60.0


def note(title: str, content: str) -> list[str]:
    """The explorer's and a successful policy's episode: a new Notes note, then done (explore_check's NEW_NOTE)."""
    return [*smoke.act("click(x=473, y=1050)", "click(x=100, y=268)", f'type(text="{title}")', "click(x=80, y=400)",
                       f'type(text="{content}")', "click(x=520, y=105)"), smoke.WAIT, smoke.DONE]  # fmt: skip


NO_OP = [smoke.DONE]


def instruction(title: str, content: str) -> str:
    return f'Add a note titled "{title}" that says "{content}"'


def spec_reply(title: str, content: str) -> str:
    entries = [{"class": "required", "path": "notes.notes", "entity": "new_row", "field": field,
                "value": {"target": value}} for field, value in (("title", title), ("content", content))]  # fmt: skip
    literals = [{"text": title, "entry": 0}, {"text": content, "entry": 1}]
    return json.dumps({"instruction": instruction(title, content), "entries": entries, "literals": literals})


class Episodes(smoke.ScriptedPolicy):
    """An endpoint playing episode scripts: by the request's task text when ``by_task`` (each task's episodes one at
    a time), else in order. An episode starts at a request with only the system prompt and the first user turn."""

    def __init__(self, scripts: dict[str, list[list[str]]] | list[list[str]], by_task: bool):
        super().__init__([])
        self.by_task = by_task
        self.queues = {k: list(v) for k, v in scripts.items()} if by_task else {"": list(scripts)}
        self.current: dict[str, tuple[list[str], int]] = {}
        self.played: dict[str, int] = {}

    def _answer(self, body: dict) -> tuple[int, dict | str]:
        task = ""
        if self.by_task:
            texts = next(smoke._texts(m) for m in body["messages"] if m.get("role") == "user")
            task = texts[-1].removeprefix("Task: ") if texts else ""
        if task not in self.queues:
            return 500, f"no scripts for {task[:200]!r}"
        if len(body["messages"]) == 2:
            if not self.queues[task]:
                return 500, "the episode scripts ran out"
            self.current[task] = (self.queues[task].pop(0), 0)
            self.played[task] = self.played.get(task, 0) + 1
        replies, turn = self.current[task]
        self.current[task] = (replies, turn + 1)
        if turn >= len(replies):
            return 500, f"the script has no reply for turn {turn + 1}"
        return 200, {"choices": [{"message": {"role": "assistant", "content": replies[turn]}}]}


class Replies(smoke.ScriptedPolicy):
    """A JSON endpoint whose reply to each request is ``answer(request body)``."""

    def __init__(self, answer):
        super().__init__([])
        self.answer = answer

    def _answer(self, body: dict) -> tuple[int, dict | str]:
        self.requests.append(body)
        if (content := self.answer(body)) is None:
            return 500, "this fixture does not answer that request"
        return 200, {"choices": [{"message": {"role": "assistant", "content": content}}],
                     "usage": {"prompt_tokens": 100, "completion_tokens": 20}}  # fmt: skip


def author_answer(order: list[tuple[str, str]]):
    """The author's reply for each call in turn: the spec of that try's note."""
    queue = list(order)
    return lambda body: spec_reply(*queue.pop(0))


def judge_answer(body: dict) -> str | None:
    """Completed when the only change is one new note holding the request's quoted title and content and nothing else."""
    user = body["messages"][-1]["content"]
    shown = json.loads(user[0]["text"] if isinstance(user, list) else user)
    if "request" not in shown:
        return None  # a repair request: this fixture repairs nothing
    request = shown["request"]
    if AMBIGUOUS in request:
        return json.dumps({"verdict": "cant_tell", "reason": "which notebook?", "instruction": "ambiguous"})
    title, content = re.findall(r'"([^"]+)"', request)
    changes = shown["changes"]
    row = changes[0]["after"] if len(changes) == 1 and changes[0]["kind"] == "added" else None
    done = (
        isinstance(row, dict)
        and str(changes[0]["path"]).startswith("notes.notes[")
        and {k: v for k, v in row.items() if k not in ("id", "updatedAt")}
        == NEW_NOTE | {"title": title, "content": content}
    )
    return json.dumps({"verdict": "completed" if done else "failed", "reason": "fixture", "instruction": "clear"})


def one_cell_inventory(out: Path, name: str = "mobilegym.json", cell: str = CELL) -> Path:
    inv = Inventory.load(INVENTORY_DIR / name)
    path = out / "inventory.json"
    path.write_text(inv.model_copy(update={"cells": (inv.cell(cell),)}).model_dump_json(indent=1))
    return path


def _check(name: str, ok: bool, **facts) -> dict:
    return {"check": name, "ok": bool(ok), **facts}


def command(out: Path, urls: dict[str, str], inventory: Path, candidates: int, *extra: str) -> list[str]:
    return [
        sys.executable, "-m", "examples.experimental.cua_synth.v2.pipeline", "run", str(out),
        "--base-url", urls["explorer"], "--author-base-url", urls["author"],
        "--policy-url", urls["policy"], "--policy-checkpoint", "scripted-policy",
        "--policy-timeout", str(REQUEST_TIMEOUT_S),
        "--solver-url", urls["solver"], "--solver-checkpoint", "scripted-solver",
        "--solver-timeout", str(REQUEST_TIMEOUT_S),
        "--judge-url", urls["judge"], "--judge-model", "fixture-judge", "--judge-family", "glm",
        "--author-family", "qwen", "--candidates", str(candidates), "--concurrency", "1", "--episodes", "1",
        "--run-seed", "pipeline-check", "--inventory", str(inventory),
        "--gpus", "default=2", "fixture-judge=1", *extra,
    ]  # fmt: skip


def run_until(cmd: list[str], log: Path, stop: Path | None, timeout_s: float = 3600) -> int | None:
    """Run ``cmd``; SIGKILL its process group once ``stop`` exists. Its exit code, or None when it was killed."""
    with log.open("w") as sink:
        proc = subprocess.Popen(cmd, stdout=sink, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic() + timeout_s
        while proc.poll() is None:
            if stop is not None and stop.exists():
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                return None
            if time.monotonic() > deadline:
                os.killpg(proc.pid, signal.SIGKILL)
                raise TimeoutError(f"{cmd[3]} ran past {timeout_s} s")
            time.sleep(1)
        return proc.returncode


def try_id(n: int, cell: str = CELL) -> str:
    return f"{cell}@{n - 1}"


async def smoke_path(record, policy: Episodes) -> list[dict]:
    """The emitted record as training runs it: prompt row → materialize → reset → episode → training reward."""
    row = records.prompt_row(record)
    checks = []
    for name, want in (("success", 1.0), ("no_op", 0.0)):
        result = await agent.run(policy.base_url, row["prompt"], metadata=row["metadata"])
        reward = await agent.reward_func(None, type("S", (), {"metadata": result})())
        checks.append(_check(f"smoke/{name}", reward == want, reward=reward, exit_status=result.get("exit_status")))
    return checks


def run(out: Path) -> list[dict]:
    inventory = one_cell_inventory(out)
    explorer = Episodes([note(*NOTES[n]) for n in sorted(NOTES)], by_task=False)
    author = Replies(author_answer([NOTES[n] for n in (1, 2, 3, 4)]))
    first = [note(*NOTES[1]), note(*NOTES[1]), NO_OP, NO_OP]
    policy = Episodes({instruction(*NOTES[1]): list(first), instruction(*NOTES[3]): [NO_OP] * 4,
                       instruction(*NOTES[4]): [note(*NOTES[4]), NO_OP, NO_OP, NO_OP]}, by_task=True)  # fmt: skip
    solver = Episodes({instruction(*NOTES[3]): [NO_OP] * 2}, by_task=True)
    judge = Replies(judge_answer)
    checks = []
    with explorer, author, policy, solver, judge:
        urls = {"explorer": explorer.base_url, "author": author.base_url, "policy": policy.base_url,
                "solver": solver.base_url, "judge": judge.base_url}  # fmt: skip
        cid = pipeline.candidate_id(_slug(try_id(1)))
        stop = out / "candidates" / cid / "rollouts" / "1" / "rollout.json"
        code = run_until(command(out, urls, inventory, 4), out / "run1.log", stop)
        checks.append(_check("kill/killed_mid_s4", code is None, exit=code))
        planner = json.loads((out / "planner.json").read_text())
        checks.append(_check("kill/try_1_pending", [t["status"] for t in planner["tries"]] == ["pending"],
                             tries=[(t["id"], t["status"]) for t in planner["tries"]]))  # fmt: skip
        explored_once, authored_once = explorer.played.get("", 0), len(author.requests)
        policy.queues[instruction(*NOTES[1])] = list(first)
        code = run_until(command(out, urls, inventory, 3), out / "run2.log", None)
        checks.append(_check("resume/exit", code == 0, exit=code))
        checks += result_checks(out)
        checks.append(_check("resume/explorer_not_rerun", explorer.played.get("", 0) == 4 and explored_once == 1,
                             explorer_episodes=explorer.played.get("", 0)))  # fmt: skip
        checks.append(_check("resume/author_not_rerun", (authored_once, len(author.requests)) == (1, 4),
                             author_calls=(authored_once, len(author.requests))))  # fmt: skip
        log = [json.loads(line) for line in (out / "log" / f"{cid}.jsonl").open()]
        s4 = next(e for e in log if e["event"] == "s4")
        kept, rerun = ([int(r["rollout_id"]) for r in s4[k]] for k in ("interrupted", "attempts"))
        checks.append(_check("resume/interrupted_rollouts_kept_apart", kept and len(rerun) == 4 and min(rerun) > max(kept),
                             interrupted=kept, attempts=rerun))  # fmt: skip
        (loaded,) = records.load_cua_synth([out / "emit" / "train.jsonl"]) or [None]
        if loaded is not None:
            policy.queues[loaded.instruction] = [note(*NOTES[1]), NO_OP]
            checks += asyncio.run(smoke_path(loaded, policy))
    for c in checks:
        print(json.dumps(c, ensure_ascii=False, default=str), flush=True)
    (out / "check.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False, default=str) + "\n" for c in checks))
    return checks


def result_checks(out: Path) -> list[dict]:
    checks = []
    want = {1: ("emitted", None, "trainable"), 2: ("dedup", "dedup:duplicate", None), 3: ("s5", "s5:held", None),
            4: ("s5", "s5:dropped", None)}  # fmt: skip
    for n, expected in want.items():
        row = json.loads((out / "tries" / _slug(try_id(n)) / "funnel.json").read_text())
        got = (row["stage"], row["reason"], row.get("label"))
        checks.append(_check(f"try{n}/outcome", got == expected, got=got, detail=row.get("detail")))
        log = out / "log" / f"{pipeline.candidate_id(_slug(try_id(n)))}.jsonl"
        events = [json.loads(line)["event"] for line in log.open()] if log.exists() else []
        checks.append(_check(f"try{n}/log", events[:3] == ["try", "explore", "author"] and events[-1] == "cost",
                             events=events))  # fmt: skip
    planner = json.loads((out / "planner.json").read_text())
    statuses = [(t["status"], t.get("reason")) for t in planner["tries"]]
    checks.append(_check("planner/booked", statuses == [("accepted", None), ("failed", "dedup:duplicate"),
                                                         ("failed", "s5:held"), ("failed", "s5:dropped")],
                         statuses=statuses))  # fmt: skip
    try:
        loaded = records.load_cua_synth([out / "emit" / "train.jsonl"])
        ok = (
            len(loaded) == 1
            and loaded[0].template == records.mobilegym_pin()
            and re.fullmatch(r"cua_synth:notes-[0-9a-f]{12}-[0-9a-f]{12}", loaded[0].id)
        )
        checks.append(_check("emit/imports", ok, ids=[r.id for r in loaded]))
    except records.RecordError as e:
        checks.append(_check("emit/imports", False, error=str(e)))
    reserve = (out / "emit" / "reserve.jsonl").read_text()
    checks.append(_check("emit/reserve_empty", reserve == "", reserve=reserve[:200]))
    summary = json.loads((out / "summary.json").read_text())
    checks.append(_check("summary/labels", summary["labels"] == {"trainable": 1, "reserve": 0, "easy": 0},
                         labels=summary["labels"], per_trainable=summary["per_trainable"]))  # fmt: skip
    stages = {"explore", "author", "s4-policy", "s4-solver", "judge"}
    calls = {c.stage for p in out.glob("**/calls*.jsonl") for c in read_calls(p)}
    checks.append(_check("log/calls_by_role", stages <= calls, stages=sorted(calls)))
    return checks


DESKTOP_CELL = "desktop/text_editor/text_editor/edit"
DESKTOP_LIST = '["/home/user/Documents/list.txt"]'
LINES = {1: ("milk",), 2: ("milk",), 3: ("bread",), 4: ("milk", "bread")}
TYPED = {"milk": smoke.MILK, "bread": smoke.BREAD}


def line(words: tuple[str, ...]) -> list[str]:
    """The explorer's and a successful policy's desktop episode: ``words`` on new last lines of the list, saved."""
    return [*smoke.EDIT, *(a for w in words for a in TYPED[w]), *smoke.SAVE, smoke.DONE]


def line_instruction(words: tuple[str, ...]) -> str:
    said = " and ".join(f'"{w}"' for w in words)
    return f"Add {said} on {'a new line' if len(words) == 1 else 'new lines'} at the end of the shopping list and save it."


def line_reply(words: tuple[str, ...]) -> str:
    entries = [{"class": "required", "source": "files", "path": DESKTOP_LIST, "entity": "member", "value": {"target": w}}
               for w in words]  # fmt: skip
    literals = [{"text": w, "entry": i} for i, w in enumerate(words)]
    return json.dumps({"instruction": line_instruction(words), "entries": entries, "literals": literals})


def line_judge_answer(body: dict) -> str | None:
    """Completed when the only change is the request's quoted words added as the shopping list's new last lines."""
    user = body["messages"][-1]["content"]
    shown = json.loads(user[0]["text"] if isinstance(user, list) else user)
    if "request" not in shown:
        return None
    words = re.findall(r'"([^"]+)"', shown["request"])
    changes = shown["changes"]
    done = (
        len(changes) == 1
        and changes[0]["path"] == DESKTOP_LIST
        and changes[0]["after"] == [*changes[0]["before"], *words]
    )
    return json.dumps({"verdict": "completed" if done else "failed", "reason": "fixture", "instruction": "clear"})


def run_desktop(out: Path) -> list[dict]:
    inventory = one_cell_inventory(out, "desktop.json", DESKTOP_CELL)
    explorer = Episodes([line(LINES[n]) for n in sorted(LINES)], by_task=False)
    queue = [LINES[n] for n in sorted(LINES)]
    author = Replies(lambda body: line_reply(queue.pop(0)))
    milk, bread, both = LINES[1], LINES[3], LINES[4]
    policy = Episodes({line_instruction(milk): [line(milk), line(milk), NO_OP, NO_OP],
                       line_instruction(bread): [line(bread), NO_OP, NO_OP, NO_OP, line(bread)],
                       line_instruction(both): [NO_OP] * 4}, by_task=True)  # fmt: skip
    solver = Episodes({}, by_task=True)
    judge = Replies(line_judge_answer)
    checks = []
    with explorer, author, policy, solver, judge:
        urls = {"explorer": explorer.base_url, "author": author.base_url, "policy": policy.base_url,
                "solver": solver.base_url, "judge": judge.base_url}  # fmt: skip
        code = run_until(command(out, urls, inventory, 4, "--allow-provisional"), out / "run.log", None)
        checks.append(_check("desktop/exit", code == 0, exit=code))
        want = {1: ("emitted", None, "trainable"), 2: ("dedup", "dedup:duplicate", None),
                3: ("emitted", None, "trainable"), 4: ("s5", "s5:held", None)}  # fmt: skip
        for n, expected in want.items():
            row = json.loads((out / "tries" / _slug(try_id(n, DESKTOP_CELL)) / "funnel.json").read_text())
            got = (row["stage"], row["reason"], row.get("label"))
            checks.append(_check(f"desktop/try{n}/outcome", got == expected, got=got, detail=row.get("detail")))
            log = out / "log" / f"{pipeline.candidate_id(_slug(try_id(n, DESKTOP_CELL)))}.jsonl"
            events = [json.loads(e)["event"] for e in log.open()] if log.exists() else []
            checks.append(_check(f"desktop/try{n}/log", events[:3] == ["try", "explore", "author"]
                                 and events[-1] == "cost", events=events))  # fmt: skip
        planner = json.loads((out / "planner.json").read_text())
        statuses = [(t["status"], t.get("reason")) for t in planner["tries"]]
        checks.append(_check("desktop/planner/booked", statuses == [("accepted", None), ("failed", "dedup:duplicate"),
                             ("accepted", None), ("failed", "s5:held")], statuses=statuses))  # fmt: skip
        log = out / "log" / f"{pipeline.candidate_id(_slug(try_id(3, DESKTOP_CELL)))}.jsonl"
        events = [json.loads(e) for e in log.open()] if log.exists() else []
        s5 = next((e for e in events if e["event"] == "s5"), {})
        extra = s5.get("extra") or []
        checks.append(
            _check("desktop/s5/confirming_episode", [r.get("actor") for r in extra] == ["policy"], extra=extra)
        )
        keys = [json.loads(p.read_text())["key"] for p in sorted((out / "candidates").glob("*/pipeline.json"))]
        checks.append(_check("desktop/dedup/operation", [k["operation"] for k in keys] == ["edit"] * 3,
                             operations=[k["operation"] for k in keys]))  # fmt: skip
        try:
            emitted = records.load_cua_synth([out / "emit" / "train.jsonl"])
            ok = len(emitted) == 2 and all(r.template in records.V2_DESKTOP_TEMPLATES and re.fullmatch(
                r"cua_synth:text_editor-[0-9a-f]{12}-[0-9a-f]{12}", r.id) for r in emitted)  # fmt: skip
            checks.append(_check("desktop/emit/imports", ok, ids=[r.id for r in emitted]))
            loaded = next(r for r in emitted if r.instruction == line_instruction(milk))
            policy.queues[loaded.instruction] = [line(milk), NO_OP]
            checks += [{**c, "check": "desktop/" + c["check"]} for c in asyncio.run(smoke_path(loaded, policy))]
        except (records.RecordError, ValueError, StopIteration) as e:
            checks.append(_check("desktop/emit/imports", False, error=repr(e)))
    for c in checks:
        print(json.dumps(c, ensure_ascii=False, default=str), flush=True)
    (out / "check.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False, default=str) + "\n" for c in checks))
    return checks


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="a new directory for the run and check.jsonl")
    parser.add_argument("--substrate", choices=("mobilegym", "desktop"), default="mobilegym")
    args = parser.parse_args(argv)
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"{args.out} is not empty; each check runs into a new directory")
    args.out.mkdir(parents=True, exist_ok=True)
    checks = (run_desktop if args.substrate == "desktop" else run)(args.out.resolve())
    failed = [c["check"] for c in checks if not c["ok"]]
    print(json.dumps({"checks": len(checks), "failed": failed}, ensure_ascii=False))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
