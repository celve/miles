"""Design §2, §6, §7: each try goes from the planner through S4 and S5 to an emitted record Pillar 1 imports, or to a
logged loss; a duplicate is caught before S4; a run killed at any stage finishes from disk."""

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from examples.experimental.cua_synth.calls import CallLog, read_calls
from examples.experimental.cua_synth.generator import Completion, CostLedger, Generator
from examples.experimental.cua_synth.v2 import pipeline
from examples.experimental.cua_synth.v2.bundle import Trace
from examples.experimental.cua_synth.v2.explore import _slug
from examples.experimental.cua_synth.v2.inventory import Cell, Evidence, Inventory
from examples.experimental.cua_synth.v2.planner import Planner
from examples.experimental.cua_synth.v2.spec import Spec, compile_spec, task_record
from examples.experimental.cua_synth.v2.tries import Actor, Tries
from examples.experimental.pillar1 import records

from tests.fast.examples.experimental.cua_synth.v2 import author_cases as cases
from tests.fast.examples.experimental.cua_synth.v2 import s5_cases as fx

ROOT = os.environ.get("MOBILEGYM_ROOT", "")
pytestmark = pytest.mark.skipif(not (Path(ROOT) / "bench_env").is_dir(), reason="needs a MobileGym checkout")
NOTES = Cell(
    substrate="mobilegym", family="notes", app="notes", app_name="Notes (笔记)", operation="edit",
    evidence=(Evidence(source="audit", ref="notes:x"),), added_in=1,
)  # fmt: skip
SUCCESS = fx.edited(stamp=1797273300000)
# per trace: the policy's and the solver's rollouts, (end edit, reward)
ADMITTED = {"policy": [(None, 1.0), (fx.wrong_record, 0.0), (fx.untouched, 0.0), (SUCCESS, 1.0)]}
UNSOLVED = {"policy": [(fx.untouched, 0.0)] * 4, "solver": [(fx.untouched, 0.0)] * 2}
ONE_WIN = {"policy": [(None, 1.0), (fx.untouched, 0.0), (fx.untouched, 0.0), (fx.untouched, 0.0)]}


class Killed(BaseException):
    """The process dying at this point."""


class FakeExplorer:
    """The explorer as the pipeline reads it: a real planner on one cell; each try's trace a packed parity trace."""

    def __init__(self, out: Path, traces: list[str]):
        self.out, self.log, self.traces = out, CallLog(out / "calls.jsonl"), list(traces)
        self.planner = Planner.open(
            out / "planner.json", [Inventory(substrate="mobilegym", version=1, cells=(NOTES,))], {"notes": "train"},
            run_seed="r",
        )  # fmt: skip
        self.masks = SimpleNamespace(path=lambda app: out / "masks" / f"{app}.json")
        (out / "masks").mkdir(parents=True, exist_ok=True)
        self.masks.path("notes").write_text(json.dumps(cases.masks("notes").to_dict()))
        self.explored: list[str] = []

    def cell(self, cell_id: str) -> Cell:
        return next(c for c in self.planner.cells() if c.id == cell_id)

    async def run_try(self) -> dict | None:
        handed = self.planner.next_try()
        return None if handed is None else await self.explore(*handed)

    async def explore(self, t, brief) -> dict:
        trace_id = self.traces.pop(0)
        self.explored.append(t.id)
        home = self.out / "tries" / _slug(t.id)
        texts = cases.CASES[trace_id][2]
        cases.write_trace(trace_id, home / "trace")
        trace = Trace.load(home / "trace")
        frames = [cases.frame(i, *texts) for i in {0, *(b.frame for b in trace.steps)}]
        cases.write_trace(trace_id, home / "trace", frames)
        meta = json.loads((home / "trace" / "trace.json").read_text())
        # what the explorer's own record holds beyond a parity trace's: its native reset and suite, the pinned template
        meta["record"] |= {"apps": meta["record"]["synth"]["apps"], "patches": [], "suite": "mobilegym"}
        meta["template"] = records.mobilegym_pin()
        (home / "trace" / "trace.json").write_text(json.dumps(meta, ensure_ascii=False))
        row = {"try_id": t.id, "cell_id": t.cell_id, "calls": 4, "sandbox_s": 30.0, "drop": None, "depth": 2,
               "changes": ["apps:notes"], "trace_id": trace_id}  # fmt: skip
        (home / "explore.json").write_text(json.dumps(row))
        return row


class AuthorClient:
    """The author: each call answered with its trace's fixture reply, read from the prompt's cell and changes."""

    model = "fixture-author"

    def __init__(self, explorer: FakeExplorer, kill: bool = False):
        self.explorer, self.kill, self.calls = explorer, kill, 0

    def complete(self, messages):
        self.calls += 1
        if self.kill:
            raise Killed
        trace_id = json.loads((self.explorer.out / "tries" / self.current() / "explore.json").read_text())["trace_id"]
        reply = cases.CASES[trace_id][1].model_dump_json(by_alias=True)
        return Completion(text=reply, prompt_tokens=10, completion_tokens=5, raw="{}", status=200)

    def current(self) -> str:
        pending = [t for t in self.explorer.planner.state.tries if t.status == "pending"]
        return _slug(pending[-1].id)


class FakeTries(Tries):
    """S4 as ``Tries`` runs it, each episode a fixture rollout of its candidate's explorer trace."""

    def __init__(self, out: Path, plans: dict[str, dict], kill_at: int | None = None):
        super().__init__(out, Actor("policy", "http://policy", "iter_39"), Actor("solver", "http://solver", "solver-1"),
                         concurrency=1)  # fmt: skip
        self.plans, self.kill_at, self.episodes = plans, kill_at, 0

    async def _rollout(self, candidate, actor, base: Path) -> dict:
        self.episodes += 1
        if self.kill_at is not None and self.episodes == self.kill_at:
            raise Killed
        trace = Trace.load(Path(candidate.explorer))
        n = len([p for p in base.iterdir() if p.name.isdigit()])
        plan = self.plans[trace.record["task_id"]]
        if not (base.parent / "s4.json").exists():
            phase, record = actor.role, None
            ran = set()
        else:  # S5's extra episodes, on the final record
            phase = "confirm" if actor.role == "policy" else "extra_solver"
            spec = Spec.model_validate(candidate.spec)
            record = task_record(spec, compile_spec(spec, trace.start, trace.last), trace.record)
            ran = pipeline.s4_rollouts(base.parent)
        done = [p for p in base.iterdir() if p.name.isdigit() and p.name not in ran
                and json.loads((p / "rollout.json").read_text())["actor"] == actor.role]  # fmt: skip
        edit, reward = plan[phase][len(done)]
        fx.write_rollout(base, n, edit, trace_id=self.trace_of(candidate), actor=actor.role, reward=reward,
                         record=record)  # fmt: skip
        body = json.loads((base / str(n) / "rollout.json").read_text())
        body |= {"success": bool(body["eligible"] and reward == 1.0), "checkpoint": actor.checkpoint}
        (base / str(n) / "rollout.json").write_text(json.dumps(body))
        return body

    def trace_of(self, candidate) -> str:
        home = Path(candidate.explorer).parent
        return json.loads((home / "explore.json").read_text())["trace_id"]


def judge_answer(body: dict, images: int) -> dict:
    if body["request"].startswith("Show the notes as a list"):
        return {"verdict": "cant_tell", "reason": "which list?", "instruction": "ambiguous"}
    if "showWordCount" in json.dumps(body) and body["request"].startswith("Show"):
        return {"verdict": "failed", "reason": "fixture"}
    if body["request"].startswith("Show the notes as a single list"):
        seen = fx.changes(body)
        done = seen == {"notes.settings.notesViewMode": "list"}
        return {"verdict": "completed" if done else "failed", "reason": "fixture"}
    return fx.todo_judge()(body, images)


class JudgeChat(fx.FakeChat):
    def __init__(self, answer=judge_answer, kill: bool = False):
        super().__init__(answer, "glm-judge")
        self.kill = kill

    def complete(self, messages):
        if self.kill:
            raise Killed
        return super().complete(messages)


def make(out: Path, traces: list[str], plans: dict, *, author_kill=False, judge_kill=False, kill_at=None):
    explorer = FakeExplorer(out, traces)
    author = Generator(AuthorClient(explorer, author_kill), CostLedger(), explorer.log)
    tries = FakeTries(out, plans, kill_at)
    return pipeline.Pipeline(
        explorer, author, tries, JudgeChat(kill=judge_kill), judge_family="glm", author_family="qwen",
        mobilegym_root=ROOT,
    )  # fmt: skip


def go(p: pipeline.Pipeline, candidates: int) -> list[dict]:
    try:
        return asyncio.run(pipeline.run(p, candidates, 1))
    finally:
        p.explorer.log.close()


def plan_of(**by_trace) -> dict:
    """Rollout plans keyed by the task id the fixture trace's record carries."""
    out = {}
    for trace_id, plan in by_trace.items():
        task = json.loads(json.dumps(cases._packed()["traces"][trace_id.replace("__", ".")]["trace"]))["record"]
        out[task["task_id"]] = plan
    return out


def cid(try_id: str) -> str:
    return pipeline.candidate_id(_slug(try_id))


def test_a_run_emits_a_trainable_record_pillar1_imports_and_logs_every_loss(tmp_path):
    plans = plan_of(notes__todo_done=ADMITTED, notes__list_view=UNSOLVED, notes__list_view_and_count=ONE_WIN)
    p = make(tmp_path, ["notes.todo_done", "notes.todo_done", "notes.list_view", "notes.list_view_and_count"], plans)

    rows = go(p, 4)

    assert [(r["stage"], r["reason"]) for r in rows] == [
        ("emitted", None), ("dedup", "dedup:duplicate"), ("s5", "s5:held"), ("s5", "s5:dropped")]  # fmt: skip
    (loaded,) = records.load_cua_synth([tmp_path / "emit" / "train.jsonl"])
    assert loaded.id == rows[0]["id"] and loaded.id.startswith("cua_synth:notes-")
    assert loaded.template == Trace.load(tmp_path / "tries" / _slug(rows[0]["try_id"]) / "trace").template
    assert loaded.verify["reward"] == "success" and loaded.instruction == 'Tick off the to-do "明天去车站"'
    statuses = [(t.status, t.reason) for t in p.planner.state.tries]
    assert statuses == [("accepted", None), ("failed", "dedup:duplicate"), ("failed", "s5:held"),
                        ("failed", "s5:dropped")]  # fmt: skip
    assert p.planner.state.tries[0].signature == json.loads(
        (tmp_path / "candidates" / cid(rows[0]["try_id"]) / "result.json").read_text())["signature"]  # fmt: skip
    for row in rows:
        events = [json.loads(line)["event"] for line in (tmp_path / "log" / f"{cid(row['try_id'])}.jsonl").open()]
        assert events[:3] == ["try", "explore", "author"] and events[-2:] == ["result", "cost"]
    first = [json.loads(line) for line in (tmp_path / "log" / f"{cid(rows[0]['try_id'])}.jsonl").open()]
    assert {e["event"] for e in first} >= {"gate", "dedup", "s4", "s5", "result"}
    assert {c.stage for c in read_calls(tmp_path / "tries" / _slug(rows[0]["try_id"]) / "calls.jsonl")} == {"author"}
    summary = pipeline.report(tmp_path)
    assert summary["labels"] == {"trainable": 1, "reserve": 0, "easy": 0}
    assert {s: v["lost"] for s, v in summary["stages"].items()} == {
        "explore": 0, "author": 0, "gate": 0, "static": 0, "dedup": 1, "s4": 0, "s5": 2, "emit": 0}  # fmt: skip
    assert summary["cost"]["calls"]["author"] == 4 and summary["per_trainable"]["calls"]["judge"] > 0


def test_a_settings_change_in_an_edit_cell_adds_the_settings_operation(tmp_path):
    p = make(tmp_path, ["notes.list_view"], plan_of(notes__list_view=ONE_WIN))

    (row,) = go(p, 1)

    assert row["stage"] == "emitted"
    assert "mobilegym/notes/notes/settings" in {c.id for c in p.planner.cells()}


def test_a_sole_positive_that_needs_confirming_gets_a_fresh_rollout_on_the_final_verifier(tmp_path):
    sole = {"policy": [(fx.edited(settings={"showWordCount": False}), 0.0), (fx.wrong_record, 0.0),
                       (fx.untouched, 0.0), (fx.wrong_record, 0.0)], "solver": [(fx.untouched, 0.0)] * 2,
            "confirm": [(SUCCESS, 1.0)]}  # S4 scores the sole win 0 before the incidental step  # fmt: skip
    p = make(tmp_path, ["notes.todo_done"], plan_of(notes__todo_done=sole))
    p.judge = JudgeChat(fx.todo_judge(tolerate=(fx.WORD_COUNT,)))

    (row,) = go(p, 1)

    assert (row["stage"], row["label"]) == ("emitted", "trainable")
    home = tmp_path / "candidates" / cid(row["try_id"])
    extra = sorted({p.name for p in (home / "rollouts").iterdir()} - pipeline.s4_rollouts(home))
    assert extra == ["6"]


@pytest.mark.parametrize("where", ["author", "s4", "s5"])
def test_a_run_killed_mid_try_finishes_it_from_disk(tmp_path, where):
    plans = plan_of(notes__todo_done=ADMITTED)
    killed = make(tmp_path, ["notes.todo_done"], plans, author_kill=where == "author", kill_at=3 if where == "s4" else None,
                  judge_kill=where == "s5")  # fmt: skip
    with pytest.raises(Killed):
        go(killed, 1)
    (t,) = killed.planner.state.tries
    assert t.status == "pending"

    again = make(tmp_path, [], plans)
    rows = go(again, 0)

    assert [(r["stage"], r["label"]) for r in rows] == [("emitted", "trainable")]
    assert again.explorer.explored == [] and again.planner.state.tries[0].status == "accepted"
    home = tmp_path / "candidates" / cid(t.id)
    assert again.tries.episodes == (4 if where != "s5" else 0)
    assert (home / "rollouts.aside-0").is_dir() == (where == "s4")
    assert len(records.load_cua_synth([tmp_path / "emit" / "train.jsonl"])) == 1


def test_a_run_killed_before_the_explorer_finished_explores_the_same_try_again(tmp_path):
    p = make(tmp_path, ["notes.todo_done"], plan_of(notes__todo_done=ADMITTED))
    t, _ = p.planner.next_try()
    (tmp_path / "tries" / _slug(t.id) / "raw").mkdir(parents=True)

    again = make(tmp_path, ["notes.todo_done"], plan_of(notes__todo_done=ADMITTED))
    (row,) = go(again, 0)

    assert again.explorer.explored == [t.id] and row["stage"] == "emitted"
    assert (tmp_path / "tries" / f"{_slug(t.id)}.aside-0" / "raw").is_dir()


def test_an_emitted_reserve_task_goes_to_a_file_training_import_refuses(tmp_path):
    reserve = {"policy": [(fx.untouched, 0.0), (fx.wrong_record, 0.0), (fx.untouched, 0.0), (fx.wrong_record, 0.0)],
               "solver": [(None, 1.0), (fx.untouched, 0.0)]}  # fmt: skip
    p = make(tmp_path, ["notes.todo_done"], plan_of(notes__todo_done=reserve))

    (row,) = go(p, 1)

    assert (row["stage"], row["label"]) == ("emitted", "reserve")
    assert records.load_cua_synth([tmp_path / "emit" / "train.jsonl"]) == []
    with pytest.raises(records.RecordError, match="only trainable"):
        records.load_cua_synth([tmp_path / "emit" / "reserve.jsonl"])
