"""Design §2, §6, §7: each try goes from the planner through S4 and S5 to an emitted record Pillar 1 imports, or to a
logged loss; a duplicate is caught before S4; a run killed at any stage finishes from disk."""

import asyncio
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from examples.experimental.browser_page.sandbox import SandboxSpec
from examples.experimental.cua_synth.calls import CallLog, read_calls
from examples.experimental.cua_synth.generator import Completion, CostLedger, Generator
from examples.experimental.cua_synth.v2 import admit, desktop_spec, explore, pipeline
from examples.experimental.cua_synth.v2.bundle import Bundle, Trace
from examples.experimental.cua_synth.v2.explore import _slug
from examples.experimental.cua_synth.v2.inventory import Cell, Evidence, Inventory
from examples.experimental.cua_synth.v2.planner import Planner
from examples.experimental.cua_synth.v2.spec import Spec, compile_spec, task_record
from examples.experimental.cua_synth.v2.tries import ROLLOUT_SCHEMA, Actor, Candidate, Tries
from examples.experimental.pillar1 import records
from tests.fast.examples.experimental.cua_synth.v2 import author_cases as cases
from tests.fast.examples.experimental.cua_synth.v2 import s5_cases as fx
from tests.fast.examples.experimental.cua_synth.v2.desktop_fixtures import FIXTURES

ROOT = os.environ.get("MOBILEGYM_ROOT", "")
pytestmark = pytest.mark.skipif(not (Path(ROOT) / "bench_env").is_dir(), reason="needs a MobileGym checkout")
NOTES = Cell(
    substrate="mobilegym", family="notes", app="notes", app_name="Notes (笔记)", operation="edit",
    evidence=(Evidence(source="audit", ref="notes:x"),), added_in=1,
)  # fmt: skip
SUCCESS = fx.edited(stamp=1797273300000)
# per trace: the policy's and the solver's rollouts, (end edit, reward)
INFRA = "infra"
ADMITTED = {"policy": [(None, INFRA), (None, 1.0), (fx.wrong_record, 0.0), (fx.untouched, 0.0), (SUCCESS, 1.0)]}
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

    def __init__(self, explorer: FakeExplorer, kill: bool = False, replies: dict | None = None):
        self.explorer, self.kill, self.calls, self.replies = explorer, kill, 0, replies or {}

    def complete(self, messages):
        self.calls += 1
        if self.kill:
            raise Killed
        trace_id = json.loads((self.explorer.out / "tries" / self.current() / "explore.json").read_text())["trace_id"]
        reply = self.replies.get(trace_id) or cases.CASES[trace_id][1].model_dump_json(by_alias=True)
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
        attempts = json.loads((base.parent / pipeline.S4_ATTEMPTS).read_text())
        if "rollouts" not in attempts:  # S4's own run, after an interrupted one's rollouts
            phase, record = actor.role, None
            ran = set(attempts["before"])
        else:  # S5's extra episodes, on the final record
            phase = "confirm" if actor.role == "policy" else "extra_solver"
            spec = Spec.model_validate(candidate.spec)
            record = task_record(spec, compile_spec(spec, trace.start, trace.last), trace.record)
            ran = set(attempts["rollouts"])
        done = [p for p in base.iterdir() if p.name.isdigit() and p.name not in ran and (p / "rollout.json").exists()
                and json.loads((p / "rollout.json").read_text())["actor"] == actor.role]  # fmt: skip
        edit, reward = plan[phase][len(done)]
        infra = reward == INFRA
        fx.write_rollout(base, n, edit, trace_id=self.trace_of(candidate), actor=actor.role,
                         reward=0.0 if infra else reward, record=record, valid=not infra)  # fmt: skip
        body = json.loads((base / str(n) / "rollout.json").read_text())
        body |= {"success": bool(not infra and body["eligible"] and reward == 1.0), "checkpoint": actor.checkpoint}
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
    def __init__(self, answer=judge_answer, kill_after: int | None = None):
        super().__init__(answer, "glm-judge")
        self.kill_after = kill_after

    def complete(self, messages):
        if self.kill_after is not None and len(self.requests) >= self.kill_after:
            raise Killed
        return super().complete(messages)


class CutOffJudge(JudgeChat):
    """Spends its whole budget reasoning on one task's requests and answers no content, as GLM did in P4's desktop run."""

    def complete(self, messages):
        completion = super().complete(messages)
        if not self.requests[-1]["body"]["request"].startswith("Show the notes as a list and hide"):
            return completion
        body = {"choices": [{"message": {"content": "", "reasoning_content": "Let me analyze"}, "finish_reason": "length"}]}
        return Completion(text="", prompt_tokens=759, completion_tokens=16384, raw=json.dumps(body), status=200)


def make(
    out: Path,
    traces: list[str],
    plans: dict,
    *,
    author_kill=False,
    judge_kill=False,
    kill_at=None,
    replies=None,
    judge=None,
    **setup,
):
    explorer = FakeExplorer(out, traces)
    author = Generator(AuthorClient(explorer, author_kill, replies), CostLedger(), explorer.log)
    tries = FakeTries(out, plans, kill_at)
    judge = judge or JudgeChat(kill_after=3 if judge_kill else None)
    return pipeline.Pipeline(
        explorer, author, tries, judge, judge_family="glm", author_family="qwen", mobilegym_root=ROOT, **setup,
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
    assert [t.label for t in p.planner.state.tries] == ["trainable", None, None, None]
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
    s4 = next(e for e in first if e["event"] == "s4")
    assert [r["valid"] for r in s4["attempts"]] == [False, True, True, True, True]
    s5 = next(e for e in first if e["event"] == "s5")
    negative = next(x for x in s5["held_out"]["states"] if x["kind"] == "negative")
    home = tmp_path / "candidates" / cid(rows[0]["try_id"])
    assert Bundle.load(home / negative["end"]).meta["probe"] == negative["id"].removeprefix("negative:")


def test_a_judge_reply_cut_off_before_any_json_drops_that_candidate_alone_and_the_run_goes_on(tmp_path):
    plans = plan_of(notes__list_view_and_count=ONE_WIN, notes__todo_done=ADMITTED)
    p = make(tmp_path, ["notes.list_view_and_count", "notes.todo_done"], plans, judge=CutOffJudge())

    rows = go(p, 2)

    assert [(r["stage"], r["reason"]) for r in rows] == [("s5", "s5:judge_unparsed"), ("emitted", None)]
    home = tmp_path / "candidates" / cid(rows[0]["try_id"])
    unparsed = json.loads((home / "s5.json").read_text())["unparsed"]
    assert (unparsed["stage"], unparsed["at"], unparsed["finish_reason"]) == ("judge", "explorer", "length")
    assert "finish_reason length" in json.loads((home / "result.json").read_text())["detail"]
    assert [t.reason for t in p.planner.state.tries] == ["s5:judge_unparsed", None]


def test_a_run_from_before_the_planner_kept_labels_gets_them_on_resume(tmp_path):
    plans = plan_of(notes__todo_done=ADMITTED)
    go(make(tmp_path, ["notes.todo_done"], plans), 1)
    state = json.loads((tmp_path / "planner.json").read_text())
    del state["tries"][0]["label"]
    (tmp_path / "planner.json").write_text(json.dumps(state))

    again = make(tmp_path, [], plans)
    go(again, 0)

    assert again.planner.state.tries[0].label == "trainable"
    assert pipeline.report(tmp_path)["planner"]["labels_by_cell"] == {
        NOTES.id: {"trainable": 1, "reserve": 0, "easy": 0}}  # fmt: skip


def test_a_settings_change_in_an_edit_cell_adds_the_settings_operation_though_s5_holds_it(tmp_path):
    p = make(tmp_path, ["notes.list_view"], plan_of(notes__list_view=UNSOLVED))

    (row,) = go(p, 1)

    assert row["reason"] == "s5:held"
    assert "mobilegym/notes/notes/settings" in {c.id for c in p.planner.cells()}


def test_a_sole_positive_that_needs_confirming_gets_a_fresh_rollout_on_the_final_verifier(tmp_path):
    sole = {"policy": [(fx.edited(settings={"notesViewMode": "list"}), 0.0), (fx.wrong_record, 0.0),
                       (fx.untouched, 0.0), (fx.wrong_record, 0.0)], "solver": [(fx.untouched, 0.0)] * 2,
            "confirm": [(SUCCESS, 1.0)]}  # S4 scores the sole win 0 before the incidental step  # fmt: skip
    p = make(tmp_path, ["notes.todo_done"], plan_of(notes__todo_done=sole))
    p.judge = JudgeChat(fx.todo_judge(tolerate=(fx.VIEW_MODE,)))

    (row,) = go(p, 1)

    assert (row["stage"], row["label"]) == ("emitted", "trainable")
    home = tmp_path / "candidates" / cid(row["try_id"])
    attempts = set(json.loads((home / pipeline.S4_ATTEMPTS).read_text())["rollouts"])
    assert sorted({p.name for p in (home / "rollouts").iterdir()} - attempts) == ["6"]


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
    assert again.tries.episodes == (5 if where != "s5" else 0)
    s4 = next(json.loads(line) for line in (tmp_path / "log" / f"{cid(t.id)}.jsonl").open() if '"s4"' in line)
    attempts, interrupted = ([int(r["rollout_id"]) for r in s4[k]] for k in ("attempts", "interrupted"))
    assert len(attempts) == 5 and bool(interrupted) == (where == "s4")
    assert min(attempts) > max(interrupted, default=-1)  # a rerun numbers after the killed run's rollouts
    assert len(records.load_cua_synth([tmp_path / "emit" / "train.jsonl"])) == 1
    judged = [c for c in read_calls(home / pipeline.S5_CALLS) if c.stage == "judge"]
    assert pipeline.report(tmp_path)["cost"]["calls"]["judge"] == len(judged) > (3 if where == "s5" else 0)


@pytest.mark.parametrize("booking", ["accept", "fail"])
def test_a_run_killed_right_after_the_planner_booked_a_try_writes_its_row_and_log_on_restart(tmp_path, booking):
    plans = plan_of(notes__todo_done=ADMITTED)
    killed = make(tmp_path, ["notes.todo_done", "notes.todo_done"], plans)
    original = getattr(killed.planner, booking)

    def book_then_die(*args, **kwargs):
        original(*args, **kwargs)
        raise Killed

    setattr(killed.planner, booking, book_then_die)
    with pytest.raises(Killed):
        go(killed, 2)
    t = killed.planner.state.tries[0 if booking == "accept" else 1]
    assert not (tmp_path / "tries" / _slug(t.id) / "funnel.json").exists()

    go(make(tmp_path, [], plans), 0)

    row = json.loads((tmp_path / "tries" / _slug(t.id) / "funnel.json").read_text())
    want = ("emitted", None) if booking == "accept" else ("dedup", "dedup:duplicate")
    assert (row["stage"], row["reason"]) == want
    events = [json.loads(line)["event"] for line in (tmp_path / "log" / f"{cid(t.id)}.jsonl").open()]
    assert events[0] == "try" and events[-2:] == ["result", "cost"]


def killed_in_s5(tmp_path, plans):
    with pytest.raises(Killed):
        go(make(tmp_path, ["notes.todo_done"], plans, judge_kill=True), 1)
    return tmp_path / "candidates" / cid(make(tmp_path, [], plans).planner.state.tries[0].id)


def saved_by_an_earlier_key_version(out: Path, home: Path, *, key: bool = True) -> None:
    """The key as #286's driver saved it: no version, and other hashes for the same task, in its result and the
    planner too; ``key=False`` leaves the candidate's key migrated, as a migration stopped before the planner."""
    state = json.loads((home / "pipeline.json").read_text())
    old = {k: v for k, v in state["key"].items() if k != "version"} | {"signature": "sha256:" + "a" * 64,
                                                                        "instance": "sha256:" + "b" * 64}  # fmt: skip
    if key:
        (home / "pipeline.json").write_text(json.dumps({**state, "key": old}))
    if (home / "result.json").exists():
        result = json.loads((home / "result.json").read_text())
        (home / "result.json").write_text(json.dumps({**result, "signature": old["signature"]}))
    planner = json.loads((out / "planner.json").read_text())
    for t in planner["tries"]:
        if t["signature"] == state["key"]["signature"]:
            t["signature"] = old["signature"]
    (out / "planner.json").write_text(json.dumps(planner))


def current_signature(home: Path) -> str:
    return json.loads((home / "pipeline.json").read_text())["key"]["signature"]


def test_a_run_an_earlier_key_version_saved_resumes_its_pending_task_and_still_catches_duplicates(tmp_path):
    plans = plan_of(notes__todo_done=ADMITTED)
    with pytest.raises(Killed):
        go(make(tmp_path, ["notes.todo_done"], plans, kill_at=3), 1)
    home = tmp_path / "candidates" / cid(make(tmp_path, [], plans).planner.state.tries[0].id)
    saved_by_an_earlier_key_version(tmp_path, home)

    (row,) = go(make(tmp_path, [], plans), 0)
    assert (row["stage"], row["label"]) == ("emitted", "trainable")

    saved_by_an_earlier_key_version(tmp_path, home)
    again = make(tmp_path, ["notes.todo_done"], plans)
    rows = go(again, 1)

    assert (rows[-1]["stage"], rows[-1]["reason"]) == ("dedup", "dedup:duplicate")
    assert again.planner.state.tries[0].signature == current_signature(home) != "sha256:" + "a" * 64
    assert [r.id for r in records.load_cua_synth([tmp_path / "emit" / "train.jsonl"])] == [row["id"]]


def test_a_key_migration_stopped_before_the_planner_is_finished_on_the_next_open(tmp_path):
    plans = plan_of(notes__todo_done=ADMITTED)
    go(make(tmp_path, ["notes.todo_done"], plans), 1)
    home = tmp_path / "candidates" / cid(make(tmp_path, [], plans).planner.state.tries[0].id)
    saved_by_an_earlier_key_version(tmp_path, home, key=False)

    again = make(tmp_path, [], plans)

    assert again.planner.state.tries[0].signature == current_signature(home) != "sha256:" + "a" * 64


def test_a_result_an_earlier_key_version_wrote_before_the_planner_booked_it_is_booked_on_the_current_key(tmp_path):
    plans = plan_of(notes__todo_done=ADMITTED)
    killed = make(tmp_path, ["notes.todo_done"], plans)

    def die(*args, **kwargs):
        raise Killed

    killed.planner.accept = die
    with pytest.raises(Killed):
        go(killed, 1)
    home = tmp_path / "candidates" / cid(killed.planner.state.tries[0].id)
    assert killed.planner.state.tries[0].status == "pending" and (home / "result.json").exists()
    saved_by_an_earlier_key_version(tmp_path, home)

    again = make(tmp_path, [], plans)
    go(again, 0)

    assert again.planner.state.tries[0].status == "accepted"
    assert again.planner.state.tries[0].signature == current_signature(home) != "sha256:" + "a" * 64


def test_a_half_written_s4_summary_reruns_s4(tmp_path):
    plans = plan_of(notes__todo_done=ADMITTED)
    home = killed_in_s5(tmp_path, plans)
    (home / "s4.json").write_bytes('{"schema": "cua_synth.v2.s4/1", "label": "明'.encode()[:-1])  # cut mid-character
    (home / "candidate.json").write_text('{"schema": "cua_synth.v2.cand')  # S4 rewrites it in place

    again = make(tmp_path, [], plans)
    (row,) = go(again, 0)

    assert row["stage"] == "emitted" and again.tries.episodes == 5
    assert (home / "s4.json.aside-0").exists()


def test_a_half_written_extra_rollout_keeps_its_number_and_the_next_extra_takes_a_new_one(tmp_path):
    sole = {"policy": [(fx.edited(settings={"notesViewMode": "list"}), 0.0), (fx.wrong_record, 0.0),
                       (fx.untouched, 0.0), (fx.wrong_record, 0.0)], "solver": [(fx.untouched, 0.0)] * 2,
            "confirm": [(SUCCESS, 1.0)]}  # fmt: skip
    plans = plan_of(notes__todo_done=sole)
    killed = make(tmp_path, ["notes.todo_done"], plans, kill_at=7)  # the confirming episode
    killed.judge = JudgeChat(fx.todo_judge(tolerate=(fx.VIEW_MODE,)))
    with pytest.raises(Killed):
        go(killed, 1)
    home = tmp_path / "candidates" / cid(killed.planner.state.tries[0].id)
    (home / "rollouts" / "6").mkdir()  # the confirming episode the kill cut off mid-write
    (home / "rollouts" / "6" / "rollout.json").write_text('{"schema"')

    again = make(tmp_path, [], plans)
    again.judge = JudgeChat(fx.todo_judge(tolerate=(fx.VIEW_MODE,)))
    (row,) = go(again, 0)

    assert (row["stage"], row["label"]) == ("emitted", "trainable")
    assert (home / "rollouts" / "6" / "rollout.json.torn").exists() and (
        home / "rollouts" / "7" / "rollout.json"
    ).exists()
    s5 = next(json.loads(line) for line in (tmp_path / "log" / f"{cid(row['try_id'])}.jsonl").open() if '"s5"' in line)
    assert ([r["rollout_id"] for r in s5["extra"]], s5["incomplete_extra"]) == (["7"], ["6"])


def test_a_half_written_funnel_row_or_call_log_line_is_mended_on_restart(tmp_path):
    plans = plan_of(notes__todo_done=ADMITTED)
    go(make(tmp_path, ["notes.todo_done", "notes.todo_done"], plans), 2)
    dup = make(tmp_path, [], plans).planner.state.tries[1]
    (tmp_path / "tries" / _slug(dup.id) / "funnel.json").write_text('{"try_id": "mob')
    with (tmp_path / "calls.jsonl").open("a") as log:
        log.write('{"call_id": "half')

    go(make(tmp_path, [], plans), 0)

    row = json.loads((tmp_path / "tries" / _slug(dup.id) / "funnel.json").read_text())
    assert (row["stage"], row["reason"]) == ("dedup", "dedup:duplicate")
    assert (tmp_path / "calls.jsonl.torn").read_text() == '{"call_id": "half\n'
    assert pipeline.report(tmp_path)["cost"]["calls"]["author"] == 2


def test_mending_a_call_log_on_restart_never_rewrites_its_whole_lines(tmp_path, monkeypatch):
    plans = plan_of(notes__todo_done=ADMITTED)
    go(make(tmp_path, ["notes.todo_done"], plans), 1)
    whole = (tmp_path / "calls.jsonl").read_bytes()
    with (tmp_path / "calls.jsonl").open("ab") as log:
        log.write(b'{"call_id": "half')
    write_bytes = Path.write_bytes

    def killed_mid_rewrite(path, data):
        if not path.name.endswith(".jsonl"):
            return write_bytes(path, data)
        path.open("wb").close()
        raise Killed

    monkeypatch.setattr(Path, "write_bytes", killed_mid_rewrite)
    go(make(tmp_path, [], plans), 0)

    assert (tmp_path / "calls.jsonl").read_bytes() == whole


def test_a_half_written_mask_cache_is_set_aside_on_restart_so_s1_relearns_it(tmp_path):
    plans = plan_of(notes__todo_done=ADMITTED)
    go(make(tmp_path, ["notes.todo_done"], plans), 1)
    again, masks = make(tmp_path, [], plans), explore.MaskStore(tmp_path, SandboxSpec())
    masks.path("notes").write_text('{"family": "mob')
    (masks.dir / "notes.stock.json").write_text(json.dumps({"app": {}, "os": {}, "frame": {}}))
    (masks.dir / "setup_s.json").write_text('{"notes": 4')
    assert pipeline.report(tmp_path)["stages"]  # a report on the killed run, before any restart

    go(again, 0)

    assert not masks.path("notes").exists() and masks.path("notes").with_name("notes.json.torn").exists()
    assert masks.setup_s() == {} and pipeline.report(tmp_path)["stages"]


def test_an_explorer_drop_cut_off_before_its_row_keeps_the_planners_try_in_its_log(tmp_path):
    p = make(tmp_path, [], {})
    t, _ = p.planner.next_try()
    p.planner.fail(t.id, "empty")  # the explorer books its drop, then the run dies before explore.json

    go(make(tmp_path, [], {}), 0)

    row = json.loads((tmp_path / "tries" / _slug(t.id) / "funnel.json").read_text())
    assert (row["stage"], row["reason"], row["not_run"]) == ("explore", "empty", None)
    (event, *_) = [json.loads(line) for line in (tmp_path / "log" / f"{cid(t.id)}.jsonl").open()]
    assert (event["event"], event["seed"], event["inventory_version"]) == ("try", t.seed, t.inventory_version)


def test_a_known_operation_missing_from_the_inventory_is_added_from_the_spec(tmp_path):
    p = make(tmp_path, ["notes.create"], plan_of(notes__create=UNSOLVED))

    (row,) = go(p, 1)

    assert row["stage"] == "s5"  # lost after the static rules, yet what it reached is recorded
    assert "mobilegym/notes/notes/create" in {c.id for c in p.planner.cells()}


def test_a_replayed_s5_pass_leaves_no_held_out_evidence_of_the_pass_before(tmp_path):
    sole = {"policy": [(fx.edited(settings={"notesViewMode": "list"}), 0.0), (fx.wrong_record, 0.0),
                       (fx.untouched, 0.0), (fx.wrong_record, 0.0)], "solver": [(fx.untouched, 0.0)] * 2,
            "confirm": [(SUCCESS, 1.0)]}  # fmt: skip
    plans = plan_of(notes__todo_done=sole)
    killed = make(tmp_path, ["notes.todo_done"], plans, kill_at=7)  # the confirming episode, after S5's first pass
    killed.judge = JudgeChat(fx.todo_judge(tolerate=(fx.VIEW_MODE,)))
    with pytest.raises(Killed):
        go(killed, 1)
    home = tmp_path / "candidates" / cid(killed.planner.state.tries[0].id)
    assert json.loads((home / "held_out" / "held_out.json").read_text())["held_out"]["negative"]

    again = make(tmp_path, [], plans)
    again.judge = JudgeChat(lambda body, images: {"verdict": "cant_tell", "reason": "?", "instruction": "ambiguous"})
    (row,) = go(again, 0)

    assert row["reason"] == "s5:dropped"
    assert json.loads((home / "held_out" / "held_out.json").read_text()) == {"held_out": None, "states": []}


def test_a_task_s5_finds_unsolved_by_the_policy_asks_the_solver_on_the_final_verifier(tmp_path):
    reply = cases.CASES["notes.todo_done"][1].model_dump(by_alias=True)
    reply["entries"].append({"class": "incidental", "path": fx.WORD_COUNT})
    forbid = {"entries": [*reply["entries"][:-1], {"class": "forbidden", "path": fx.WORD_COUNT}], "reason": "fixture"}
    plan = {"policy": [(fx.edited(settings={"showWordCount": False}), 1.0), (fx.wrong_record, 0.0),
                       (fx.untouched, 0.0), (fx.wrong_record, 0.0)],
            "extra_solver": [(fx.untouched, 0.0), (None, 1.0)]}  # fmt: skip
    p = make(tmp_path, ["notes.todo_done"], plan_of(notes__todo_done=plan),
             replies={"notes.todo_done": json.dumps(reply, ensure_ascii=False)})  # fmt: skip
    p.judge = JudgeChat(lambda body, images: forbid if "disagreements" in body else fx.todo_judge()(body, images))

    (row,) = go(p, 1)

    assert (row["stage"], row["label"]) == ("emitted", "reserve")
    home = tmp_path / "candidates" / cid(row["try_id"])
    attempts = set(json.loads((home / pipeline.S4_ATTEMPTS).read_text())["rollouts"])
    extra = [json.loads((home / "rollouts" / n / "rollout.json").read_text())
             for n in sorted({p.name for p in (home / "rollouts").iterdir()} - attempts)]  # fmt: skip
    assert [r["actor"] for r in extra] == ["solver", "solver"]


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


def test_s5_reads_a_desktop_candidates_masks_from_the_template(tmp_path):
    trace_dir = FIXTURES / "gedit-append-save"
    trace = Trace.load(trace_dir)
    spec = Spec.model_validate({"app": "text_editor", "instruction": 'Add "milk" and save it.', "entries": [
        {"class": "required", "source": "files", "path": '["/home/user/Documents/list.txt"]', "entity": "member",
         "value": {"target": "milk"}}], "literals": [{"text": "milk", "entry": 0}]})  # fmt: skip
    cand = Candidate.from_authored("desk", spec, compile_spec(spec, trace.start, trace.last), trace_dir)

    assert make(tmp_path, [], {}).masks_of(cand) == desktop_spec.masks()


def desktop_rollout(folder: Path, n: int, actor: str, record: dict) -> None:
    """``rollouts/<n>``: the recorded gedit episode, run on ``record``."""
    shutil.copytree(FIXTURES / "gedit-append-save", folder / str(n) / "trace")
    meta = json.loads((folder / str(n) / "trace" / "trace.json").read_text())
    (folder / str(n) / "trace" / "trace.json").write_text(json.dumps({**meta, "record": record}))
    (folder / str(n) / "rollout.json").write_text(json.dumps({
        "schema": ROLLOUT_SCHEMA, "rollout_id": str(n), "actor": actor, "valid": True, "exit_status": "done",
        "reward": 1.0, "eligible": True}))  # fmt: skip


class PendingS5:
    """S5 at its seam: pending on its first pass, needing a confirming and two solver episodes."""

    resumed: dict = {}

    def __init__(self, spec, explorer, rollouts, *args, **kw):
        self.spec, self.held, self.log = spec, [], {}
        self.record = json.loads((Path(explorer) / "trace.json").read_text())["record"]

    async def run(self):
        return admit.Outcome("pending", needs=("confirm", "solver"), spec=self.spec)

    async def resume(self, *, confirm, solver):
        PendingS5.resumed = {"confirm": [r.actor for r in confirm], "solver": [r.actor for r in solver]}
        return admit.Outcome("held", "fixture")


def test_a_pending_desktop_candidate_gets_its_extra_episodes_on_the_desktop_verifier(tmp_path, monkeypatch):
    spec = Spec.model_validate({"app": "text_editor", "instruction": 'Add "milk" and save it.', "entries": [
        {"class": "required", "source": "files", "path": '["/home/user/Documents/list.txt"]', "entity": "member",
         "value": {"target": "milk"}}], "literals": [{"text": "milk", "entry": 0}]})  # fmt: skip
    explorer = tmp_path / "explorer"
    shutil.copytree(FIXTURES / "gedit-append-save", explorer)
    trace = Trace.load(explorer)
    cand = Candidate.from_authored("desk", spec, compile_spec(spec, trace.start, trace.last), explorer)
    meta = json.loads((explorer / "trace.json").read_text())
    (explorer / "trace.json").write_text(json.dumps({**meta, "record": cand.record.model_dump(mode="json")}))
    (tmp_path / "run").mkdir()
    p = make(tmp_path / "run", [], {})
    chome = p.candidate_home("desk")
    for n in range(4):
        desktop_rollout(chome / "rollouts", n, "policy", cand.record.model_dump(mode="json"))
    (chome / "s4.json").write_text(json.dumps({"policy": {"rollouts": [0, 1, 2, 3]}}))
    (chome / pipeline.S4_ATTEMPTS).write_text(json.dumps({"before": [], "rollouts": ["0", "1", "2", "3"]}))

    async def rollouts(final, role, count):
        for n in range(len(list((chome / "rollouts").iterdir())), len(list((chome / "rollouts").iterdir())) + count):
            desktop_rollout(chome / "rollouts", n, role, final.record.model_dump(mode="json"))

    monkeypatch.setattr(admit, "S5", PendingS5)
    monkeypatch.setattr(p.tries, "rollouts", rollouts)
    asyncio.run(p.s5("desk", cand))

    assert PendingS5.resumed == {"confirm": ["policy"], "solver": ["solver", "solver"]}


def test_s5_judges_with_the_frozen_prompt_and_frame_set(tmp_path):
    from examples.experimental.cua_synth.v2 import judge as judge_mod

    p = make(tmp_path, ["notes.todo_done"], plan_of(notes__todo_done=ADMITTED), judge_prompt="v2", frame_set="context")

    go(p, 1)

    systems = {r["messages"][0]["content"] for r in p.judge.requests if "verdict" in json.dumps(r["messages"])}
    assert systems == {judge_mod.SYSTEM + judge_mod.RULES}


def run_args(out, *extra):
    return ["run", str(out), "--base-url", "http://x", "--policy-url", "http://p", "--policy-checkpoint", "p",
            "--solver-url", "http://s", "--solver-checkpoint", "s", "--judge-url", "http://j", "--judge-family", "glm",
            "--author-family", "qwen", *extra]  # fmt: skip


def frozen_judge_file(tmp_path):
    from examples.experimental.cua_synth.v2 import calibrate

    path = tmp_path / "frozen.json"
    calibrate.freeze(path, "default", "http://j/v1", "none", [], 16384, calibrate.Setup("v2", "context"))
    return path


@pytest.mark.parametrize(
    "flag", [["--judge-temperature", "0.8"], ["--judge-max-tokens", "2048"], ["--judge-model", "m"]]
)
def test_a_frozen_judge_refuses_any_other_sampling_or_budget_or_model(tmp_path, flag):
    with pytest.raises(SystemExit):
        pipeline.main(run_args(tmp_path / "out", "--judge-frozen", str(frozen_judge_file(tmp_path)), *flag))
    assert not (tmp_path / "out").exists()


def test_a_run_is_never_resumed_under_another_judge(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    setup = {"prompt": "v1", "frame_set": "key", "model": "default", "max_tokens": 2048, "temperature": 0.0,
             "digest": pipeline.prompt_digest()}  # fmt: skip
    (out / "pipeline.json").write_text(json.dumps({"judge": setup}))

    with pytest.raises(SystemExit):
        pipeline.main(run_args(out, "--judge-frozen", str(frozen_judge_file(tmp_path))))
    assert json.loads((out / "pipeline.json").read_text()) == {"judge": setup}
    assert pipeline.resumed_judge(out, {**setup, "base_url": "http://elsewhere"}) is None
    assert pipeline.resumed_judge(tmp_path / "new", setup) is None


def test_a_run_resumed_under_another_compound_share_is_refused_before_its_metadata_is_rewritten(tmp_path):
    from examples.experimental.cua_synth.v2.planner import PlannerError

    out = tmp_path / "out"
    out.mkdir()
    explore.open_planner(out, run_seed="pipeline", compound_share=0.5)

    with pytest.raises(PlannerError, match="compound_share"):
        pipeline.main(run_args(out, "--run-seed", "pipeline", "--compound-share", "0.25"))
    assert not (out / "pipeline.json").exists()


def test_a_bad_gpus_argument_is_refused_before_any_planner_state_is_written(tmp_path):
    with pytest.raises(ValueError, match="--gpus"):
        pipeline.main(run_args(tmp_path / "out", "--gpus", "bad"))
    assert not (tmp_path / "out" / "planner.json").exists()
