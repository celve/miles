"""The §7 smoke's offline half: its export loads the same rows by every import path, the launcher's own command
included, a pending row is refused by id, the scripted stand-in speaks the chat endpoint `agent.run` calls, and its
scripts fit the families' turn caps."""

import contextlib
import gzip
import json
import os
import subprocess
import sys

import httpx
import pytest
from examples.experimental.browser_page.episode import _chat
from examples.experimental.cua_synth.record import Verdict
from examples.experimental.cua_synth.v2 import smoke
from examples.experimental.cua_synth.v2.bundle import Bundle, Episode, TraceWriter
from examples.experimental.pillar1 import agent, records
from examples.experimental.pillar1.actions import FormatError, parse
from examples.experimental.pillar1.run_pillar1_qwen3_8_27b import SOURCES
from examples.experimental.pillar1.x11 import TURN_CAPS
from tests.fast.examples.experimental.pillar1.test_launcher import _launch

from miles.rollout.agentic.errors import InfraAbort


def test_the_admitted_rows_load_and_the_pending_one_is_refused_by_id(tmp_path):
    loaded = smoke.load(smoke.export(tmp_path), tmp_path)
    assert [c["check"] for c in loaded.checks if not c["ok"]] == []
    for case in smoke.CASES.values():
        record = smoke.record_for(case)
        records.materialize(record)
        source, row = loaded.row_for(case)
        assert row == records.prompt_row(record) and source == ("agent_cli" if case.record == "main" else "s4")


def test_an_admitted_case_runs_the_row_the_training_path_wrote_not_a_rebuilt_one(monkeypatch, tmp_path):
    written = smoke.write_prompts

    def marked(files, prompts):
        rows = written(files, prompts)
        for row in rows:
            row["metadata"]["reset"]["marker"] = "agent_cli"
        return rows

    monkeypatch.setattr(smoke, "write_prompts", marked)
    loaded = smoke.load(smoke.export(tmp_path), tmp_path)
    for name in ("mobilegym/success", "desktop/success"):
        assert loaded.row_for(smoke.CASES[name])[1]["metadata"]["reset"]["marker"] == "agent_cli"
    assert "marker" not in loaded.row_for(smoke.CASES["mobilegym/pending_in_s4"])[1]["metadata"]["reset"]


async def test_the_smoke_hands_the_agent_its_own_screen_back_even_when_it_fails(monkeypatch, tmp_path):
    opened = agent.open_screen

    def broken(out):
        assert agent.open_screen is smoke.observed_screen
        raise OSError("disk full")

    monkeypatch.setattr(smoke, "export", broken)
    with pytest.raises(OSError):
        await smoke.smoke(tmp_path, ["desktop/no_op"], 1)
    assert agent.open_screen is opened


def test_the_launchers_prepare_command_loads_the_same_rows_as_load_cua_synth(monkeypatch, tmp_path):
    files = smoke.export(tmp_path / "export")
    catalogs = tmp_path / "catalog"
    catalogs.mkdir()
    for source in SOURCES:
        with gzip.open(catalogs / f"{source}.jsonl.gz", "wt"):
            pass
    overrides = {"scalecua_dir": "", "scalecua_data": "", "webharbor_tasks": "", "webharbor_revision": ""}
    recording, _ = _launch(
        monkeypatch,
        tmp_path,
        "prepare",
        model_dir=str(tmp_path / "models"),
        data_dir=str(tmp_path / "data"),
        catalog_dir=str(catalogs),
        cua_synth_catalog=str(files.v2),
        cua_synth_quota=2,
        **overrides,
    )
    (command,) = [c for c in recording.commands if "--write-prompts" in c]
    path = os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"]
    subprocess.run(["bash", "-c", command], env={**os.environ, "PATH": path}, check=True, capture_output=True)
    written = [json.loads(line) for line in (tmp_path / "data/pillar1/train.jsonl").read_text().splitlines()]
    imported = records.load_cua_synth([files.v2], splits=["train"])
    assert [row["metadata"]["id"] for row in written] == [r.id for r in imported] and len(imported) == 2
    assert written == smoke.write_prompts(files, tmp_path / "cli.jsonl")


async def test_the_scripted_policy_answers_in_order_then_refuses_then_fills():
    task = {"role": "user", "content": [{"type": "image_url"}, {"type": "text", "text": "Task: t"}]}
    with smoke.ScriptedPolicy(["Action: wait(seconds=1)", None], filler=smoke.WAIT) as policy:
        async with httpx.AsyncClient(base_url=policy.base_url) as client:
            first = await _chat(client, [{"role": "system", "content": "Task: not this"}, task], {}, first=True)
            refused = await _chat(client, [], {}, first=False)
            filled = await _chat(client, [], {}, first=False)
    assert first["content"] == "Action: wait(seconds=1)" and refused is None and filled["content"] == smoke.WAIT
    assert policy.instruction == "t"


async def test_a_script_that_runs_out_without_a_filler_aborts_the_episode():
    with smoke.ScriptedPolicy([]) as policy:
        async with httpx.AsyncClient(base_url=policy.base_url) as client:
            with pytest.raises(InfraAbort, match="no reply for turn 1"):
                await _chat(client, [], {}, first=True)


@pytest.mark.parametrize("name", sorted(smoke.CASES))
def test_every_scripted_reply_is_one_action_and_fits_its_turn_cap(name):
    case = smoke.CASES[name]
    size = (576, 1280) if case.substrate == "mobilegym" else (1920, 1080)
    for reply in case.replies:
        if reply in (None, smoke.NO_ACTION):
            continue
        parse(reply, screen=size)
    with pytest.raises(FormatError):
        parse(smoke.NO_ACTION, screen=size)
    assert len(case.replies) <= TURN_CAPS[case.substrate]


class _Screen:
    max_turns, session = 20, object()

    def __init__(self, task, family):
        self.instruction, self.family = task.record.instruction, family
        self.size = (576, 1280) if family == "mobilegym" else (1920, 1080)

    async def act(self, action):
        pass

    async def observe(self, action):
        return b"png"

    def end_episode(self, stop_reason, answer):
        pass


def _fake_sandboxes(monkeypatch, verdict, start=None):
    @contextlib.asynccontextmanager
    async def screen(task, spec):
        family = "desktop" if isinstance(task, records.DesktopTask) else "mobilegym"
        if start is not None:
            smoke._START.get().update(start)
        yield _Screen(task, family)

    async def verify(self, record, session, answer=None, *, end=None, gate=None):
        return verdict

    monkeypatch.setattr(agent, "open_screen", screen)
    monkeypatch.setattr(agent.Verifier, "verify", verify)
    monkeypatch.setattr(agent.Verifier, "check", lambda self, record: None)


async def test_a_case_runs_through_agent_run_and_its_mismatches_are_reported(monkeypatch, tmp_path):
    _fake_sandboxes(monkeypatch, Verdict(score=1.0, success=True, details={"reward": 1.0}))
    loaded = smoke.load(smoke.export(tmp_path), tmp_path)
    case = smoke.CASES["mobilegym/invalid_format"]
    outcome = await smoke.run_case(case, loaded)
    assert outcome["ok"], outcome["problems"]
    assert outcome["got"] == {
        "reward": -1.0,
        "state_success": True,
        "eligible": False,
        "exit_status": "format_error",
        "raw": 1.0,
    }
    case = smoke.CASES["mobilegym/partial"]
    outcome = await smoke.run_case(case, loaded)
    assert "reward: expected 0.0, got 1.0" in outcome["problems"]


@pytest.mark.parametrize(
    "start,ok",
    [
        ({"list": "eggs\n", "windows": f"0x1  0 host {smoke.GEDIT_WINDOW}\n"}, True),
        ({"list": "salt\n", "windows": f"0x1  0 host {smoke.GEDIT_WINDOW}\n"}, False),
        ({"list": "eggs\n", "windows": "0x1 -1 host xfce4-panel\n"}, False),
    ],
)
async def test_a_desktop_episode_checks_its_start_state_read_off_the_guest(monkeypatch, tmp_path, start, ok):
    _fake_sandboxes(monkeypatch, Verdict(score=0.0, success=False, details={"raw_score": 0.0}), start=start)
    loaded = smoke.load(smoke.export(tmp_path), tmp_path)
    case = smoke.CASES["desktop/no_op"]
    outcome = await smoke.run_case(case, loaded)
    assert outcome["start"] == start and outcome["ok"] is ok


REPORT = {"reward": 0.5, "is_correct": False, "signals": {"passed": 1.0, "overdue": 1.0}}


def _trace(path, *, steps=2, end="returned", episode=("MAX_STEPS", 2)):
    writer = TraceWriter(path, family="mobilegym", record={"task_id": "t"})
    state = {"state": {"apps": {}, "os": {}}, "route": {}}
    writer.add(Bundle.from_snapshot("mobilegym", "start", state))
    for step in range(1, steps + 1):
        writer.add(Bundle.from_snapshot("mobilegym", "step", {**state, "step": step}))
    if end is not None:
        facts = None if episode is None else {"stop_reason": episode[0], "steps": episode[1], "answer": None}
        writer.add(Bundle.from_snapshot("mobilegym", "end", {**state, "step": steps, "episode": facts}, {"exit": end}))
    return path


def _result(exit_status="max_turns", report=REPORT):
    return {"exit_status": exit_status, "pillar1": {"details": json.dumps(report)}}


@pytest.mark.parametrize(
    "trace,result,aborted,offline,problem",
    [
        ({}, _result(), None, REPORT, None),
        ({"end": None}, _result(), None, REPORT, "no end bundle"),
        ({"episode": None}, _result(), None, None, "end bundle's episode is None"),
        ({"episode": ("COMPLETE", 2)}, _result(), None, REPORT, "not MAX_STEPS after 2 steps"),
        ({"episode": ("MAX_STEPS", 1)}, _result(), None, REPORT, "not MAX_STEPS after 2 steps"),
        ({}, _result(), None, {**REPORT, "reward": 0.0}, "scores differently offline"),
        ({"end": "raised InfraAbort: VerifierError"}, None, "VerifierError: x", None, None),
        ({}, None, "VerifierError: x", None, "does not record the abort"),
    ],
)
async def test_an_episodes_trace_must_end_as_the_episode_did_and_score_offline_as_live(
    monkeypatch, tmp_path, trace, result, aborted, offline, problem
):
    async def verify_trace(saved):
        assert offline is not None, "a trace the checker already failed was scored"
        assert saved.start.kind == "start"
        return offline

    monkeypatch.setattr(smoke, "verify_trace", verify_trace)
    facts, problems = await smoke.check_trace(_trace(tmp_path / "trace", **trace), result, aborted)
    assert [p for p in problems if problem is None or problem not in p] == [] and bool(problems) == bool(problem)
    if problem is None and aborted is None:
        assert facts["end"]["episode"] == {"stop_reason": "MAX_STEPS", "steps": 2, "answer": None}


async def test_a_missing_trace_is_a_problem_not_a_crash(tmp_path):
    facts, problems = await smoke.check_trace(tmp_path / "none", _result(), None)
    assert problems == ["no readable evidence trace"] and "error" in facts


async def test_an_earlier_runs_trace_cannot_pass_for_an_episode_that_captured_nothing(monkeypatch, tmp_path):
    opened = []

    @contextlib.asynccontextmanager
    async def screen(task, spec):
        opened.append(task)
        yield _Screen(task, "mobilegym")

    monkeypatch.setattr(agent, "open_screen", screen)
    loaded = smoke.load(smoke.export(tmp_path), tmp_path)
    _trace(tmp_path / "bundles" / "mobilegym" / "refusal", steps=14, episode=("MAX_STEPS", 14))
    outcome = await smoke.run_case(smoke.CASES["mobilegym/refusal"], loaded, bundles=tmp_path / "bundles")
    assert not outcome["ok"] and "already exists" in outcome["problems"][0] and opened == []


async def test_each_smoke_run_saves_evidence_in_a_new_directory_once_per_case(monkeypatch, tmp_path):
    calls = []

    async def run_case(case, loaded, bundles=None):
        calls.append((case.name, bundles))
        return {"check": f"{case.substrate}/{case.name}", "ok": True}

    monkeypatch.setattr(smoke, "run_case", run_case)
    for _ in range(2):
        await smoke.smoke(tmp_path, ["mobilegym/refusal", "mobilegym/refusal"], 1)
    (first, a), (second, b) = calls
    assert first == second == "refusal" and a != b and a.parent == b.parent == tmp_path / "bundles"


def _desktop_trace(path, saved, *, episode=("MAX_STEPS", 2), stable=True, end="returned", record=None):
    record = record or smoke.desktop_record()
    writer = TraceWriter(path, family="desktop", record=record.model_dump(mode="json"), template=record.template)

    def bundle(kind, text, **extra):
        sources = {"files": {smoke.LIST_PATH: text}, "config": {}, "gsettings": {}, "gate": None}
        return Bundle("desktop", kind, sources, step=0 if kind == "start" else 2, **extra)

    writer.add(bundle("start", "eggs\n"))
    meta = {"settle": {"stable": stable}, "exit": end}
    writer.add(bundle("end", saved, episode=None if episode is None else Episode(*episode, None), meta=meta))
    return path


def _desktop_result(exit_status="max_turns", raw=1.0, success=True, actions=("wait(seconds=1)", "wait(seconds=1)")):
    details = json.dumps({"raw_score": raw})
    return {
        "exit_status": exit_status,
        "pillar1": {"details": details, "state_success": success, "actions": list(actions)},
    }


@pytest.mark.parametrize(
    "trace,result,aborted,problem",
    [
        ({}, _desktop_result(), None, None),
        ({"episode": ("COMPLETE", 2)}, _desktop_result(), None, "not MAX_STEPS after 2 steps"),
        (
            {"episode": ("COMPLETE", 2)},
            _desktop_result("done", actions=("key(keys='a')", "key(keys='b')", "done(answer='')")),
            None,
            None,
        ),
        ({"stable": False}, _desktop_result(), None, "cannot be scored: DesktopSettleTimeout"),
        ({"saved": "eggs\n"}, _desktop_result(), None, "scores differently offline"),
        ({"record": "verifier_error"}, None, "VerifierError: x", "does not record the abort"),
        ({"stable": False, "end": "raised InfraAbort: VerifierError"}, None, "VerifierError: x", "cannot be scored"),
        ({"stable": False, "end": "raised InfraAbort: DesktopSettleTimeout"}, None, "DesktopSettleTimeout: x", None),
        (
            {"end": "raised InfraAbort: VerifierError", "record": "verifier_error"},
            None,
            "VerifierError: x",
            None,
        ),
        ({"end": "raised InfraAbort: VerifierError"}, None, "VerifierError: x", "scores the saved trace offline"),
    ],
)
async def test_a_desktop_trace_must_end_settled_as_the_episode_did_and_score_offline_as_live(
    tmp_path, trace, result, aborted, problem
):
    saved = trace.pop("saved", "eggs\nmilk\nbread\n")
    if trace.get("record") == "verifier_error":
        trace["record"] = smoke.verifier_error(smoke.desktop_record())
    facts, problems = await smoke.check_trace(_desktop_trace(tmp_path / "t", saved, **trace), result, aborted)
    assert [p for p in problems if problem is None or problem not in p] == [] and bool(problems) == bool(problem)
    if problem is None and aborted is None:
        assert facts["offline"] == {"raw_score": 1.0, "success": True}


async def test_every_substrates_case_saves_evidence_in_its_own_directory(monkeypatch, tmp_path):
    seen = []

    @contextlib.asynccontextmanager
    async def screen(task, spec):
        seen.append(smoke._EVIDENCE.get())
        yield _Screen(task, "desktop" if isinstance(task, records.DesktopTask) else "mobilegym")

    monkeypatch.setattr(agent, "open_screen", screen)
    monkeypatch.setattr(agent.Verifier, "verify", lambda *a, **k: _never())
    monkeypatch.setattr(agent.Verifier, "check", lambda self, record: None)
    loaded = smoke.load(smoke.export(tmp_path), tmp_path)
    for name in ("desktop/no_op", "mobilegym/no_op"):
        await smoke.run_case(smoke.CASES[name], loaded, bundles=tmp_path / "bundles")
    assert seen == [tmp_path / "bundles" / "desktop" / "no_op", tmp_path / "bundles" / "mobilegym" / "no_op"]


async def _never():
    raise InfraAbort("VerifierError", "not judged here")
