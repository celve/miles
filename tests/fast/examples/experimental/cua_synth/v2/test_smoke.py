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


def _fake_sandboxes(monkeypatch, verdict, start=None):
    @contextlib.asynccontextmanager
    async def screen(task, spec, evidence=None):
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


def _desktop_trace(path, saved, *, stop="MAX_STEPS", stable=True):
    record = smoke.desktop_record()
    writer = TraceWriter(path, family="desktop", record=record.model_dump(mode="json"), template=record.template)

    def bundle(kind, text, **extra):
        sources = {"files": {smoke.LIST_PATH: text}, "config": {}, "gsettings": {}, "gate": None}
        return Bundle("desktop", kind, sources, step=0 if kind == "start" else 9, **extra)

    writer.add(bundle("start", "eggs\n"))
    writer.add(bundle("end", saved, episode=Episode(stop, 9, None), meta={"settle": {"stable": stable}}))
    return record


@pytest.mark.parametrize(
    ("saved", "stop", "stable", "problem"),
    [
        ("eggs\nmilk\nbread\n", "MAX_STEPS", True, None),
        ("eggs\nmilk\nbread\n", "COMPLETE", True, "end bundle stop reason 'COMPLETE' for a max_turns exit"),
        ("eggs\nmilk\nbread\n", "MAX_STEPS", False, "the end bundle was not settled"),
        ("eggs\n", "MAX_STEPS", True, "offline score"),
    ],
)
async def test_a_desktop_early_exit_must_leave_a_settled_end_bundle_scoring_offline_as_live(
    tmp_path, saved, stop, stable, problem
):
    record = _desktop_trace(tmp_path, saved, stop=stop, stable=stable)
    live = smoke.Expect(reward=1.0, state_success=True, eligible=False, exit_status="max_turns", raw=1.0)
    facts, problems = await smoke.bundle_check(tmp_path, live, record)
    assert facts["stop_reason"] == stop
    assert (problems == []) if problem is None else (len(problems) == 1 and problems[0].startswith(problem))


async def test_a_desktop_trace_without_an_end_bundle_fails_the_case(tmp_path):
    record = smoke.desktop_record()
    writer = TraceWriter(tmp_path, family="desktop", record=record.model_dump(mode="json"))
    sources = {"files": {}, "config": {}, "gsettings": {}, "gate": None}
    writer.add(Bundle("desktop", "start", sources, step=0))
    writer.error("end capture after the episode raised InfraAbort: lost")
    live = smoke.Expect(reward=0.0, state_success=False, eligible=False, exit_status="format_error", raw=0.0)
    facts, problems = await smoke.bundle_check(tmp_path, live, record)
    assert problems == ["no end bundle was saved"] and facts["errors"] == [
        "end capture after the episode raised InfraAbort: lost"
    ]


async def test_a_desktop_case_refuses_a_directory_an_earlier_run_left(monkeypatch, tmp_path):
    _fake_sandboxes(monkeypatch, Verdict(score=0.0, success=False, details={"raw_score": 0.0}))
    loaded = smoke.load(smoke.export(tmp_path), tmp_path)
    (tmp_path / "traces" / "desktop" / "no_op").mkdir(parents=True)
    with pytest.raises(FileExistsError, match="earlier trace"):
        await smoke.run_case(smoke.CASES["desktop/no_op"], loaded, tmp_path / "traces")
