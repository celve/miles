"""The §7 smoke's offline half: its export loads the same rows by both import paths, a pending row is refused, the
scripted stand-in speaks the chat endpoint `agent.run` calls, and its scripts fit the families' turn caps."""

import contextlib
import json

import httpx
import pytest
from examples.experimental.browser_page.episode import _chat
from examples.experimental.cua_synth.record import Verdict
from examples.experimental.cua_synth.v2 import smoke
from examples.experimental.pillar1 import agent
from examples.experimental.pillar1.actions import FormatError, parse
from examples.experimental.pillar1.records import materialize
from examples.experimental.pillar1.x11 import TURN_CAPS

from miles.rollout.agentic.errors import InfraAbort


def test_both_import_paths_load_the_admitted_rows_and_refuse_the_pending_ones(tmp_path):
    rows, checks = smoke.load(smoke.export(tmp_path), tmp_path)
    assert [c["check"] for c in checks if not c["ok"]] == []
    for record in (smoke.wechat_record(), smoke.desktop_record()):
        materialize(record)
        for row in (rows[record.id], rows[smoke.pending(record).id], rows[smoke.verifier_error(record).id]):
            assert row["prompt"] == record.instruction


async def test_the_scripted_policy_answers_in_order_then_refuses_then_fills():
    with smoke.ScriptedPolicy(["Action: wait(seconds=1)", None], filler=smoke.WAIT) as policy:
        async with httpx.AsyncClient(base_url=policy.base_url) as client:
            first = await _chat(
                client, [{"role": "user", "content": [{"type": "text", "text": "Task: t"}]}], {}, first=True
            )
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
    family, max_turns, size, session = "mobilegym", 20, (576, 1280), object()

    def __init__(self, task):
        self.instruction = task.record.instruction

    async def act(self, action):
        pass

    async def observe(self, action):
        return b"png"


async def test_a_case_runs_through_agent_run_and_its_mismatches_are_reported(monkeypatch, tmp_path):
    @contextlib.asynccontextmanager
    async def screen(task, spec):
        yield _Screen(task)

    async def verify(self, record, session, answer=None, *, end=None):
        return Verdict(score=1.0, success=True, details={"reward": 1.0})

    monkeypatch.setattr(agent, "open_screen", screen)
    monkeypatch.setattr(agent.Verifier, "verify", verify)
    monkeypatch.setattr(agent.Verifier, "check", lambda self, record: None)
    rows, _ = smoke.load(smoke.export(tmp_path), tmp_path)
    case = smoke.CASES["mobilegym/invalid_format"]
    outcome = await smoke.run_case(case, smoke.row_for(case, rows))
    assert outcome["ok"], outcome["problems"]
    assert outcome["got"] == {
        "reward": -1.0,
        "state_success": True,
        "eligible": False,
        "exit_status": "format_error",
        "raw": 1.0,
    }
    case = smoke.CASES["mobilegym/partial"]
    outcome = await smoke.run_case(case, smoke.row_for(case, rows))
    assert not outcome["ok"] and "reward: expected 0.0, got 1.0" in outcome["problems"]
    assert json.dumps(outcome["got"])
