"""The verify dispatch per kind against stand-in sandboxes, judges and page clients, and the load-time refusals."""

import contextlib
import dataclasses
import io
import json
import platform
import sys
import types
from types import SimpleNamespace

import pytest
from examples.experimental.browser_page.page_client import PageError
from examples.experimental.cua_synth.adapters.desktop_osworld import GUEST_GUARD
from examples.experimental.pillar1 import desktop
from examples.experimental.pillar1 import records as pr
from examples.experimental.pillar1 import verify as pv
from examples.experimental.pillar1.x11_chrome import session as x11

from miles.rollout.agentic.errors import InfraAbort

from ..cua_synth.test_desktop import _OK, _judge, _swallowing_getter
from .test_records import _hybridcua, _jsonl, _mobilegym, _record, _scalecua, _webharbor_upstream
from .x11_chrome.test_session import MOBILE, PASS, FakeSandbox

STATE_REWARD = "print('checking'); print('REWARD:', 1.0 if state.get('saved') else 0.0)"


class CommandExitException(Exception):
    def __init__(self, exit_code, stdout="", stderr=""):
        self.exit_code, self.stdout, self.stderr = exit_code, stdout, stderr


class TimeoutException(Exception):
    pass


class DesktopSandbox:
    """`state` is the guest; a reward script is Python run with it as `state`; `lose` names a command that never returns."""

    def __init__(self):
        self.state, self.written, self.ran, self.lose = {}, {}, [], None
        self.commands, self.files = SimpleNamespace(run=self._run), SimpleNamespace(write=self._write)

    async def _write(self, path, data):
        self.written[path] = data

    async def _run(self, command, *, user, timeout, envs):
        self.ran.append(command)
        if self.lose and self.lose in command:
            raise ConnectionResetError("stream closed")
        if command == "cat /tmp/cua_synth-reset.log":
            return SimpleNamespace(exit_code=0, stdout='{"ok": true, "index": 0}\n', stderr="")
        if "verify/reward.py" in command:
            out, code = io.StringIO(), 0
            with contextlib.redirect_stdout(out):
                try:
                    exec(self.written["/tmp/cua_synth/verify/reward.py"].decode(), {"state": self.state})
                except Exception:  # noqa: BLE001
                    code = 1
            if code:
                raise CommandExitException(code, out.getvalue(), "Traceback")
            return SimpleNamespace(exit_code=0, stdout=out.getvalue(), stderr="")
        return SimpleNamespace(exit_code=0, stdout="", stderr="")


@pytest.fixture
def desktop_box(monkeypatch):
    e2b = types.ModuleType("e2b")
    e2b.CommandExitException, e2b.TimeoutException = CommandExitException, TimeoutException
    monkeypatch.setitem(sys.modules, "e2b", e2b)
    box = DesktopSandbox()

    @contextlib.asynccontextmanager
    async def open_e2b(spec):
        box.template, box.ttl_s = spec.template, spec.ttl_s
        yield box

    monkeypatch.setattr(desktop, "open_e2b", open_e2b)
    return box


class Bridge:
    vm_ip = "h:1:2:3:4"

    def __init__(self, sandbox):
        self.sandbox = sandbox

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


def _hybrid(tmp_path, source=STATE_REWARD):
    record = _hybridcua(tmp_path)
    return record.model_copy(update={"verify": {**record.verify, "source": source}})


def _osworld_verifier(evaluate, seen=None):
    return pv.Verifier(judge=_judge(evaluate, seen=seen), bridge=Bridge)


def test_every_lang_the_loader_admits_has_a_judge():
    assert set(pv._JUDGES) == set().union(*pr.VERIFY_LANGS.values())


# python-reward


async def test_python_reward_scores_the_guest_state_with_the_tasks_own_script(tmp_path, desktop_box):
    record = _hybrid(tmp_path)
    async with desktop.open_desktop_session(pr.materialize(record)) as session:
        wrong = await pv.Verifier().verify(record, session)
        desktop_box.state["saved"] = True
        right = await pv.Verifier().verify(record, session)
    assert (wrong.score, wrong.success, wrong.error) == (0.0, False, None)
    assert (right.score, right.success) == (1.0, True)
    assert desktop_box.template == "cuagym-desktop" and desktop_box.ran[0] == "sh /tmp/cua_synth/reset.sh"
    assert right.details["reset"] == [{"ok": True, "index": 0}]
    assert "runuser -u user" in desktop_box.ran[-1] and GUEST_GUARD not in desktop_box.ran[-1]


async def test_python_reward_whose_guest_read_is_lost_is_infra_not_a_zero(tmp_path, desktop_box):
    record = _hybrid(tmp_path)
    async with desktop.open_desktop_session(pr.materialize(record)) as session:
        desktop_box.lose = "verify/reward.py"
        with pytest.raises(InfraAbort, match="stream closed"):
            await pv.Verifier().verify(record, session)


async def test_python_reward_that_crashes_is_a_verdict_error(tmp_path, desktop_box):
    record = _hybrid(tmp_path, "print('REWARD: 1.0'); raise SystemError")
    async with desktop.open_desktop_session(pr.materialize(record)) as session:
        verdict = await pv.Verifier().verify(record, session)
    assert verdict.error.startswith("reward script exited 1") and not verdict.success


async def test_an_untrusted_reward_script_runs_under_the_guard(tmp_path, desktop_box):
    record = _hybrid(tmp_path)
    task = dataclasses.replace(pr.materialize(record), trusted=False)
    async with desktop.open_desktop_session(task) as session:
        await pv.Verifier().verify(record, session)
    assert desktop_box.ran[-1].startswith(f"sh {GUEST_GUARD} timeout 120 python3")
    assert desktop_box.written[GUEST_GUARD].startswith(b"#!/bin/sh")


async def test_a_reset_that_fails_or_never_answers_is_infra(tmp_path, desktop_box):
    desktop_box.lose = "reset.sh"
    with pytest.raises(InfraAbort, match="DesktopCommandFailed|stream closed"):
        async with desktop.open_desktop_session(pr.materialize(_hybrid(tmp_path))):
            pass


# osworld-evaluator


async def test_osworld_scores_through_the_bridge_with_the_guest_arch(tmp_path, desktop_box):
    record = _scalecua(tmp_path)
    seen = []
    verifier = _osworld_verifier(lambda: 1.0 if platform.machine() == "x86_64" else 0.5, seen)
    async with desktop.open_desktop_session(pr.materialize(record)) as session:
        verdict = await verifier.verify(record, session)
    assert (verdict.score, verdict.success) == (1.0, True) and verdict.details["reset"]
    assert seen == [json.loads(record.verify["source"])]


async def test_osworld_wrong_state_is_zero_and_a_lost_read_is_infra(tmp_path, desktop_box, guest):
    import requests

    record = _scalecua(tmp_path)
    async with desktop.open_desktop_session(pr.materialize(record)) as session:
        guest["/missing"] = 404
        assert (await _osworld_verifier(_swallowing_getter("/missing")).verify(record, session)).score == 0.0
        guest["/file"] = requests.exceptions.ConnectionError("reset")
        with pytest.raises(InfraAbort, match="GET /file: ConnectionError"):
            await _osworld_verifier(_swallowing_getter("/file")).verify(record, session)
        guest["/image"] = "truncated"
        with pytest.raises(InfraAbort, match="GET /image: ChunkedEncodingError"):
            await _osworld_verifier(_swallowing_getter("/image")).verify(record, session)


async def test_a_generated_file_metric_over_a_value_getter_is_refused(tmp_path, desktop_box):
    record = _scalecua(tmp_path)
    reads_host_file = {**_OK, "func": "check_csv"}
    record = record.model_copy(update={"verify": {**record.verify, "source": json.dumps(reads_host_file)}})
    task = dataclasses.replace(pr.materialize(record), trusted=False)
    async with desktop.open_desktop_session(task) as session:
        verdict = await _osworld_verifier(lambda: 1.0).verify(record, session)
    assert "pairing:check_csv" in verdict.error and verdict.score == 0.0


# webharbor-upstream


async def test_webharbor_wrong_state_is_zero(tmp_path, sandbox, webharbor):
    record = _webharbor_upstream(tmp_path / "tasks")
    sandbox.logs |= {"reward.json": '{"reward": 0}', "verifier_stdout.txt": '{"pass": false}'}
    async with x11.open_session(webharbor) as session:
        verdict = await pv.Verifier().verify(record, session, None)
    assert (verdict.score, verdict.success, verdict.error) == (0.0, False, None)


class LosesTheReward(FakeSandbox):
    async def _run(self, command, *, user, timeout, envs):
        if command == "cat /logs/verifier/reward.json":
            raise ConnectionResetError("stream closed")
        return await super()._run(command, user=user, timeout=timeout, envs=envs)


async def test_webharbor_lost_read_or_refused_request_is_infra(tmp_path, monkeypatch, sandbox, webharbor):
    record = _webharbor_upstream(tmp_path / "tasks")
    async with x11.open_session(webharbor) as session:
        session.sandbox = LosesTheReward(PASS)
        with pytest.raises(InfraAbort, match="stream closed"):
            await pv.Verifier().verify(record, session, "x")

    async def refuses(answer):
        raise PageError("bad_request", 400, "no session")

    async with x11.open_session(webharbor) as session:
        monkeypatch.setattr(session.client, "finish", refuses)
        with pytest.raises(InfraAbort, match="no session"):
            await pv.Verifier().verify(record, session, "x")


# mobilegym-judge


async def test_mobilegym_wrong_state_is_zero_and_partial_credit_passes_through(sandbox, monkeypatch):
    record = _mobilegym()
    async with x11.open_session(MOBILE) as session:
        assert (await pv.Verifier().verify(record, session, "")).score == 0.4

        async def wrong(task):
            return {"reward": 0.0, "is_correct": False}

        monkeypatch.setattr(session.client, "task_reward", wrong)
        verdict = await pv.Verifier().verify(record, session, None)
    assert (verdict.score, verdict.success, verdict.error) == (0.0, False, None)


@pytest.mark.parametrize(
    "error", [InfraAbort("BrowserPageUnreachable", "reset by peer"), PageError("not_found", 404, "no page")]
)
async def test_mobilegym_lost_read_or_refused_request_is_infra(sandbox, monkeypatch, error):
    async def lost(task):
        raise error

    async with x11.open_session(MOBILE) as session:
        monkeypatch.setattr(session.client, "task_reward", lost)
        with pytest.raises(InfraAbort):
            await pv.Verifier().verify(_mobilegym(), session, None)


# load and dispatch refusals


def test_load_leaves_out_unjudgeable_records_by_name_with_their_reasons(tmp_path):
    wh = _webharbor_upstream(tmp_path / "tasks")
    drugs = [wh.model_copy(update={"id": f"webharbor:drugs-com--{n}", "split": "held_out"}) for n in (0, 4)]
    infeasible = _record(id="scalecua:inf", verify={"lang": "osworld-evaluator", "source": '{"func": "infeasible"}'})
    path = _jsonl(tmp_path / "c.jsonl", [wh, *drugs, infeasible, _hybrid(tmp_path / "h")])
    verifier = pv.Verifier(judge=object())
    assert [r.id for r in verifier.load([path])] == [wh.id, "hybridcua:b1"]
    assert verifier.excluded == {
        "webharbor:drugs-com--0": pv._SHOTS_DIR,
        "webharbor:drugs-com--4": pv._RECORDER,
        "scalecua:inf": pv.INFEASIBLE,
    }
    assert len(pv.UNJUDGEABLE) == 21


async def test_verify_refuses_an_unjudgeable_record_or_the_wrong_session(tmp_path, desktop_box):
    record = _hybrid(tmp_path)
    async with desktop.open_desktop_session(pr.materialize(record)) as session:
        with pytest.raises(pr.RecordError, match="no harness can judge"):
            await pv.Verifier().verify(record.model_copy(update={"id": "webharbor:drugs-com--1"}), session)
        with pytest.raises(pr.RecordError, match="judged on a DesktopSession"):
            await pv.Verifier().verify(_mobilegym(), session)
        with pytest.raises(pr.RecordError, match="session of hybridcua:b1"):
            await pv.Verifier().verify(record.model_copy(update={"id": "hybridcua:other"}), session)


def test_an_unknown_lang_or_a_missing_judge_fails_at_load(tmp_path):
    unknown = _record(verify={"lang": "llm-judge", "source": "{}"})
    with pytest.raises(pr.RecordError, match="llm-judge"):
        pv.Verifier(judge=object()).load([_jsonl(tmp_path / "u.jsonl", [unknown])])
    with pytest.raises(pr.RecordError, match="needs Verifier"):
        pv.Verifier().load([_jsonl(tmp_path / "o.jsonl", [_record()])])
    with pytest.raises(pr.RecordError, match="not JSON"):
        pv.Verifier(judge=object()).load(
            [_jsonl(tmp_path / "j.jsonl", [_record(verify={"lang": "osworld-evaluator", "source": "{"})])]
        )
