import contextlib
import io
import json
import shlex
import sys
import tarfile
import types
from types import SimpleNamespace

import pytest
from examples.experimental.cua_synth.runtime_catalog import RuntimeTaskRecord
from examples.experimental.cua_synth.v2.bundle import Episode, Trace
from examples.experimental.pillar1 import agent
from examples.experimental.pillar1.records import MobileGymTask, WebHarborTask
from examples.experimental.pillar1.x11 import ChromeScreen
from examples.experimental.pillar1.x11_chrome import session as x11
from examples.experimental.pillar1.x11_chrome import templates

from miles.rollout.agentic.errors import InfraAbort

from ..test_records import WEBHARBOR_TEST_SH

PASS = {"reward.json": '{"reward": 1, "checks_passed": 4}', "prepared.json": '{"missing": []}'}
PASS |= {"verifier_stdout.txt": '{"pass": true}', "test-stderr.txt": "verifier_exit=0"}


class CommandExitException(Exception):
    def __init__(self, stderr="", exit_code=1):
        self.stdout, self.stderr, self.exit_code = "", stderr, exit_code


class FakeSandbox:
    """Runs no command: ``logs`` is what ``/logs/verifier`` holds after ``test.sh``, ``fail`` what a command raises."""

    sandbox_id, traffic_access_token = "sb", "token"

    def __init__(self, logs=()):
        self.logs, self.fail = dict(logs), None
        self.ran, self.written = [], {}
        self.commands, self.files = SimpleNamespace(run=self._run), SimpleNamespace(write=self._write)

    def get_host(self, port):
        return f"sandbox:{port}"

    async def _run(self, command, *, user, timeout, envs):
        self.ran.append((user, command, envs))
        if self.fail:
            raise self.fail
        if command.startswith("cat /logs/verifier/"):
            name = command.rpartition("/")[2]
            if name not in self.logs:
                raise CommandExitException("No such file")
            return SimpleNamespace(stdout=self.logs[name], stderr="", exit_code=0)
        return SimpleNamespace(stdout="", stderr="", exit_code=0)

    async def _write(self, path, data, user):
        self.written[path] = data


class FakeClient:
    def __init__(self, *_, **__):
        self.sent = []

    async def wait_healthy(self, timeout_s):
        pass

    async def aclose(self):
        pass

    async def observe(self, name, args):
        self.sent.append((name, args))
        return b"png"

    async def finish(self, answer):
        self.sent.append(("finish", answer))

    async def task_reset(self, task):
        return {"instruction": f"do {task['task_id']}", "max_steps": 30}

    async def task_reward(self, task):
        self.sent.append(("reward", task))
        return {"reward": 0.4, "is_correct": False, "error": None}


@pytest.fixture
def sandbox(monkeypatch):
    e2b = types.ModuleType("e2b")
    e2b.CommandExitException = CommandExitException
    monkeypatch.setitem(sys.modules, "e2b", e2b)
    monkeypatch.setattr(x11, "_Client", FakeClient)
    sandbox = FakeSandbox(PASS)

    @contextlib.asynccontextmanager
    async def open_e2b(spec):
        sandbox.template = spec.template
        yield sandbox

    monkeypatch.setattr(x11, "open_e2b", open_e2b)
    return sandbox


@pytest.fixture
def webharbor(tmp_path):
    task_dir = tmp_path / "shop--0"
    (task_dir / "tests/nested").mkdir(parents=True)
    (task_dir / "task.toml").write_text(
        '[environment]\ndocker_image = "wildawm/webharbor:shop-v1"\n\n[environment.env]\nWH_SITE = "shop"\n'
        'WH_START_URL = "http://localhost:40056/"\n\n[verifier]\ntimeout_sec = 300.0\n\n[verifier.env]\nWH_KEY = "k"\n'
    )
    (task_dir / "tests/test.sh").write_text(TEST_SH)
    (task_dir / "tests/nested/data.json").write_text("{}")
    return WebHarborTask(record=SimpleNamespace(instruction="Find the kettle."), task_dir=task_dir, env_kwargs={})


TEST_SH = WEBHARBOR_TEST_SH + (
    'VERDICT_JSON=$(cd "$SITE_DIR/verify" && PATH="$SHIM_DIR:$PATH" timeout 240 python3 verify.py)\n'
    "VERDICT_JSON=$(cat /tmp/verdict_stdout.txt 2>/dev/null || true)\n"
)
MOBILE = MobileGymTask(record=None, task={"task_id": "notes.CreateNewNote", "task_seed": 7})


async def test_webharbor_is_judged_by_the_tasks_test_sh_as_root(sandbox, webharbor):
    async with x11.open_session(webharbor) as session:
        assert sandbox.template == templates.webharbor_template(webharbor.task_dir).alias
        assert session.instruction == "Find the kettle." and session.display == templates.WEBHARBOR_DISPLAY
        verdict = await session.verify("the red one")
    assert (verdict.score, verdict.success, verdict.error) == (1.0, True, None)
    assert session.client.sent == [("finish", "the red one")]
    user, command, envs = sandbox.ran[0]
    assert user == "root" and command.endswith("bash /tests/test.sh")
    assert envs == {"WH_SITE": "shop", "WH_START_URL": "http://localhost:40056/", "WH_KEY": "k"}
    with tarfile.open(fileobj=io.BytesIO(sandbox.written["/tmp/tests.tgz"])) as tar:
        assert tar.getnames() == ["nested/data.json", "test.sh"]
        assert "prepared.json" in tar.extractfile("test.sh").read().decode()


@pytest.mark.parametrize(
    "logs,score,error",
    [
        ({"reward.json": '{"reward": 0}', "verifier_stdout.txt": '{"pass": false}'}, 0.0, None),
        ({"reward.json": '{"reward": 0}', "verifier_stdout.txt": "Traceback"}, 0.0, "no verdict"),
        ({"reward.json": '{"reward": 0}', "test-stderr.txt": "verifier_exit=124"}, 0.0, "timed out"),
    ],
)
async def test_a_broken_webharbor_verifier_is_not_a_failed_run(sandbox, webharbor, logs, score, error):
    sandbox.logs |= logs
    async with x11.open_session(webharbor) as session:
        verdict = await session.verify("x")
    assert verdict.score == score and not verdict.success
    assert (verdict.error is None) if error is None else (error in verdict.error)


async def test_a_run_webharbor_could_not_prepare_is_infra(sandbox, webharbor):
    sandbox.logs["prepared.json"] = json.dumps({"missing": ["after.db"]})
    async with x11.open_session(webharbor) as session:
        with pytest.raises(InfraAbort, match="after.db"):
            await session.verify("x")


@pytest.mark.parametrize("answer,stop_reason", [("", "COMPLETE"), (None, "MAX_STEPS")])
async def test_mobilegym_judges_the_state_the_counted_actions_left(sandbox, answer, stop_reason):
    async with x11.open_session(MOBILE) as session:
        assert (session.instruction, session.max_steps) == ("do notes.CreateNewNote", 30)
        await session.observe()
        await session.observe("click", x=1, y=2)
        verdict = await session.verify(answer)
    assert (verdict.score, verdict.success) == (0.4, False)
    episode = {"stop_reason": stop_reason, "steps": 1, "answer": answer}
    assert session.client.sent[-1] == ("reward", {**MOBILE.task, "episode": episode})


async def test_input_goes_through_xdotool_as_the_agent_user(sandbox):
    async with x11.open_session(MOBILE) as session:
        await session.type_text("it's 5")
        await session.drag(0, 100, 50, 0)
    (user, typed, _), (_, dragged, _) = sandbox.ran
    assert user == "ubuntu" and shlex.split(typed) == [
        *("DISPLAY=:0", "xdotool", "type", "--delay", "12", "--", "it's 5")
    ]
    moves = dragged.split("mousemove ")[1:]
    assert len(moves) == 11 and moves[0].startswith("0 100 mousedown 1") and moves[-1] == "50 0 mouseup 1"


async def test_text_no_key_holds_is_pasted(sandbox):
    async with x11.open_session(MOBILE) as session:
        await session.type_text("读书笔记")
    copied, pasted = (command for _, command, _ in sandbox.ran)
    assert copied.startswith("printf %s '读书笔记' | DISPLAY=:0 xclip") and pasted.endswith("xdotool key ctrl+v")


async def test_refused_input_is_the_agents_error_and_a_lost_sandbox_is_infra(sandbox):
    async with x11.open_session(MOBILE) as session:
        sandbox.fail = CommandExitException("No such key name 'foo'")
        with pytest.raises(x11.InputError, match="No such key name"):
            await session.xdotool("key", "foo")
        sandbox.fail = TimeoutError()
        with pytest.raises(InfraAbort):
            await session.xdotool("key", "a")


class SnapshotClient(FakeClient):
    """A guest that counts observed actions into the notes app's state and remembers the judged episode."""

    lost = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.step, self.episode = 0, None

    async def observe(self, name, args):
        self.step += name is not None
        return await super().observe(name, args)

    async def task_reward(self, task):
        self.episode = task["episode"]
        return await super().task_reward(task)

    async def snapshot(self, start=False):
        if SnapshotClient.lost:
            raise InfraAbort("BrowserPageUnreachable", "the sandbox is gone")
        step = 0 if start else self.step
        state = {"apps": {"notes": {"n": step}}, "os": {}}
        return {"state": state, "route": {}, "frame": None if start else step, "step": step, "episode": self.episode}


@pytest.fixture
def evidence(sandbox, monkeypatch, tmp_path):
    monkeypatch.setattr(x11, "_Client", SnapshotClient)
    monkeypatch.setattr(SnapshotClient, "lost", False)
    return tmp_path / "trace"


async def test_a_mobilegym_episode_saves_its_start_each_step_and_the_judged_end(evidence):
    async with x11.open_session(MOBILE, evidence=evidence) as session:
        await session.observe()
        await session.observe("click", x=1, y=2)
        await session.observe("type", text="hi")
        await session.verify(None)
    trace = Trace.load(evidence)
    assert [b.sources["apps"]["notes"]["n"] for b in (trace.start, *trace.steps, trace.end)] == [0, 1, 2, 2]
    assert trace.actions == [{"name": "click", "args": {"x": 1, "y": 2}}, {"name": "type", "args": {"text": "hi"}}]
    assert trace.end.episode == Episode("MAX_STEPS", 2) and trace.end.meta["exit"] == "returned"
    assert trace.record == MOBILE.task and trace.template.startswith("mobilegym-x11-")


async def test_an_episode_that_skips_verify_saves_the_end_it_declared(evidence):
    async with x11.open_session(MOBILE, evidence=evidence) as session:
        await session.observe("click", x=1, y=2)
        session.end_episode("FORMAT_ERROR", None)
    assert Trace.load(evidence).end.episode == Episode("FORMAT_ERROR", 1)


async def test_an_episode_that_raises_still_saves_its_end_state(evidence):
    with pytest.raises(RuntimeError, match="model died"):
        async with x11.open_session(MOBILE, evidence=evidence) as session:
            await session.observe("click", x=1, y=2)
            raise RuntimeError("model died")
    end = Trace.load(evidence).end
    assert end.episode is None and end.meta["exit"] == "raised RuntimeError: model died"


async def test_a_lost_sandbox_keeps_the_steps_before_it_and_the_episodes_own_error(evidence):
    with pytest.raises(RuntimeError, match="model died"):
        async with x11.open_session(MOBILE, evidence=evidence) as session:
            await session.observe("click", x=1, y=2)
            SnapshotClient.lost = True
            raise RuntimeError("model died")
    trace = Trace.load(evidence)
    assert trace.end is None and trace.last.step == 1 and "the sandbox is gone" in trace.errors[0]


async def test_evidence_is_captured_only_for_mobilegym(sandbox, tmp_path):
    task = WebHarborTask(record=None, task_dir=tmp_path, env_kwargs={})
    with pytest.raises(ValueError, match="MobileGym"):
        async with x11.open_session(task, evidence=tmp_path / "trace"):
            pass


UPSTREAM_ROW = RuntimeTaskRecord(
    id="mobilegym:notes.CreateNewNote",
    template="mobilegym-f2e917c531",
    instruction="Create a note.",
    reset={"task_id": "notes.CreateNewNote", "task_seed": 7},
    verify={"lang": "mobilegym-judge", "source": '{"task_id": "notes.CreateNewNote"}'},
    split="train",
    family="notes",
)


@pytest.mark.parametrize("last,stop", [("I am finished.", "FORMAT_ERROR"), (None, "MAX_STEPS")])
async def test_an_early_exit_of_the_agents_episode_leaves_a_complete_trace(evidence, last, stop):
    replies = iter(["Action: click(x=1, y=2)", last])

    async def chat(messages, first):
        reply = next(replies)
        return None if reply is None else {"role": "assistant", "content": reply}

    async with x11.open_session(MOBILE, evidence=evidence) as session:
        screen = ChromeScreen(session, family="mobilegym", max_turns=20)
        result = await agent.run_episode(screen, UPSTREAM_ROW, None, chat, coordinates="pixel")
    trace = Trace.load(evidence)
    assert result["exit_status"] in ("format_error", "model_refused") and len(trace.steps) == 1
    assert trace.end.episode == Episode(stop, 1) and trace.end.meta["exit"] == "returned"
