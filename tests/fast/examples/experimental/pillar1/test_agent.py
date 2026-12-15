import contextlib
import json

import httpx
import pytest
from examples.experimental.cua_synth.record import Verdict
from examples.experimental.cua_synth.runtime_catalog import RuntimeTaskRecord
from examples.experimental.cua_synth.v2.smoke import ScriptedPolicy, wechat_record
from examples.experimental.pillar1 import agent
from examples.experimental.pillar1.actions import Click, Key, Type
from examples.experimental.pillar1.records import prompt_row
from examples.experimental.pillar1.x11_chrome.session import InputError

from miles.rollout.agentic.errors import InfraAbort
from miles.utils.args.custom_view import ImmutableNamespace

RECORD = RuntimeTaskRecord(
    id="mobilegym:notes.CreateNewNote",
    template="mobilegym-f2e917c531",
    instruction="Create a note at the catalog seed.",
    reset={"task_id": "notes.CreateNewNote", "task_seed": 3},
    verify={"lang": "mobilegym-judge", "source": '{"task_id": "notes.CreateNewNote"}'},
    split="train",
    family="notes",
)


class FakeScreen:
    def __init__(self, family="mobilegym", max_turns=20, refuse=()):
        self.family, self.max_turns, self.size = family, max_turns, (576, 1280)
        self.instruction, self.session = "Create a note at the drawn seed.", object()
        self.acted, self.observed, self.refuse, self.ended = [], [], refuse, []

    async def act(self, action):
        self.acted.append(action)
        if action in self.refuse:
            raise InputError("xdotool key Bogus: Unknown keysym")

    async def observe(self, action):
        self.observed.append(action)
        return f"png{len(self.observed)}".encode()

    def end_episode(self, stop_reason, answer):
        self.ended.append((stop_reason, answer))


class FakeVerifier:
    def __init__(self, verdict):
        self.verdict, self.calls = verdict, []

    async def verify(self, record, session, answer=None, *, end=None, gate=None):
        self.calls.append((record.id, session, answer))
        self.gates = [*getattr(self, "gates", []), gate]
        return self.verdict


def scripted(*replies):
    requests = []

    async def chat(messages, first):
        requests.append((messages, first))
        reply = replies[len(requests) - 1]
        return None if reply is None else {"role": "assistant", "content": reply}

    return chat, requests


async def episode(*replies, screen=None, verdict=None, coordinates="pixel"):
    screen = screen or FakeScreen()
    verifier = FakeVerifier(verdict or Verdict(score=0.6, success=False))
    chat, requests = scripted(*replies)
    result = await agent.run_episode(screen, RECORD, verifier, chat, coordinates=coordinates)
    return result, screen, verifier, requests


async def test_done_ends_the_episode_and_its_answer_reaches_the_verifier():
    result, screen, verifier, requests = await episode(
        "Action: click(x=100, y=200)", "Action: type(text='读书笔记')", 'Done.\nAction: done(answer="ok")'
    )
    assert result["reward"] == 0.6 and result["exit_status"] == "done"
    assert verifier.calls == [(RECORD.id, screen.session, "ok")]
    assert screen.acted == [Click(100, 200), Type("读书笔记")]
    assert screen.observed == [None, Click(100, 200), Type("读书笔记")]
    assert result["pillar1"]["turns"] == 3 and result["pillar1"]["score"] == 0.6
    assert [first for _, first in requests] == [True, False, False]


async def test_the_task_turn_shows_the_screens_instruction_and_the_system_prompt_its_size():
    _, _, _, requests = await episode("Action: done()")
    ((messages, _),) = requests
    assert "576x1280" in messages[0]["content"] and "at most 20 actions" in messages[0]["content"]
    assert messages[1]["content"][1]["text"] == "Task: Create a note at the drawn seed."


async def test_done_without_an_answer_still_tells_the_verifier_the_agent_finished():
    _, screen, verifier, _ = await episode("Action: done()")
    assert verifier.calls == [(RECORD.id, screen.session, "")]


async def test_a_malformed_reply_scores_minus_one_unjudged():
    result, screen, verifier, _ = await episode("Action: click(x=100, y=200)", "I think I am finished.")
    assert result["reward"] == -1.0 and result["exit_status"] == "format_error"
    assert verifier.calls == [] and screen.acted == [Click(100, 200)]
    assert "exactly one 'Action:' line" in result["pillar1"]["format_error"]


@pytest.mark.parametrize(
    "reply",
    [
        "Action: click(x=1, y=2, button=['left'])",
        "Action: click(x=" + "9" * 310 + ", y=1)",
        "Action: key(keys=' ')",
        "Action: click(1, 2)(3, 4)",
        "Action: type(text=New York) + type(text=Boston)",
        "Action: done(answer=Paris, reason=unconfirmed)",
        "Action: left_click(x=1, y=2, button='right')",
        'Action: type(text="New York", "Boston")',
        'Action: type(text="New York" or "Boston")',
        'Action: type(text="New York") Action: type(text="Boston")',
        'Action: done(answer="Paris") Action: type(text="Boston")',
        """Action: done(answer="The Bears' injury report is "Bears stick with Mitchell Trubisky" (NFL.com).") Action: type(text="Boston")""",
        "Action: click(1, 2) # or click(3, 4)",
        'Action: type(text="He said "hello" today") type(text="Boston")',
    ],
)
async def test_an_action_whose_arguments_do_not_fit_scores_minus_one_before_any_input(reply):
    result, screen, verifier, _ = await episode(reply)
    assert (result["reward"], result["exit_status"]) == (-1.0, "format_error")
    assert screen.acted == [] and verifier.calls == []


async def test_a_number_given_as_text_reaches_the_screen_and_the_verifier_as_written():
    _, screen, verifier, _ = await episode("Action: type(text=517204)", "Action: done(answer=3.50)")
    assert screen.acted == [Type("517204")] and verifier.calls == [(RECORD.id, screen.session, "3.50")]


async def test_the_turn_cap_judges_the_state_without_an_answer():
    result, screen, verifier, _ = await episode(*["Action: wait(seconds=1)"] * 3, screen=FakeScreen(max_turns=3))
    assert result["exit_status"] == "max_turns" and result["pillar1"]["turns"] == 3
    assert verifier.calls == [(RECORD.id, screen.session, None)] and len(screen.observed) == 4


async def test_a_context_refusal_scores_zero_unjudged():
    result, _, verifier, _ = await episode("Action: key(keys='Return')", None)
    assert (result["reward"], result["exit_status"], verifier.calls) == (0.0, "model_refused", [])


@pytest.mark.parametrize(
    "replies,ended",
    [(("I am finished.",), [("FORMAT_ERROR", None)]), (("Action: wait(1)", None), [("MAX_STEPS", None)])]
    + [(("Action: done()",), [])],
)
async def test_an_early_exit_tells_the_screen_how_the_episode_ended(replies, ended):
    _, screen, _, _ = await episode(*replies)
    assert screen.ended == ended


async def test_a_verifier_error_discards_the_sample():
    with pytest.raises(InfraAbort) as e:
        await episode("Action: done()", verdict=Verdict(error="metric crashed"))
    assert e.value.exit_status == "VerifierError"


async def test_refused_input_is_told_to_the_model():
    result, _, _, requests = await episode(
        "Action: key(keys='Bogus')", "Action: done()", screen=FakeScreen(refuse=(Key("Bogus"),))
    )
    assert result["pillar1"]["refused"] == 1
    observation = [m for m in requests[1][0] if m["role"] == "user"][-1]
    assert "refused: xdotool key Bogus" in observation["content"][1]["text"]


async def test_a_request_carries_the_last_two_screenshots():
    _, _, _, requests = await episode(*["Action: wait(1)"] * 4, "Action: done()")
    messages, _ = requests[-1]
    images = [
        p["image_url"]["url"]
        for m in messages
        if isinstance(m["content"], list)
        for p in m["content"]
        if p["type"] == "image_url"
    ]
    assert len(images) == 2
    assert (
        sum(
            1
            for m in messages
            if isinstance(m["content"], list)
            for p in m["content"]
            if p.get("text") == "(earlier screenshot omitted)"
        )
        == 3
    )


@pytest.mark.parametrize(("family", "reward"), [("desktop", 0.0), ("webharbor", 0.6)])
async def test_typed_shell_scores_zero_on_a_desktop_only(family, reward):
    result, _, verifier, _ = await episode(
        "Action: type(text='ls -la /home/user')", "Action: done()", screen=FakeScreen(family=family)
    )
    assert result["reward"] == reward and len(verifier.calls) == 1
    assert result["pillar1"]["gate"] == (agent.GATE if family == "desktop" else None)
    assert result["pillar1"]["score"] == 0.6
    assert verifier.gates == [result["pillar1"]["gate"]]


async def test_terminal_attempts_are_counted_on_a_desktop():
    result, _, _, _ = await episode(
        "Action: key(keys='ctrl+alt+t')",
        "Action: key(keys='alt+F2')",
        "Action: done()",
        screen=FakeScreen(family="desktop"),
    )
    assert result["pillar1"]["terminal_attempts"] == 2 and result["reward"] == 0.6


async def test_grid_points_reach_the_screen_in_pixels():
    _, screen, _, _ = await episode("Action: click(x=500, y=500)", "Action: done()", coordinates="grid1000")
    assert screen.acted == [Click(288, 640)]


async def test_run_drives_the_session_through_the_chat_api(monkeypatch):
    screen = FakeScreen()
    opened = []

    @contextlib.asynccontextmanager
    async def open_screen(task, spec):
        opened.append((task, spec))
        yield screen

    replies = iter(["Action: click(x=10, y=20)", "Action: done(answer='x')"])
    bodies = []

    def answer(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": next(replies)}}]})

    client = httpx.AsyncClient
    monkeypatch.setattr(agent.httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(answer), **kw))
    monkeypatch.setattr(agent, "open_screen", open_screen)
    verifier = FakeVerifier(Verdict(score=1.0, success=True))
    monkeypatch.setattr(agent.Config, "verifier", lambda self, record: verifier)
    monkeypatch.setenv("PILLAR1_MAX_SANDBOXES", "8")
    metadata = {**prompt_row(RECORD)["metadata"], "session_server_id": "s", "max_seq_len": 32768}

    result = await agent.run("http://session", RECORD.instruction, {"max_tokens": 64}, metadata)

    assert result["reward"] == 1.0 and verifier.calls[0][2] == "x"
    ((task, spec),) = opened
    assert task.task["task_seed"] == 3 and spec.max_live == 8
    assert bodies[0]["max_tokens"] == 64 and bodies[0]["model"] == "default"


async def test_metadata_that_is_no_record_is_discarded():
    with pytest.raises(InfraAbort) as e:
        await agent.run("http://session", "x", {}, {"id": "mobilegym:x"})
    assert e.value.exit_status == "Pillar1RecordError"


async def test_reward_func_reads_the_episodes_reward():
    sample = type("S", (), {"metadata": {"reward": -1.0}})()
    assert await agent.reward_func(None, sample) == -1.0
    assert await agent.reward_func(None, [sample, type("S", (), {"metadata": {}})()]) == [-1.0, 0.0]


def test_the_coordinate_space_and_sandbox_cap_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("PILLAR1_COORDINATES", "grid1000")
    assert agent.Config.from_env().coordinates == "grid1000"
    monkeypatch.setenv("PILLAR1_COORDINATES", "normalized")
    with pytest.raises(ValueError):
        agent.Config.from_env()


WEBHARBOR = RuntimeTaskRecord(
    id="webharbor:shop--0",
    template="wildawm/webharbor:shop-v1",
    instruction="Find the kettle.",
    reset={"prepare": "webharbor"},
    verify={"lang": "webharbor-upstream", "module": "verify", "source": ""},
    split="train",
    family="shop",
)


def test_preflight_refuses_webharbor_records_without_their_checkout(tmp_path, monkeypatch):
    prompts = tmp_path / "train.jsonl"
    rows = (RECORD.model_copy(update={"instruction": "Line\u2028separated"}), WEBHARBOR)
    prompts.write_text("".join(json.dumps(prompt_row(r), ensure_ascii=False) + "\n" for r in rows))
    args = ImmutableNamespace(
        prompt_data=str(prompts), custom_generate_function_path=None, rollout_dataset_functions={}
    )
    monkeypatch.setattr(agent, "version", lambda name: "2.30.0")
    with pytest.raises(RuntimeError, match="PILLAR1_WEBHARBOR_TASKS"):
        agent._check_setup(args)
    monkeypatch.setenv("PILLAR1_WEBHARBOR_TASKS", str(tmp_path))
    monkeypatch.setenv("PILLAR1_WEBHARBOR_REVISION", "3b1da40d")
    agent._check_setup(args)


def test_write_prompts_takes_splits_after_or_before_the_catalog(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(
        agent, "write_prompts", lambda out, catalog, *, splits, cua_synth: calls.append((catalog, splits)) or {}
    )
    agent.main(["--write-prompts", "out.jsonl", "--split", "train", "a.jsonl.gz", "b.jsonl.gz"])
    agent.main(["--write-prompts", "out.jsonl", "a.jsonl.gz", "--split", "train", "--split", "held_out"])
    agent.main(["--write-prompts", "out.jsonl", "a.jsonl.gz"])
    assert [(len(c), s) for c, s in calls] == [(2, ["train"]), (1, ["train", "held_out"]), (1, ["train"])]


@pytest.mark.parametrize("evidence", [False, True])
async def test_run_saves_the_trace_and_each_screenshot_shown_only_where_evidence_is_named(
    monkeypatch, tmp_path, evidence
):
    opened = []

    @contextlib.asynccontextmanager
    async def screen(task, spec, **kwargs):
        opened.append(kwargs)
        yield FakeScreen()

    monkeypatch.setattr(agent, "open_screen", screen)
    monkeypatch.setattr(agent.Config, "verifier", lambda self, record: FakeVerifier(Verdict(score=1.0, success=True)))
    row = prompt_row(wechat_record())
    with ScriptedPolicy(["Action: click(x=1, y=2)", "Action: done()"]) as policy:
        kwargs = {"evidence": tmp_path / "trace"} if evidence else {}
        result = await agent.run(policy.base_url, row["prompt"], metadata=row["metadata"], **kwargs)
    assert result["exit_status"] == "done"
    if evidence:
        assert opened == [{"evidence": tmp_path / "trace"}]
        frames = sorted((tmp_path / "trace" / "frames").iterdir())
        assert [(p.name, p.read_bytes()) for p in frames] == [("0.png", b"png1"), ("1.png", b"png2")]
    else:
        assert opened == [{}] and not (tmp_path / "trace").exists()


@pytest.mark.parametrize("evidence", [False, True])
async def test_an_s4_run_keeps_an_upstream_verdicts_whole_report_and_training_keeps_its_tail(
    monkeypatch, tmp_path, evidence
):
    checks = [{"field": f"notes[{i}]", "passed": True, "note": "x" * 200} for i in range(40)]

    @contextlib.asynccontextmanager
    async def screen(task, spec, **kwargs):
        yield FakeScreen()

    monkeypatch.setattr(agent, "open_screen", screen)
    verdict = Verdict(score=1.0, success=True, details={"goal_checks": checks})
    monkeypatch.setattr(agent.Config, "verifier", lambda self, record: FakeVerifier(verdict))
    row = prompt_row(RECORD)
    with ScriptedPolicy(["Action: done()"]) as policy:
        kwargs = {"evidence": tmp_path / "trace"} if evidence else {}
        result = await agent.run(policy.base_url, row["prompt"], metadata=row["metadata"], **kwargs)
    details = result["pillar1"]["details"]
    if evidence:
        assert json.loads(details)["goal_checks"] == checks
    else:
        assert len(details) == agent._DETAILS_CHARS
