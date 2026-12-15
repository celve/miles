"""S4 real tries offline: labels, valid-attempt reruns, the solver on 0/4, the on-disk layout, the utility sample, and
the live check's scripted endpoint; ``agent.run`` is faked by one writing a trace as the X11 session does."""

import argparse
import contextlib
import json
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
from examples.experimental.browser_page.episode import _chat
from examples.experimental.cua_synth.calls import read_calls
from examples.experimental.cua_synth.record import Verdict
from examples.experimental.cua_synth.v2 import pipeline, smoke, tries, tries_check, utility
from examples.experimental.cua_synth.v2.bundle import Bundle, Episode, Trace, TraceWriter
from examples.experimental.cua_synth.v2.export_manifest import record_digest
from examples.experimental.cua_synth.v2.spec import Spec
from examples.experimental.cua_synth.v2.tries import Actor, Candidate, Tries
from examples.experimental.pillar1 import agent, records, transport
from examples.experimental.pillar1.actions import Click

from tests.fast.examples.experimental.pillar1.test_agent import FakeScreen, FakeVerifier

from miles.rollout.agentic.errors import InfraAbort

POLICY, SOLVER = "http://policy", "http://solver"
# reward, exit_status, eligible, state_success, MobileGym's raw reward
OUTCOMES = {
    "success": (1.0, "done", True, True, 1.0),
    "fail": (0.0, "done", True, False, 0.4),
    "format": (-1.0, "format_error", False, True, 1.0),
    "cap": (0.0, "max_turns", False, True, 0.5),
}


@pytest.mark.parametrize(
    "policy,solver,want",
    [(4, None, "easy"), (3, None, "trainable"), (1, None, "trainable"), (0, 1, "reserve"), (0, 2, "reserve")]
    + [(0, 0, "held"), (2, 0, "trainable")],
)
def test_the_label_follows_the_policy_then_the_solver(policy, solver, want):
    assert tries.label(policy, solver) == want


@pytest.mark.parametrize("policy,solver", [(0, None), (5, None), (-1, 1), (0, 3)])
def test_a_label_needs_the_solver_on_zero_and_counts_in_range(policy, solver):
    with pytest.raises(ValueError):
        tries.label(policy, solver)


def candidate(name="c1") -> Candidate:
    return Candidate(id=name, record=smoke.wechat_record().model_copy(update={"id": f"cua_synth:{name}"}))


class FakeRun:
    """``agent.run``: each endpoint plays its outcomes in order, or each (endpoint, candidate) pair given in ``each``,
    saving a trace as the session would."""

    def __init__(self, monkeypatch, policy=(), solver=(), each=None):
        self.plays = {POLICY: list(policy), SOLVER: list(solver)} | {k: list(v) for k, v in (each or {}).items()}
        self.calls = []
        monkeypatch.setattr(agent, "run", self)

    async def __call__(self, base_url, prompt, request_kwargs=None, metadata=None, *, evidence=None, **kwargs):
        name = metadata["id"].removeprefix("cua_synth:")
        outcome = self.plays[(base_url, name) if (base_url, name) in self.plays else base_url].pop(0)
        self.calls.append((base_url, prompt, metadata["id"], evidence))
        self.kwargs = {"request_kwargs": request_kwargs, **kwargs}
        writer = TraceWriter(evidence, family="mobilegym", record={"task_id": "t"})
        state = {"state": {"apps": {}, "os": {}}, "route": {}}
        writer.add(Bundle.from_snapshot("mobilegym", "start", state))
        if outcome == "infra":
            writer.add(Bundle.from_snapshot("mobilegym", "end", state, {"exit": "raised InfraAbort"}))
            raise InfraAbort("ModelCallFailed", "chat request: 503")
        if outcome != "notrace":
            facts = {"stop_reason": "COMPLETE", "steps": 3, "answer": "ok"}
            writer.add(Bundle.from_snapshot("mobilegym", "end", {**state, "step": 3, "episode": facts}))
        reward, end, eligible, state_success, raw = OUTCOMES["fail" if outcome == "notrace" else outcome]
        details = json.dumps({"reward": raw, "is_correct": reward == 1.0})
        pillar1 = {"family": "mobilegym", "turns": 4, "eligible": eligible, "state_success": state_success}
        return {"reward": reward, "exit_status": end, "pillar1": pillar1 | {"details": details}}


def make(tmp_path, solver=True, concurrency=1) -> Tries:
    return Tries(
        tmp_path,
        Actor("policy", POLICY, "iter_39", {"model": "qwen", "temperature": 1.0}),
        Actor("solver", SOLVER, "solver-ckpt") if solver else None,
        concurrency=concurrency,
    )


async def test_a_one_of_four_candidate_is_trainable_and_never_asks_the_solver(monkeypatch, tmp_path):
    run = FakeRun(monkeypatch, policy=["success", "fail", "format", "cap"])
    summary = await make(tmp_path).run(candidate())
    assert (summary["label"], summary["reason"], summary["solver"], summary["reruns"]) == ("trainable", None, None, 0)
    assert summary["checkpoint"] == "iter_39" and summary["policy"]["successes"] == 1
    assert [c[0] for c in run.calls] == [POLICY] * 4
    assert json.loads((tmp_path / "candidates" / "c1" / "s4.json").read_text()) == summary


async def test_four_successes_are_easy(monkeypatch, tmp_path):
    FakeRun(monkeypatch, policy=["success"] * 4)
    assert (await make(tmp_path).run(candidate()))["label"] == "easy"


async def test_each_rollout_keeps_reward_state_eligibility_and_the_verifiers_own_score_apart(monkeypatch, tmp_path):
    FakeRun(monkeypatch, policy=["success", "fail", "format", "cap"])
    await make(tmp_path).run(candidate())
    home = tmp_path / "candidates" / "c1"
    rows = tries.load_rollouts(home)
    got = [(r["reward"], r["exit_status"], r["eligible"], r["state_success"], r["verifier_score"]) for r in rows]
    assert got == [OUTCOMES[k] for k in ("success", "fail", "format", "cap")]
    assert [r["success"] for r in rows] == [True, False, False, False]
    first = rows[0]
    assert set(first) == set(tries.ROLLOUT_FIELDS) and first["schema"] == tries.ROLLOUT_SCHEMA
    who = (first["rollout_id"], first["actor"], first["model"], first["checkpoint"])
    assert who == ("0", "policy", "qwen", "iter_39")
    assert first["record_digest"] == record_digest(candidate().record) and first["valid"] is True
    assert (first["answer"], first["steps"]) == ("ok", 3)
    assert Trace.load(home / "rollouts" / "0" / "trace").end.episode == Episode("COMPLETE", 3, "ok")
    assert Candidate.load(home) == candidate()


async def test_the_rollout_runs_the_records_own_prompt_row_with_evidence_in_its_directory(monkeypatch, tmp_path):
    run = FakeRun(monkeypatch, policy=["success"] * 4)
    await make(tmp_path).run(candidate())
    record, dest = candidate().record, tmp_path / "candidates" / "c1" / "rollouts" / "0" / "trace"
    assert run.calls[0] == (POLICY, record.instruction, record.id, dest)


async def test_an_infra_failure_is_rerun_and_kept_as_an_invalid_attempt(monkeypatch, tmp_path):
    FakeRun(monkeypatch, policy=["infra", "success", "fail", "fail", "fail"])
    summary = await make(tmp_path).run(candidate())
    assert (summary["label"], summary["reruns"], summary["policy"]["rollouts"]) == ("trainable", 1, [1, 2, 3, 4])
    lost = tries.load_rollouts(tmp_path / "candidates" / "c1")[0]
    assert (lost["valid"], lost["success"], lost["infra_error"]) == (
        False,
        False,
        "ModelCallFailed: chat request: 503",
    )


async def test_a_zero_of_four_asks_the_solver_and_one_solver_success_is_reserve(monkeypatch, tmp_path):
    run = FakeRun(monkeypatch, policy=["fail"] * 4, solver=["fail", "success"])
    summary = await make(tmp_path).run(candidate())
    assert summary["label"] == "reserve" and summary["solver"]["successes"] == 1
    assert summary["solver"]["checkpoint"] == "solver-ckpt" and summary["solver"]["rollouts"] == [4, 5]
    assert [c[0] for c in run.calls] == [POLICY] * 4 + [SOLVER] * 2


async def test_unsolved_by_both_is_held(monkeypatch, tmp_path):
    FakeRun(monkeypatch, policy=["fail"] * 4, solver=["format", "fail"])
    summary = await make(tmp_path).run(candidate())
    assert (summary["label"], summary["reason"]) == ("held", "unsolved")


async def test_past_three_reruns_a_candidate_is_held_not_rejected(monkeypatch, tmp_path):
    run = FakeRun(monkeypatch, policy=["infra"] * 7)
    summary = await make(tmp_path).run(candidate())
    assert (summary["label"], summary["reason"], summary["reruns"], summary["solver"]) == ("held", "infra", 3, None)
    assert len(run.calls) == 7 and summary["policy"]["valid"] == 0


async def test_the_rerun_budget_is_shared_by_the_policy_and_the_solver(monkeypatch, tmp_path):
    FakeRun(monkeypatch, policy=["infra", "infra", "fail", "fail", "fail", "fail"], solver=["infra"] * 3)
    summary = await make(tmp_path).run(candidate())
    assert (summary["label"], summary["reason"], summary["reruns"]) == ("held", "infra", 3)


async def test_a_valid_episode_without_its_end_bundle_is_rerun_as_infra(monkeypatch, tmp_path):
    FakeRun(monkeypatch, policy=["notrace", "success", "fail", "fail", "fail"])
    summary = await make(tmp_path).run(candidate())
    lost = tries.load_rollouts(tmp_path / "candidates" / "c1")[0]
    assert summary["reruns"] == 1 and lost["valid"] is False and lost["infra_error"].startswith("trace: BundleError")


async def test_a_record_that_cannot_run_is_held_before_any_sandbox(monkeypatch, tmp_path):
    run = FakeRun(monkeypatch)
    record = candidate().record.model_copy(update={"reset": {"apps": []}})
    summary = await make(tmp_path).run(Candidate(id="broken", record=record))
    assert (summary["label"], summary["reason"]) == ("held", "record_error") and run.calls == []
    assert "names the task's apps" in summary["error"]


async def test_s4_refuses_to_start_without_a_solver(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="solver"):
        await make(tmp_path, solver=False).run(candidate())


async def test_more_rollouts_append_under_the_next_numbers(monkeypatch, tmp_path):
    FakeRun(monkeypatch, policy=["success"] * 4 + ["fail"])
    t = make(tmp_path)
    await t.run(candidate())
    (row,) = await t.rollouts(candidate(), "policy", 1)
    assert row["rollout_id"] == "4" and len(tries.load_rollouts(tmp_path / "candidates" / "c1")) == 5


async def test_concurrent_rollouts_never_share_a_directory(monkeypatch, tmp_path):
    FakeRun(monkeypatch, policy=["success"] * 8)
    rows = await make(tmp_path, concurrency=4).rollouts(candidate(), "policy", 8)
    assert sorted(int(r["rollout_id"]) for r in rows) == list(range(8))


def test_an_authored_candidate_runs_its_spec_on_the_explorers_template_and_reset(tmp_path):
    task = records.materialize(smoke.wechat_record()).task
    writer = TraceWriter(tmp_path / "explore", family="mobilegym", record=task, template=records.mobilegym_pin())
    writer.add(Bundle.from_snapshot("mobilegym", "start", {"state": {"apps": {}, "os": {}}, "route": {}}))
    spec = Spec(app="wechat", instruction="Turn off friend verification.", entries=[])
    verifier = {"kind": "assert", **smoke.WECHAT_ASSERT}
    c = Candidate.from_authored("wechat-1", spec, verifier, tmp_path / "explore")
    assert c.record.template == records.mobilegym_pin() and c.record.instruction == spec.instruction
    assert c.record.reset == {"apps": ["wechat"], "patches": [smoke.WECHAT_PATCH]} and c.record.family == "wechat"
    assert json.loads(c.record.verify["source"]) == smoke.WECHAT_ASSERT and c.record.id == "cua_synth:wechat-1"
    assert tries.runnable(c.record) is None and c.spec["instruction"] == spec.instruction


# ---- the utility sample ----


async def test_the_utility_sample_reports_mixed_success_and_non_constant_reward_apart(monkeypatch, tmp_path):
    FakeRun(
        monkeypatch,
        each={
            (POLICY, "t"): ["success", "fail", "fail", "fail"] + ["success"] + ["fail"] * 7,
            (POLICY, "r"): ["fail"] * 4 + ["format"] + ["fail"] * 7,
            (SOLVER, "r"): ["fail", "success"],
            (POLICY, "e"): ["success"] * 4 + ["success"] * 6 + ["infra"] * 5,
        },
    )
    for name in ("t", "r", "e"):
        await make(tmp_path).run(candidate(name))
    chosen, stale = utility.pick(tmp_path, 5, "s", "iter_39")
    assert chosen == {"trainable": ["t"], "reserve": ["r"], "easy": ["e"]} and stale == []
    found = await utility.sample(make(tmp_path, solver=False), chosen)
    assert found["labels"] == {
        "trainable": {"sampled": 1, "complete": 1, "incomplete": 0, "mixed_success": 1.0, "non_constant_reward": 1.0},
        "reserve": {"sampled": 1, "complete": 1, "incomplete": 0, "mixed_success": 0.0, "non_constant_reward": 1.0},
        "easy": {"sampled": 1, "complete": 0, "incomplete": 1, "mixed_success": None, "non_constant_reward": None},
    }
    assert found["checkpoint"] == "iter_39" and json.loads((tmp_path / "utility.json").read_text()) == found
    assert len(tries.load_rollouts(tmp_path / "candidates" / "t", "utility")) == 8
    assert len(tries.load_rollouts(tmp_path / "candidates" / "t")) == 4


def test_the_utility_pick_is_seeded_and_capped_per_label(tmp_path):
    for i in range(6):
        c = candidate(f"c{i}")
        c.save(tmp_path / "candidates" / c.id)
        label = "trainable" if i < 4 else "held"
        summary = {"candidate": c.id, "label": label, "checkpoint": "ck", "record_digest": record_digest(c.record)}
        (tmp_path / "candidates" / c.id / "s4.json").write_text(json.dumps(summary))
    first, stale = utility.pick(tmp_path, 2, "a", "ck")
    assert (first, stale) == utility.pick(tmp_path, 2, "a", "ck") and len(first["trainable"]) == 2
    assert first["reserve"] == first["easy"] == [] and stale == []


async def test_the_utility_pick_leaves_out_labels_of_another_checkpoint_or_a_changed_record(monkeypatch, tmp_path):
    FakeRun(monkeypatch, policy=["success", "fail", "fail", "fail"] * 3)
    for name in ("same", "old", "edited"):
        await make(tmp_path).run(candidate(name))
    s4 = tmp_path / "candidates" / "old" / "s4.json"
    s4.write_text(json.dumps(json.loads(s4.read_text()) | {"checkpoint": "iter_30"}))
    edited = candidate("edited")
    edited.record = edited.record.model_copy(update={"instruction": "Something else."})
    edited.save(tmp_path / "candidates" / "edited")
    chosen, stale = utility.pick(tmp_path, 5, "s", "iter_39")
    assert chosen["trainable"] == ["same"]
    assert stale == [
        {"candidate": "edited", "why": "its record changed since it was labelled"},
        {"candidate": "old", "why": "labelled at checkpoint iter_30"},
    ]
    found = await utility.sample(make(tmp_path, solver=False), {"trainable": []}, stale)
    assert found["stale"] == stale


# ---- request options and deadlines ----


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"request_kwargs": {"messages": []}}, "messages"),
        ({"timeout_s": 0}, "timeout"),
        ({"coordinates": "grid"}, "are one of"),
    ],
)
def test_an_actor_refuses_to_replace_the_episodes_messages_wait_without_a_deadline_or_point_nowhere(kwargs, error):
    with pytest.raises(ValueError, match=error):
        Actor("policy", POLICY, "ck", **kwargs)


async def test_the_actors_request_options_deadline_and_coordinates_reach_the_agent(monkeypatch, tmp_path):
    monkeypatch.delenv("PILLAR1_COORDINATES", raising=False)
    run = FakeRun(monkeypatch, policy=["success"])
    t = Tries(tmp_path, Actor("policy", POLICY, "ck", {"temperature": 1.0}, timeout_s=42.0))
    await t.rollouts(candidate(), "policy", 1)
    assert run.kwargs.pop("on_call") is not None
    want = {
        "request_kwargs": {"temperature": 1.0},
        "request_timeout_s": 42.0,
        "coordinates": "pixel",
        "chat_retries": 3,
    }
    assert run.kwargs == want


def test_an_actor_waits_120_s_per_request_and_points_as_training_does_unless_told():
    parser = argparse.ArgumentParser()
    tries.actor_args(parser, "policy")
    tries.actor_args(parser, "solver")
    given = f"--policy-url {POLICY} --policy-checkpoint iter_39 --solver-url {SOLVER} --solver-checkpoint m3"
    args = parser.parse_args([*given.split(), "--solver-coordinates", "pixel"])
    policy, solver = tries.actor_from(args, "policy"), tries.actor_from(args, "solver")
    assert (policy.timeout_s, policy.coordinates) == (120.0, None)
    assert (solver.timeout_s, solver.coordinates) == (120.0, "pixel")
    assert Actor("policy", POLICY, "ck").timeout_s == 120.0


@pytest.fixture
def fake_sandbox(monkeypatch):
    """``agent.run`` on a screen that only answers screenshots, judged by a verifier that always fails the state."""

    @contextlib.asynccontextmanager
    async def screen(task, spec, **kwargs):
        yield FakeScreen()

    monkeypatch.setattr(agent, "open_screen", screen)
    monkeypatch.setattr(agent.Config, "verifier", lambda self, record: FakeVerifier(Verdict(score=0.0, success=False)))


@pytest.fixture
def traced_sandbox(monkeypatch):
    """``fake_sandbox`` whose sessions also leave a trace with its end bundle, so a finished episode is valid; the
    screens opened, in order."""
    screens = []

    @contextlib.asynccontextmanager
    async def screen(task, spec, evidence):
        screens.append(FakeScreen())
        yield screens[-1]
        writer, state = TraceWriter(evidence, family="mobilegym", record={"task_id": "t"}), {"state": {}, "route": {}}
        writer.add(Bundle.from_snapshot("mobilegym", "start", state))
        facts = {"stop_reason": "COMPLETE", "steps": 2}
        writer.add(Bundle.from_snapshot("mobilegym", "end", {**state, "step": 2, "episode": facts}))

    monkeypatch.setattr(agent, "open_screen", screen)
    monkeypatch.setattr(agent.Config, "verifier", lambda self, record: FakeVerifier(Verdict(score=0.0, success=False)))
    return screens


async def test_a_pixel_solver_and_a_grid_policy_on_one_candidate_each_point_and_record_in_their_own_space(
    monkeypatch, traced_sandbox, tmp_path
):
    monkeypatch.setenv("PILLAR1_COORDINATES", "grid1000")
    screens = traced_sandbox
    episode = ["Action: click(x=500, y=900)", 'Action: done(answer="ok")']
    with smoke.ScriptedPolicy(episode * 4) as policy, smoke.ScriptedPolicy(episode * 2) as solver:
        policy_actor = Actor("policy", policy.base_url, "iter_39")
        solver_actor = Actor("solver", solver.base_url, "minimax", coordinates="pixel")
        summary = await Tries(tmp_path, policy_actor, solver_actor, concurrency=1).run(candidate())
    assert (summary["label"], summary["reason"], summary["reruns"]) == ("held", "unsolved", 0)
    rows = tries.load_rollouts(tmp_path / "candidates" / "c1")
    assert [(r["actor"], r["coordinates"], r["valid"]) for r in rows] == (
        [("policy", "grid1000", True)] * 4 + [("solver", "pixel", True)] * 2
    )
    # the 576x1280 screen: grid1000 (500, 900) is pixel (288, 1152)
    assert [s.acted[0] for s in screens] == [Click(288, 1152)] * 4 + [Click(500, 900)] * 2


async def test_each_chat_request_of_a_rollout_is_logged_with_its_screens_named_by_frame(fake_sandbox, tmp_path):
    with smoke.ScriptedPolicy(["Action: click(x=1, y=2)", None]) as policy, smoke.ScriptedPolicy([]) as broken:
        t = Tries(tmp_path, Actor("policy", policy.base_url, "ck", {"model": "qwen"}))
        await t.rollouts(candidate(), "policy", 1, tries.Budget(0))
        t = Tries(tmp_path, Actor("policy", broken.base_url, "ck"))
        await t.rollouts(candidate(), "policy", 1, tries.Budget(0), folder="utility")
    calls = read_calls(tmp_path / "candidates" / "c1" / tries.CALLS)
    got = [(c.stage, c.model, c.status, c.reply, c.error, c.context["rollout"], c.context["turn"]) for c in calls]
    assert got == [
        ("s4-policy", "qwen", 200, "Action: click(x=1, y=2)", None, "rollouts/0", 1),
        ("s4-policy", "qwen", 400, None, "context-length refusal", "rollouts/0", 2),
        ("s4-utility-policy", "default", 500, None, got[2][4], "utility/0", 1),
    ]
    assert got[2][4].startswith("ModelCallFailed: chat request: 500")
    assert calls[1].messages[1]["content"][0] == {"type": "text", "text": "<image trace/frames/0.png>"}
    assert calls[1].messages[3]["content"][0] == {"type": "text", "text": "<image trace/frames/1.png>"}
    assert "base64" not in json.dumps([c.model_dump() for c in calls])


@pytest.mark.parametrize(
    "body,tokens",
    [
        ('{"usage": {"prompt_tokens": 7, "completion_tokens": 3}}', (7, 3)),
        ('{"usage": {"prompt_tokens": "7", "completion_tokens": true}}', (0, 0)),
        ('{"usage": [1]}', (0, 0)),
        ("[1]", (0, 0)),
        ("not json", (0, 0)),
        (None, (0, 0)),
    ],
)
def test_a_logged_call_counts_only_the_tokens_the_server_reported_as_counts(body, tokens):
    assert tries._tokens(body) == tokens


BAD_USAGE = b'{"error": "upstream unavailable", "usage": [1]}'
BODIES = {
    "bad_usage": BAD_USAGE,
    "list_content": b'{"choices": [{"message": {"role": "assistant", "content": [{"type": "text", "text": "hi"}]}}]}',
    "number_content": b'{"choices": [{"message": {"role": "assistant", "content": 7}}]}',
}


class MisbehavingEndpoint:
    """Reads each chat request whole, then never answers (``stall``), answers a byte every 50 ms for 2 s (``trickle``),
    or answers ``BODIES[mode]``: a 503 with a malformed ``usage``, or a 200 whose message content is not text."""

    def __init__(self, mode):
        endpoint = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                endpoint.requests += 1
                if mode == "stall":
                    time.sleep(2)
                    return
                body = BODIES.get(mode, b"x" * 40)
                self.send_response(503 if mode == "bad_usage" else 200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                for i in range(len(body) if mode == "trickle" else 1):
                    self.wfile.write(body[i : i + 1] if mode == "trickle" else body)
                    self.wfile.flush()
                    time.sleep(0.05 if mode == "trickle" else 0)

            def log_message(self, *args):
                pass

        self.requests, self.server = 0, ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


@pytest.mark.parametrize("mode", ["stall", "trickle", "bad_usage", "list_content", "number_content"])
async def test_a_model_request_that_stalls_trickles_or_fails_oddly_is_logged_rerun_then_held(
    fake_sandbox, tmp_path, mode
):
    started = time.monotonic()
    with MisbehavingEndpoint(mode) as endpoint:
        policy = Actor("policy", endpoint.base_url, "ck", timeout_s=0.2)
        summary = await Tries(tmp_path, policy, Actor("solver", endpoint.base_url, "ck")).run(candidate())
    rows = tries.load_rollouts(tmp_path / "candidates" / "c1")
    assert (summary["label"], summary["reason"], summary["reruns"], len(rows)) == ("held", "infra", 3, 7)
    assert endpoint.requests == 7 and time.monotonic() - started < 7 * 1.0
    assert all(r["infra_error"].startswith("ModelCallFailed: chat request:") for r in rows)
    calls = read_calls(tmp_path / "candidates" / "c1" / tries.CALLS)
    assert sorted(c.context["rollout"] for c in calls) == [f"rollouts/{n}" for n in range(7)]
    assert all(c.error.startswith("ModelCallFailed") and c.prompt_tokens == 0 for c in calls)
    if mode in BODIES:
        status = 503 if mode == "bad_usage" else 200
        assert {(c.status, c.response, c.reply) for c in calls} == {(status, BODIES[mode].decode(), None)}


class DroppingEndpoint:
    """A chat endpoint that drops the connection, unanswered, on the request numbers in ``drop`` (every request when
    None): by a TCP reset or a plain close; otherwise it plays ``replies``."""

    def __init__(self, how, drop, replies=()):
        endpoint = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                endpoint.requests += 1
                if drop is None or endpoint.requests in drop:
                    if how == "reset":
                        self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                    self.close_connection = True
                    return
                reply = endpoint.replies.pop(0)
                body = json.dumps({"choices": [{"message": {"role": "assistant", "content": reply}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.requests, self.replies = 0, list(replies)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


# a reset reads as ReadError, or as RemoteProtocolError when the client sees the close first (seen under load)
DROPPED = {"reset": ("ReadError", "RemoteProtocolError"), "close": ("RemoteProtocolError",)}


@pytest.mark.parametrize("how", ["reset", "close"])
async def test_a_dropped_connection_is_retried_inside_the_episode_and_logged(
    monkeypatch, traced_sandbox, tmp_path, how
):
    monkeypatch.setattr(transport, "BACKOFF_S", 0.001)
    replies = ["Action: click(x=1, y=2)", "Action: click(x=3, y=4)", 'Action: done(answer="ok")']
    with DroppingEndpoint(how, drop={2, 3}, replies=replies) as endpoint:
        rows = await Tries(tmp_path, Actor("policy", endpoint.base_url, "ck")).rollouts(candidate(), "policy", 1)
    assert [(r["valid"], r["exit_status"], r["infra_error"]) for r in rows] == [(True, "done", None)]
    assert endpoint.requests == 5 and traced_sandbox[0].acted == [Click(1, 2), Click(3, 4)]
    calls = read_calls(tmp_path / "candidates" / "c1" / tries.CALLS)
    got = [
        (c.context["turn"], c.context.get("resent", False), c.error is None, c.context.get("retries")) for c in calls
    ]
    assert [g[:3] for g in got] == [
        (1, False, True),
        (2, True, False),
        (2, True, False),
        (2, False, True),
        (3, False, True),
    ]
    assert (
        all(r.startswith(DROPPED[how]) for r in calls[3].context["retries"]) and len(calls[3].context["retries"]) == 2
    )
    assert all(
        c.error.startswith("ModelCallFailed: chat request: ") and c.context["reached"] is None for c in calls[1:3]
    )
    assert calls[1].started_at < calls[2].started_at < calls[3].started_at
    # a report rebuilt from the log counts each attempt, the lost ones as failed with unknown usage
    cost = pipeline.replay(calls, {"default": 1}, key=lambda c: c.stage).to_dict()["default s4-policy"]
    assert (cost["calls"], cost["failed"], cost["unknown_usage"]) == (5, 2, 2)


async def test_a_connection_that_keeps_dropping_is_retried_a_bounded_number_of_times_then_rerun_as_infra(
    monkeypatch, traced_sandbox, tmp_path
):
    monkeypatch.setattr(transport, "BACKOFF_S", 0.001)
    with DroppingEndpoint("reset", drop=None) as endpoint:
        rows = await Tries(tmp_path, Actor("policy", endpoint.base_url, "ck")).rollouts(
            candidate(), "policy", 1, tries.Budget(1)
        )
    assert rows == [] and endpoint.requests == 2 * (transport.STATELESS_RESENDS + 1)
    rows = tries.load_rollouts(tmp_path / "candidates" / "c1")
    assert all(
        r["infra_error"].startswith(tuple(f"ModelCallFailed: chat request: {e}" for e in DROPPED["reset"]))
        for r in rows
    )
    assert len(rows) == 2
    calls = [c for c in read_calls(tmp_path / "candidates" / "c1" / tries.CALLS) if not c.context.get("resent")]
    assert [len(c.context["retries"]) for c in calls] == [transport.STATELESS_RESENDS] * 2
    logged = read_calls(tmp_path / "candidates" / "c1" / tries.CALLS)
    assert len(logged) == endpoint.requests and all(c.context["reached"] is None for c in logged)
    cost = pipeline.replay(logged, {"default": 1}, key=lambda c: c.stage).to_dict()["default s4-policy"]
    assert (cost["calls"], cost["failed"], cost["unknown_usage"]) == (8, 8, 8)


async def test_a_resend_is_logged_only_once_sent_so_a_deadline_inside_the_backoff_logs_none(traced_sandbox, tmp_path):
    with DroppingEndpoint("close", drop=None) as endpoint:
        policy = Actor("policy", endpoint.base_url, "ck", timeout_s=0.2)
        await Tries(tmp_path, policy).rollouts(candidate(), "policy", 1, tries.Budget(0))
    calls = read_calls(tmp_path / "candidates" / "c1" / tries.CALLS)
    assert endpoint.requests == 1 and [c.context["retries"] for c in calls] == [[]]
    assert calls[0].error == "ModelCallFailed: chat request: no reply within 0.2 s"


async def test_training_never_resends_a_lost_request_its_session_server_may_still_commit(fake_sandbox):
    row = records.prompt_row(candidate().record)
    with DroppingEndpoint("reset", drop=None) as endpoint:
        with pytest.raises(InfraAbort, match="ReadError|RemoteProtocolError"):
            await agent.run(endpoint.base_url, row["prompt"], {}, row["metadata"])
    assert endpoint.requests == 1


async def test_the_episodes_client_lets_an_idle_connection_go_before_the_servers_5_s_keep_alive_closes_it(
    monkeypatch, traced_sandbox, tmp_path
):
    limits = []

    class Client(httpx.AsyncClient):
        def __init__(self, **kwargs):
            limits.append(kwargs.get("limits", httpx.Limits()))
            super().__init__(**kwargs)

    monkeypatch.setattr(agent.httpx, "AsyncClient", Client)
    with smoke.ScriptedPolicy(['Action: done(answer="ok")']) as policy:
        await Tries(tmp_path, Actor("policy", policy.base_url, "ck")).rollouts(candidate(), "policy", 1)
    assert len(limits) == 1 and limits[0].keepalive_expiry < 5.0 - 1.0


@pytest.mark.parametrize("timeout_s", [float("inf"), float("nan"), -1.0])
def test_an_actor_needs_a_finite_positive_deadline(timeout_s):
    with pytest.raises(ValueError, match="finite and positive"):
        Actor("policy", POLICY, "ck", timeout_s=timeout_s)


# ---- the live check's scripted endpoint ----


async def test_the_scripted_endpoint_plays_each_instructions_episodes_in_order():
    a, b = tries_check.candidate("trainable").record.instruction, tries_check.candidate("reserve").record.instruction
    with tries_check.ScriptedEpisodes({a: [tries_check.INFRA, "no_op"], b: ["refusal"]}) as endpoint:
        async with httpx.AsyncClient(base_url=endpoint.base_url) as client:

            def first(text):
                task = {"role": "user", "content": [{"type": "text", "text": f"Task: {text}"}]}
                return [{"role": "system", "content": "s"}, task]

            with pytest.raises(InfraAbort, match="503"):
                await _chat(client, first(a), {}, first=True)
            assert (await _chat(client, first(b), {}, first=True))["content"] == smoke.WECHAT_DONE[0]
            assert (await _chat(client, first(a), {}, first=True))["content"] == smoke.DONE
    assert endpoint.played == {a: [tries_check.INFRA, "no_op"], b: ["refusal"]}
