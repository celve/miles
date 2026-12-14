"""S4 real tries offline: labels, valid-attempt reruns, the solver on 0/4, the on-disk layout, the utility sample, and
the live check's scripted endpoint; ``agent.run`` is faked by one writing a trace as the X11 session does."""

import json

import httpx
import pytest
from examples.experimental.browser_page.episode import _chat
from examples.experimental.cua_synth.v2 import smoke, tries, tries_check, utility
from examples.experimental.cua_synth.v2.bundle import Bundle, Episode, Trace, TraceWriter
from examples.experimental.cua_synth.v2.export_manifest import record_digest
from examples.experimental.cua_synth.v2.spec import Spec
from examples.experimental.cua_synth.v2.tries import Actor, Candidate, Tries
from examples.experimental.pillar1 import agent, records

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

    async def __call__(self, base_url, prompt, request_kwargs=None, metadata=None, *, evidence=None):
        name = metadata["id"].removeprefix("cua_synth:")
        outcome = self.plays[(base_url, name) if (base_url, name) in self.plays else base_url].pop(0)
        self.calls.append((base_url, prompt, metadata["id"], evidence))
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
    chosen = utility.pick(tmp_path, 5, "s")
    assert chosen == {"trainable": ["t"], "reserve": ["r"], "easy": ["e"]}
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
        home = tmp_path / "candidates" / f"c{i}"
        home.mkdir(parents=True)
        label = "trainable" if i < 4 else "held"
        (home / "s4.json").write_text(json.dumps({"candidate": f"c{i}", "label": label}))
    first = utility.pick(tmp_path, 2, "a")
    assert first == utility.pick(tmp_path, 2, "a") and len(first["trainable"]) == 2
    assert first["reserve"] == first["easy"] == []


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
