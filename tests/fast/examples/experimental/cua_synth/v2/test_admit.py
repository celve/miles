"""Design §4–§5 and A5 on real r4 traces: S5 judges every end state, repairs only on held-out-safe evidence, and each
admission rule admits or refuses a candidate."""

import asyncio
import json
import os
from pathlib import Path

import pytest
from examples.experimental.cua_synth.calls import read_calls
from examples.experimental.cua_synth.v2 import admit as admit_mod
from examples.experimental.cua_synth.v2.admit import S5, load_rollouts
from examples.experimental.cua_synth.v2.judge import Judge
from examples.experimental.cua_synth.v2.repair import Repairer
from examples.experimental.cua_synth.v2.spec import Spec

from tests.fast.examples.experimental.cua_synth.v2 import author_cases as cases
from tests.fast.examples.experimental.cua_synth.v2 import s5_cases as fx

ROOT = os.environ.get("MOBILEGYM_ROOT", "")
pytestmark = pytest.mark.skipif(not (Path(ROOT) / "bench_env").is_dir(), reason="needs a MobileGym checkout")

SUCCESS = fx.edited(stamp=1797273300000)


def todo_spec(*extra):
    app, reply, _ = cases.CASES["notes.todo_done"]
    body = reply.model_dump(by_alias=True)
    return Spec.model_validate({"app": app, **body, "entries": [*body["entries"], *extra]})


INCIDENTAL_COUNT = {"class": "incidental", "path": fx.WORD_COUNT}


def make(tmp_path, rollouts, judge_answer, *, spec=None, repairs=(), rounds=2, trace_id="notes.todo_done"):
    """An S5 over ``rollouts`` (``(edit, reward, actor)``), with the fixture judge and the repair replies in order."""
    explorer = cases.write_trace(trace_id, tmp_path / "explorer")
    folder = tmp_path / "cand" / "rollouts"
    for n, (edit, reward, *actor) in enumerate(rollouts):
        fx.write_rollout(folder, n, edit, trace_id=trace_id, reward=reward, actor=actor[0] if actor else "policy")
    replies = iter(repairs)
    judge_gen, judge_chat = fx.generator(judge_answer, tmp_path / "calls.jsonl", "glm-judge")
    repair_gen, repair_chat = fx.generator(lambda body, images: next(replies), tmp_path / "calls.jsonl", "glm-judge")
    s5 = S5(
        spec or todo_spec(),
        explorer,
        load_rollouts(folder),
        Judge(judge_gen, family="glm", author_family="qwen"),
        Repairer(repair_gen, family="glm"),
        cases.masks(trace_id.split(".")[0]),
        label=fx.label,
        rounds=rounds,
        mobilegym_root=ROOT,
        candidate="c1",
        out=tmp_path / "cand",
    )
    return s5, judge_chat, repair_chat


def run(s5):
    return asyncio.run(s5.run())


def log(tmp_path):
    return json.loads((tmp_path / "cand" / "s5.json").read_text())


def entries_with(spec, *extra):
    return {"entries": [*spec.model_dump(by_alias=True)["entries"], *extra], "reason": "fixture"}


# ---- admission on agreement -------------------------------------------------------------------------------------


def test_a_candidate_whose_verifier_agrees_with_the_judge_everywhere_is_admitted(tmp_path):
    rollouts = [(None, 1.0), (fx.wrong_record, 0.0), (fx.untouched, 0.0), (SUCCESS, 1.0)]
    s5, judge, repair = make(tmp_path, rollouts, fx.todo_judge())

    outcome = run(s5)

    assert (outcome.status, outcome.label, outcome.successes["policy"]) == ("admitted", "trainable", 2)
    assert repair.requests == []
    assert not any("expected_changes" in json.dumps(r["messages"]) for r in judge.requests)
    states = {s["id"]: s for s in log(tmp_path)["states"]}
    assert states["explorer"]["judge"]["verdict"] == "completed" and states["explorer"]["score"] == 1.0
    assert {i for i in states if i.startswith("probe:")} >= {
        "probe:wrong_value:0",
        "probe:collateral",
        "probe:forbidden",
    }
    assert all(states[i]["judge"]["mode"] == "diff_only" for i in states if i.startswith(("probe:", "negative:")))
    assert states["policy:0"]["judge"]["mode"] == "frames"
    assert {c.stage for c in read_calls(tmp_path / "calls.jsonl")} == {"judge"}


def test_the_explorers_end_alone_is_never_the_positive(tmp_path):
    rollouts = [(fx.wrong_record, 0.0), (fx.untouched, 0.0), (fx.wrong_record, 0.0), (fx.untouched, 0.0),
                (fx.untouched, 0.0, "solver"), (fx.wrong_record, 0.0, "solver")]  # fmt: skip
    s5, *_ = make(tmp_path, rollouts, fx.todo_judge())

    outcome = run(s5)

    assert outcome.status == "held" and "success" in outcome.reason
    assert {s["id"]: s for s in log(tmp_path)["states"]}["explorer"]["judge"]["verdict"] == "completed"


def test_a_policy_with_no_success_and_no_solver_rollouts_needs_the_solver(tmp_path):
    rollouts = [(fx.wrong_record, 0.0), (fx.untouched, 0.0), (fx.wrong_record, 0.0), (fx.untouched, 0.0)]
    s5, *_ = make(tmp_path, rollouts, fx.todo_judge())

    assert run(s5).needs == ("solver",)


def test_a_decided_failure_with_a_material_change_is_required(tmp_path, monkeypatch):
    # with no probe built, only rollouts can be the failure
    monkeypatch.setattr(admit_mod.gate, "probes", lambda *a, **k: [])
    ok, _, _ = make(tmp_path / "ok", [(None, 1.0), (fx.wrong_record, 0.0)], fx.todo_judge())
    empty, _, _ = make(tmp_path / "empty", [(None, 1.0), (fx.untouched, 0.0)], fx.todo_judge())
    none, _, _ = make(tmp_path / "none", [(None, 1.0), (SUCCESS, 1.0)], fx.todo_judge())

    assert run(ok).status == "admitted"
    assert (run(empty).status, run(none).status) == ("dropped", "dropped")


# ---- the judge's own verdicts -----------------------------------------------------------------------------------


def test_an_ambiguous_instruction_drops_the_candidate_without_repair(tmp_path):
    def ambiguous(body):
        return {"verdict": "cant_tell", "reason": "which to-do?", "instruction": "ambiguous"}

    s5, _, repair = make(tmp_path, [(None, 1.0), (fx.wrong_record, 0.0)], fx.todo_judge(overrides=ambiguous))

    outcome = run(s5)

    assert outcome.status == "dropped" and "ambiguous" in outcome.reason
    assert repair.requests == []


def cant_tell_on(path_value):
    def override(body):
        if fx.changes(body).get("notes.todos[id=xt_1].updatedAt") == path_value:
            return {"verdict": "cant_tell", "reason": "the screenshots do not show the list"}
        return None

    return override


@pytest.mark.parametrize(
    "rollouts, status",
    [
        # 2 or 3 successes are both trainable: the can't-tell changes nothing
        ([(None, 1.0), (SUCCESS, 1.0), (fx.edited(stamp=7), 1.0), (fx.wrong_record, 0.0)], "admitted"),
        # 3 or 4 successes: trainable or easy
        ([(None, 1.0), (SUCCESS, 1.0), (fx.edited(stamp=7), 1.0), (fx.edited(stamp=8), 1.0)], "held"),
    ],
    ids=["cannot change the label", "could change the label"],
)
def test_one_cant_tell_is_allowed_only_when_it_cannot_change_admission_or_the_label(rollouts, status, tmp_path):
    s5, *_ = make(tmp_path, rollouts, fx.todo_judge(overrides=cant_tell_on(7)))

    outcome = run(s5)

    assert outcome.status == status, outcome.reason
    assert [s["id"] for s in log(tmp_path)["states"] if s["judge"]["verdict"] == "cant_tell"] == ["policy:2"]


def test_two_cant_tells_hold_the_candidate(tmp_path):
    rollouts = [
        (None, 1.0),
        (SUCCESS, 1.0),
        (fx.edited(stamp=7), 1.0),
        (fx.edited(stamp=8), 1.0),
        (fx.wrong_record, 0.0),
    ]
    override = lambda body: cant_tell_on(7)(body) or cant_tell_on(8)(body)  # noqa: E731
    s5, *_ = make(tmp_path, rollouts, fx.todo_judge(overrides=override))

    outcome = run(s5)

    assert outcome.status == "held" and "2 can't-tell" in outcome.reason


# ---- held-out evidence ------------------------------------------------------------------------------------------


def test_held_out_evidence_is_reserved_and_kept_out_of_the_incidental_step(tmp_path, monkeypatch):
    seen = {}
    real = admit_mod.incidental_step

    def spy(spec, start, end, completed, **kwargs):
        seen.setdefault("completed", set(completed))
        seen.setdefault("protected", set(kwargs["protected"]))
        return real(spec, start, end, completed, **kwargs)

    monkeypatch.setattr(admit_mod, "incidental_step", spy)
    rollouts = [(None, 1.0), (SUCCESS, 1.0), (fx.wrong_record, 0.0), (fx.untouched, 0.0)]
    s5, *_ = make(tmp_path, rollouts, fx.todo_judge())

    outcome = run(s5)

    held = log(tmp_path)["held_out"]
    assert (held["positive"], held["negative"], held["negative_base"]) == (
        "policy:0",
        "negative:wrong_record:0",
        "policy:0",
    )
    assert seen["completed"] == {"1"}
    negative = next(s for s in s5.states if s.id == held["negative"])
    assert set(negative.targets) <= seen["protected"]
    assert outcome.status == "admitted"


def test_a_held_out_positive_the_repair_breaks_holds_the_candidate(tmp_path):
    # the author allowed the word count; the judge objects to it on rollout 1 only, so repair forbids it everywhere
    spec = todo_spec(INCIDENTAL_COUNT)
    hidden = fx.edited(settings={"showWordCount": False})
    hidden_again = fx.edited(settings={"showWordCount": False}, stamp=9)
    rollouts = [(hidden, 1.0), (hidden_again, 1.0), (None, 1.0), (fx.wrong_record, 0.0)]

    def objects(body):
        seen = fx.changes(body)
        if seen.get("notes.todos[id=xt_1].updatedAt") == 9:
            return {"verdict": "failed", "reason": "the word count was hidden"}
        return None

    forbid = entries_with(todo_spec(), {"class": "forbidden", "path": fx.WORD_COUNT})
    s5, _, repair = make(
        tmp_path, rollouts, fx.todo_judge(tolerate=(fx.WORD_COUNT,), overrides=objects), spec=spec, repairs=[forbid]
    )

    outcome = run(s5)

    assert log(tmp_path)["held_out"]["positive"] == "policy:0"
    assert [d["state"] for d in repair.requests[0]["body"]["disagreements"]] == ["policy:1"]
    assert outcome.status == "held" and "held-out rollout policy:0" in outcome.reason


def test_a_held_out_negative_the_repair_relaxes_holds_the_candidate(tmp_path):
    # list view: the only negative is the explorer's own collateral probe, which hides the word count
    hidden = fx.edited(settings={"notesViewMode": "list", "showWordCount": False})
    rollouts = [(hidden, 0.0), (fx.untouched, 0.0), (fx.untouched, 0.0), (fx.untouched, 0.0)]

    def judge(body, images):
        seen = fx.changes(body)
        ok = seen.get("notes.settings.notesViewMode") == "list" and set(seen) <= {
            "notes.settings.notesViewMode",
            fx.WORD_COUNT,
        }
        # the rollout's screenshots show a reason to hide the count; the probe's bare diff does not
        ok = ok and (fx.WORD_COUNT not in seen or images > 0)
        return {"verdict": "completed" if ok else "failed", "reason": "fixture"}

    app, reply, _ = cases.CASES["notes.list_view"]
    spec = Spec.from_reply(reply, app)
    relax = entries_with(spec, {"class": "incidental", "path": fx.WORD_COUNT})
    s5, _, repair = make(tmp_path, rollouts, judge, spec=spec, repairs=[relax], trace_id="notes.list_view")

    outcome = run(s5)

    record = log(tmp_path)
    assert record["held_out"] == {"positive": None, "negative": "negative:collateral", "negative_base": "explorer"}
    assert record["incidental"]["added"] == []  # the negative's target is protected
    assert "negative:collateral" not in [d["state"] for d in repair.requests[0]["body"]["disagreements"]]
    assert outcome.status == "held" and "held-out negative negative:collateral scores 1.0" in outcome.reason


# ---- repair -----------------------------------------------------------------------------------------------------


def loose_word_count(tmp_path, repairs, rounds=2, extra=()):
    """The author allowed the word count; the judge objects; rollout 0 is S4's only success."""
    rollouts = [(fx.edited(settings={"showWordCount": False}), 1.0), (fx.wrong_record, 0.0), (fx.untouched, 0.0),
                (fx.wrong_record, 0.0), *extra]  # fmt: skip
    return make(tmp_path, rollouts, fx.todo_judge(), spec=todo_spec(INCIDENTAL_COUNT), repairs=repairs, rounds=rounds)


FORBID = entries_with(todo_spec(), {"class": "forbidden", "path": fx.WORD_COUNT})
KEEP = entries_with(todo_spec(), INCIDENTAL_COUNT)


def test_a_repair_that_makes_the_verifier_agree_ends_the_loop_and_reruns_the_gate(tmp_path):
    s5, _, repair = loose_word_count(tmp_path, [FORBID], extra=[(fx.untouched, 0.0, "solver"), (None, 1.0, "solver")])

    outcome = run(s5)

    assert len(repair.requests) == 1
    record = log(tmp_path)
    assert record["rounds_used"] == 1 and record["repairs"][0]["states"] == ["policy:0"]
    assert {s["id"]: s["score"] for s in record["states"]}["policy:0"] == 0.0
    assert (outcome.status, outcome.label) == ("admitted", "reserve")
    assert [c.stage for c in read_calls(tmp_path / "calls.jsonl")].count("repair") == 1


@pytest.mark.parametrize("rounds", [1, 2])
def test_repair_stops_at_its_cap_and_drops_the_candidate(rounds, tmp_path):
    s5, _, repair = loose_word_count(tmp_path, [KEEP] * rounds, rounds=rounds)

    outcome = run(s5)

    assert len(repair.requests) == rounds
    assert outcome.status == "dropped" and f"after {rounds} repairs" in outcome.reason
    assert log(tmp_path)["rounds_cap"] == rounds


def test_a_repair_that_touches_a_required_entry_is_refused_and_spends_its_round(tmp_path):
    spec = todo_spec(INCIDENTAL_COUNT).model_dump(by_alias=True)
    spec["entries"][0]["value"] = {"target": False}
    tampered = {"entries": spec["entries"], "reason": "fixture"}
    s5, _, repair = loose_word_count(tmp_path, [tampered, FORBID], extra=[(None, 1.0, "solver")])

    outcome = run(s5)

    record = log(tmp_path)
    assert "entry 0 is frozen" in record["repairs"][0]["error"]
    assert record["rounds_used"] == 2 and outcome.status == "admitted"


def test_repair_newly_yielding_zero_of_four_runs_the_solver_after_the_freeze(tmp_path):
    s5, _, repair = loose_word_count(tmp_path, [FORBID])

    outcome = run(s5)
    assert (outcome.status, outcome.needs) == ("pending", ("solver",))

    solver = [
        fx.write_rollout(tmp_path / "more", n, edit, actor="solver") for n, edit in ((4, None), (5, fx.untouched))
    ]
    outcome = asyncio.run(s5.resume(solver=solver))

    assert (outcome.status, outcome.label, outcome.successes["solver"]) == ("admitted", "reserve", 1)
    assert len(repair.requests) == 1


# ---- the sole positive ------------------------------------------------------------------------------------------


def sole_success(tmp_path, first):
    rollouts = [(first, 0.0), (fx.wrong_record, 0.0), (fx.untouched, 0.0), (fx.wrong_record, 0.0)]
    return make(tmp_path, rollouts, fx.todo_judge(tolerate=(fx.WORD_COUNT,)))


def test_a_sole_positive_that_shaped_the_verifier_needs_a_fresh_confirming_rollout(tmp_path):
    s5, *_ = sole_success(tmp_path, fx.edited(settings={"showWordCount": False}))

    outcome = run(s5)

    assert log(tmp_path)["incidental"] == {"completed": ["0"], "added": ["apps.notes.settings.showWordCount"],
                                           "contributors": ["0"]}  # fmt: skip
    assert (outcome.status, outcome.needs) == ("pending", ("confirm",))
    confirmed = asyncio.run(s5.resume(confirm=[fx.write_rollout(tmp_path / "more", 4, SUCCESS)]))
    assert (confirmed.status, confirmed.label) == ("admitted", "trainable")


def test_a_failed_fresh_confirmation_holds_the_candidate(tmp_path):
    s5, *_ = sole_success(tmp_path, fx.edited(settings={"showWordCount": False}))
    run(s5)

    outcome = asyncio.run(s5.resume(confirm=[fx.write_rollout(tmp_path / "more", 4, fx.untouched)]))

    assert outcome.status == "held" and "confirming" in outcome.reason


def test_a_sole_positive_that_shaped_nothing_needs_no_confirmation(tmp_path):
    s5, *_ = sole_success(tmp_path, None)

    outcome = run(s5)

    assert (outcome.status, outcome.label) == ("admitted", "trainable")
    assert log(tmp_path)["incidental"]["added"] == []
