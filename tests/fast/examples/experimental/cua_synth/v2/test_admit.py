"""Design §4–§5 and A5 on real r4 traces: S5 judges every end state, repairs only on held-out-safe evidence, and each
admission rule admits or refuses a candidate."""

import asyncio
import json
import os
from pathlib import Path

import pytest
from examples.experimental.cua_synth.calls import read_calls
from examples.experimental.cua_synth.v2 import admit as admit_mod
from examples.experimental.cua_synth.v2 import tries
from examples.experimental.cua_synth.v2.admit import S5, load_rollouts
from examples.experimental.cua_synth.v2.author import describe
from examples.experimental.cua_synth.v2.bundle import Trace
from examples.experimental.cua_synth.v2.diff import diff, material
from examples.experimental.cua_synth.v2.judge import Judge
from examples.experimental.cua_synth.v2.repair import Repairer
from examples.experimental.cua_synth.v2.spec import Spec, SpecError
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


def make(tmp_path, rollouts, judge_answer, *, spec=None, repairs=(), rounds=2, trace_id="notes.todo_done", masks=None,
         other_reset=(), frame_set="key"):  # fmt: skip
    """An S5 over ``rollouts`` (``(edit, reward, actor)``), the ones in ``other_reset`` run from a later reset, with the
    fixture judge and the repair replies in order."""
    explorer = cases.write_trace(trace_id, tmp_path / "explorer")
    folder = tmp_path / "cand" / "rollouts"
    for n, (edit, reward, *actor) in enumerate(rollouts):
        fx.write_rollout(folder, n, edit, trace_id=trace_id, reward=reward, actor=actor[0] if actor else "policy",
                         reset=fx.other_reset if n in other_reset else None)  # fmt: skip
    replies = iter(repairs)
    judge_gen, judge_chat = fx.generator(judge_answer, tmp_path / "calls.jsonl", "glm-judge")
    repair_gen, repair_chat = fx.generator(lambda body, images: next(replies), tmp_path / "calls.jsonl", "glm-judge")
    s5 = S5(
        spec or todo_spec(),
        explorer,
        load_rollouts(folder),
        Judge(judge_gen, family="glm", author_family="qwen", frame_set=frame_set),
        Repairer(repair_gen, family="glm"),
        masks or cases.masks(trace_id.split(".")[0]),
        label=tries.label,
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


def test_a_saved_spec_naming_a_text_the_try_wrote_midway_as_a_label_is_refused_on_entry(tmp_path):
    explorer = cases.write_trace("notes.create", tmp_path / "explorer")
    end = Trace.load(explorer).last
    note = next(r for r in end.sources["apps"]["notes"]["notes"] if r["title"] == "Groceries")
    note["content"] = "coffee"
    end.save(explorer / "end.json.gz")
    spec = Spec.from_reply(cases.reply('Add a note titled "Groceries" that says "milk"', [
        {"class": "required", "path": "notes.notes", "entity": "new_row", "field": "title", "value": {"target": "Groceries"}},
        {"class": "incidental", "path": "notes.notes", "entity": "new_row", "field": "content"},
    ], [{"text": "Groceries", "entry": 0}]), "notes")  # fmt: skip
    judge_gen, _ = fx.generator(lambda body, images: {}, tmp_path / "calls.jsonl", "glm-judge")

    with pytest.raises(SpecError, match=r"\['milk'\] are bound to no entry"):
        S5(spec, explorer, [], Judge(judge_gen, family="glm", author_family="qwen"), Repairer(judge_gen, family="glm"),
           cases.masks("notes"), label=tries.label, mobilegym_root=ROOT)  # fmt: skip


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


def new_note_judge(tmp_path):
    """Completed only for the explorer's Groceries note, whole, with nothing else changed but the view mode."""
    explorer = cases.load("notes.create", tmp_path / "x", ()).last.sources["apps"]["notes"]["notes"]
    fields = set(next(r for r in explorer if r["title"] == "Groceries"))

    def judge(body, images):
        rows = [c["after"] for c in body["changes"] if c["path"] != fx.VIEW_MODE]
        [row] = rows if len(rows) == 1 else [None]
        done = isinstance(row, dict) and set(row) == fields and (row["title"], row["content"]) == ("Groceries", "milk")
        return {"verdict": "completed" if done else "failed", "reason": "the app fills the new note's other fields"}

    return judge


def test_a_new_rows_unlisted_or_unset_field_stays_a_control_the_judge_is_never_asked_about(tmp_path):
    judge = new_note_judge(tmp_path)
    spec = Spec.from_reply(cases.CASES["notes.create"][1], "notes")
    # a completed rollout that also switches the view makes S5 accept it as incidental and build the probes again
    card, listed = (fx.edited(settings={"notesViewMode": v}) for v in ("card", "list"))
    rollouts = [(card, 1.0), (listed, 1.0), (None, 1.0), (None, 1.0)]
    s5, _, _ = make(tmp_path, rollouts, judge, spec=spec, trace_id="notes.create", rounds=0)

    outcome = run(s5)

    assert outcome.status != "dropped", outcome.reason
    record = log(tmp_path)
    assert record["incidental"]["added"]
    unjudged = ["probe:collateral_new_row:0", "probe:unset_new_row:0"]
    assert [s["id"] for s in record["unjudged"]] == unjudged
    assert not any(s["id"] in unjudged for s in record["states"])
    controls = {c.id: c for c in s5.controls}
    for name in unjudged:
        score = asyncio.run(admit_mod.gate.state_score(s5.record, controls[name].start, controls[name].end,
                                                       mobilegym_root=ROOT))  # fmt: skip
        assert score == 0.0, name


def test_a_new_row_emptied_of_the_key_it_is_named_by_is_an_unjudged_control_and_its_other_probes_are_judged(tmp_path):
    title = {"class": "required", "path": "notes.notes", "entity": "new_row", "field": "title",
             "key": {"title": "Groceries"}, "value": {"target": "Groceries"}}  # fmt: skip
    content = {"class": "required", "path": "notes.notes", "entity": "new_row", "field": "content",
               "value": {"target": "milk"}}  # fmt: skip
    literals = [{"text": "Groceries", "entry": 0}, {"text": "milk", "entry": 1}]
    spec = Spec.from_reply(cases.reply('Add a note titled "Groceries" that says "milk"', [title, content], literals), "notes")
    s5, _, _ = make(tmp_path, [(None, 1.0)] * 4, new_note_judge(tmp_path), spec=spec, trace_id="notes.create", rounds=0)

    outcome = run(s5)

    assert outcome.status != "dropped", outcome.reason
    record = log(tmp_path)
    judged = {s["id"] for s in record["states"]}
    assert "probe:partial:0" in [s["id"] for s in record["unjudged"]] and "probe:partial:0" not in judged
    assert {"probe:partial:1", "probe:wrong_value:0"} <= judged
    assert "probe:partial:0" in [c.id for c in s5.controls]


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
    # with no explorer probe, only rollouts can be the failure; the held-out negative is checked on its own

    async def no_probes(self, spec):
        return None

    monkeypatch.setattr(admit_mod.S5, "_add_probes", no_probes)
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
    "rollouts, reason",
    [
        # no success either way, the solver's included: held for that, not for the can't-tell
        (
            [
                (fx.wrong_record, 0.0),
                (fx.untouched, 0.0),
                (fx.edited(todos={"xt_2": True}, stamp=7), 0.0),
                (fx.untouched, 0.0, "solver"),
            ],
            "no eligible",
        ),
        # 3 or 4 successes: trainable or easy
        (
            [(None, 1.0), (SUCCESS, 1.0), (fx.edited(stamp=7), 1.0), (fx.edited(stamp=8), 1.0)],
            "can't-tell on policy:2",
        ),
    ],
    ids=["cannot change admission", "could change the label"],
)
def test_one_cant_tell_is_allowed_only_when_it_cannot_change_admission_or_the_label(rollouts, reason, tmp_path):
    s5, *_ = make(tmp_path, rollouts, fx.todo_judge(overrides=cant_tell_on(7)))

    outcome = run(s5)

    assert outcome.status == "held" and reason in outcome.reason, outcome.reason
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


def test_successes_from_other_resets_add_no_incidental_field(tmp_path):
    rollouts = [(None, 1.0), (fx.wrong_record, 0.0), (fx.untouched, 0.0), (SUCCESS, 1.0), (None, 1.0)]
    s5, *_ = make(tmp_path, rollouts, fx.todo_judge(), other_reset={0, 1, 2, 3, 4})

    outcome = run(s5)

    assert outcome.status == "admitted"
    assert log(tmp_path)["incidental"]["completed"] and log(tmp_path)["incidental"]["added"] == []
    assert outcome.spec.entries == todo_spec().entries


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
        "policy:1",
        "negative:wrong_record:0",
        "policy:1",
    )
    assert seen["completed"] == {"0"}
    negative = next(s for s in s5.states if s.id == held["negative"])
    assert set(negative.targets) <= seen["protected"]
    assert outcome.status == "admitted"


def positive_broken_by_repair(tmp_path):
    """The author allowed the word count; the judge objects to it on rollout 1 only, so repair forbids it everywhere."""
    spec = todo_spec(INCIDENTAL_COUNT)
    hidden = fx.edited(settings={"showWordCount": False})
    hidden_again = fx.edited(settings={"showWordCount": False}, stamp=9)
    rollouts = [(hidden, 1.0), (hidden_again, 1.0), (None, 1.0), (fx.wrong_record, 0.0)]

    def objects(body):
        if fx.changes(body).get("notes.todos[id=xt_1].updatedAt") == 9:
            return {"verdict": "failed", "reason": "the word count was hidden"}
        return None

    forbid = entries_with(todo_spec(), {"class": "forbidden", "path": fx.WORD_COUNT})
    judge = fx.todo_judge(tolerate=(fx.WORD_COUNT,), overrides=objects)
    return make(tmp_path, rollouts, judge, spec=spec, repairs=[forbid])


def test_a_held_out_positive_the_repair_breaks_holds_the_candidate(tmp_path):
    s5, _, repair = positive_broken_by_repair(tmp_path)

    outcome = run(s5)

    assert log(tmp_path)["held_out"]["positive"] == "policy:0"
    assert [d["state"] for d in repair.requests[0]["body"]["disagreements"]] == ["policy:1"]
    assert outcome.status == "held" and "held-out rollout policy:0" in outcome.reason


def test_a_held_out_negative_the_repair_relaxes_holds_the_candidate(tmp_path):
    # list view: the only negative is the explorer's own collateral probe, which hides the word count
    stamp = "notes.todos[id=xt_1].updatedAt"
    hidden = fx.edited(settings={"notesViewMode": "list", "showWordCount": False}, stamp=5)
    rollouts = [(hidden, 0.0), (fx.untouched, 0.0), (fx.untouched, 0.0), (fx.untouched, 0.0)]

    def judge(body, images):
        seen = fx.changes(body)
        ok = seen.get("notes.settings.notesViewMode") == "list"
        ok = ok and set(seen) <= {"notes.settings.notesViewMode", fx.WORD_COUNT, stamp}
        # the rollout's screenshots show a reason to hide the count; the probe's bare diff does not
        ok = ok and (fx.WORD_COUNT not in seen or images > 0)
        return {"verdict": "completed" if ok else "failed", "reason": "fixture"}

    app, reply, _ = cases.CASES["notes.list_view"]
    spec = Spec.from_reply(reply, app)
    relax = entries_with(spec, {"class": "incidental", "path": stamp}, {"class": "incidental", "path": fx.WORD_COUNT})
    s5, _, repair = make(tmp_path, rollouts, judge, spec=spec, repairs=[relax], trace_id="notes.list_view")

    outcome = run(s5)

    record = log(tmp_path)
    assert record["held_out"] == {"positive": None, "negative": "negative:collateral", "negative_base": "explorer",
                                  "independent": False}  # fmt: skip
    assert record["incidental"]["added"] == [f"apps.{stamp}"]  # the negative's target is protected
    assert [d["state"] for d in repair.requests[0]["body"]["disagreements"]] == ["policy:0"]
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
        fx.write_rollout(tmp_path / "more", n, edit, actor="solver", record=s5.record)
        for n, edit in ((4, None), (5, fx.untouched))
    ]
    outcome = asyncio.run(s5.resume(solver=solver))

    assert (outcome.status, outcome.label, outcome.successes["solver"]) == ("admitted", "reserve", 1)
    assert len(repair.requests) == 1


# ---- the sole positive ------------------------------------------------------------------------------------------


def sole_success(tmp_path, first):
    rollouts = [(first, 0.0), (fx.wrong_record, 0.0), (fx.untouched, 0.0), (fx.wrong_record, 0.0)]
    return make(tmp_path, rollouts, fx.todo_judge(tolerate=(fx.VIEW_MODE,)))


LIST_VIEW = fx.edited(settings={"notesViewMode": "list"})


def test_a_sole_positive_that_shaped_the_verifier_needs_a_fresh_confirming_rollout(tmp_path):
    s5, *_ = sole_success(tmp_path, LIST_VIEW)

    outcome = run(s5)

    assert log(tmp_path)["incidental"] == {"completed": ["0"], "added": ["apps.notes.settings.notesViewMode"],
                                           "contributors": ["0"], "reset_noise": {}}  # fmt: skip
    assert (outcome.status, outcome.needs) == ("pending", ("confirm",))
    confirmed = asyncio.run(s5.resume(confirm=[fx.write_rollout(tmp_path / "more", 4, SUCCESS, record=s5.record)]))
    assert (confirmed.status, confirmed.label) == ("admitted", "trainable")


def test_a_failed_fresh_confirmation_holds_the_candidate(tmp_path):
    s5, *_ = sole_success(tmp_path, LIST_VIEW)
    run(s5)

    outcome = asyncio.run(s5.resume(confirm=[fx.write_rollout(tmp_path / "more", 4, fx.untouched, record=s5.record)]))

    assert outcome.status == "held" and "confirming" in outcome.reason


def test_a_sole_positive_that_shaped_nothing_needs_no_confirmation(tmp_path):
    s5, *_ = sole_success(tmp_path, None)

    outcome = run(s5)

    assert (outcome.status, outcome.label) == ("admitted", "trainable")
    assert log(tmp_path)["incidental"]["added"] == []


# ---- round 1 regressions ------------------------------------------------------------------------------------------


def test_a_negative_that_coincides_with_an_explorer_probe_withholds_that_probe_by_identity(tmp_path):
    # every success equals the explorer's end, so the negative can only be the explorer's own wrong-record probe
    def wrong_record_looks_fine(body):
        seen = fx.changes(body)
        if seen.get(fx.OTHER) is True and fx.DONE not in seen:
            return {"verdict": "completed", "reason": "a to-do is ticked"}
        return None

    rollouts = [(None, 1.0), (None, 1.0), (fx.untouched, 0.0), (fx.untouched, 0.0)]
    s5, _, repair = make(tmp_path, rollouts, fx.todo_judge(overrides=wrong_record_looks_fine), repairs=[KEEP] * 2)

    outcome = run(s5)

    assert repair.requests == []
    record = log(tmp_path)["held_out"]
    assert record["negative"] == "negative:wrong_record:0" and record["independent"] is False
    assert outcome.status == "held" and "negative:wrong_record:0" in outcome.reason


def test_a_negative_is_built_distinct_from_every_explorer_probe_where_a_base_allows(tmp_path):
    rollouts = [(None, 1.0), (SUCCESS, 1.0), (fx.wrong_record, 0.0), (fx.untouched, 0.0)]
    s5, *_ = make(tmp_path, rollouts, fx.todo_judge())

    outcome = run(s5)

    record = log(tmp_path)["held_out"]
    assert (record["negative_base"], record["independent"]) == ("policy:1", True)
    assert outcome.status == "admitted"


def test_a_single_win_on_the_alarm_task_runs_to_a_decision(tmp_path):
    app, reply, _ = cases.CASES["clock.enable_alarm"]
    mirror = 'services.alarm_manager.alarms["com.android.deskclock:a2"]'
    seen = {"clock.alarms[id=a2].enabled": True}
    rollouts = [(None, 1.0), (fx.untouched, 0.0), (fx.untouched, 0.0), (fx.untouched, 0.0)]
    s5, *_ = make(tmp_path, rollouts, fx.explorer_judge(seen, tolerate=(mirror,)), spec=Spec.from_reply(reply, app),
                  trace_id="clock.enable_alarm")  # fmt: skip

    outcome = run(s5)

    assert (outcome.status, outcome.label) == ("admitted", "trainable")


def test_an_original_control_never_passes_after_a_repair(tmp_path):
    # the judge accepts ticking another to-do too; a repair allowing it would let the original collateral probe pass
    rollouts = [(None, 1.0), (SUCCESS, 1.0), (fx.wrong_record, 0.0), (fx.untouched, 0.0)]
    allow = entries_with(todo_spec(), {"class": "incidental", "path": fx.OTHER})
    s5, _, repair = make(tmp_path, rollouts, fx.todo_judge(tolerate=(fx.OTHER,)), repairs=[allow, allow])

    outcome = run(s5)

    assert len(repair.requests) == 2
    assert all(r["controls"] == ["probe:collateral"] for r in log(tmp_path)["repairs"])
    assert outcome.status == "dropped"


def test_a_cant_tell_whose_other_answer_would_disagree_holds_the_candidate(tmp_path):
    rollouts = [(None, 1.0), (SUCCESS, 1.0), (fx.edited(stamp=7), 1.0), (fx.wrong_record, 0.0)]
    s5, *_ = make(tmp_path, rollouts, fx.todo_judge(overrides=cant_tell_on(7)))

    outcome = run(s5)

    assert outcome.status == "held" and "can't-tell on policy:2" in outcome.reason


def test_an_instruction_flag_on_a_state_judged_late_drops_the_candidate(tmp_path):
    def flag_the_negative(body):
        seen = fx.changes(body)
        if seen.get(fx.OTHER) is True and seen.get("notes.todos[id=xt_1].updatedAt") == 1797273300000:
            return {"verdict": "failed", "reason": "which to-do?", "instruction": "not_visible"}
        return None

    rollouts = [(None, 1.0), (SUCCESS, 1.0), (fx.wrong_record, 0.0), (fx.untouched, 0.0)]
    s5, *_ = make(tmp_path, rollouts, fx.todo_judge(overrides=flag_the_negative))

    outcome = run(s5)

    assert outcome.status == "dropped" and "not_visible on negative:" in outcome.reason


def test_a_confirmation_must_be_a_new_episode_on_the_final_verifier(tmp_path):
    s5, *_ = sole_success(tmp_path, LIST_VIEW)
    run(s5)

    with pytest.raises(ValueError, match="already"):
        asyncio.run(s5.resume(confirm=[s5.rollouts[0]]))
    with pytest.raises(ValueError, match="verifier"):
        asyncio.run(s5.resume(confirm=[fx.write_rollout(tmp_path / "more", 4, SUCCESS)]))


@pytest.mark.parametrize("rounds", [-1, 3])
def test_the_repair_cap_is_at_most_two(rounds, tmp_path):
    with pytest.raises(ValueError, match="rounds"):
        make(tmp_path, [(None, 1.0)], fx.todo_judge(), rounds=rounds)


def test_a_verifier_error_holds_the_candidate_and_is_not_a_failure(tmp_path, monkeypatch):
    real = admit_mod.gate.state_score

    async def raising(record, start, end, **kw):
        if end.sources["apps"]["notes"]["settings"].get("showWordCount") is False:
            raise KeyError("showWordCount")
        return await real(record, start, end, **kw)

    monkeypatch.setattr(admit_mod.gate, "state_score", raising)
    rollouts = [(None, 1.0), (SUCCESS, 1.0), (fx.edited(settings={"showWordCount": False}), 0.0), (fx.untouched, 0.0)]
    s5, *_ = make(tmp_path, rollouts, fx.todo_judge())

    outcome = run(s5)

    assert outcome.status == "held" and "KeyError" in outcome.reason
    states = {s["id"]: s for s in log(tmp_path)["states"]}
    assert states["policy:2"]["score"] is None and states["policy:2"]["eligible"] is True


# ---- round 2 regressions ------------------------------------------------------------------------------------------


def stamps_masked():
    body = cases.masks("notes").to_dict()
    body["patterns"].append(["apps", ["notes", "todos", ["id", "*"], "updatedAt"]])
    return admit_mod.Masks.from_dict(body)


def test_held_out_evidence_is_what_repair_sees_not_the_raw_state(tmp_path):
    # with stamps masked, every success shows the explorer's diff, and every negative an explorer probe's
    def wrong_record_looks_fine(body):
        seen = fx.changes(body)
        if seen.get(fx.OTHER) is True and fx.DONE not in seen:
            return {"verdict": "completed", "reason": "a to-do is ticked"}
        return None

    rollouts = [(None, 1.0), (SUCCESS, 1.0), (fx.untouched, 0.0), (fx.untouched, 0.0)]
    s5, _, repair = make(tmp_path, rollouts, fx.todo_judge(overrides=wrong_record_looks_fine), repairs=[KEEP] * 2,
                         masks=stamps_masked())  # fmt: skip

    outcome = run(s5)

    assert repair.requests == []
    held = log(tmp_path)["held_out"]
    assert (held["positive"], held["independent"]) == (None, False)
    assert outcome.status == "held"


def test_a_blind_positive_is_reserved_among_initial_false_negatives(tmp_path):
    hidden = fx.edited(settings={"notesViewMode": "list"})
    rollouts = [(hidden, 0.0), (fx.edited(settings={"notesViewMode": "list"}, stamp=9), 0.0), (fx.wrong_record, 0.0),
                (fx.untouched, 0.0)]  # fmt: skip
    s5, *_ = make(tmp_path, rollouts, fx.todo_judge(tolerate=(fx.VIEW_MODE,)))

    outcome = run(s5)

    record = log(tmp_path)
    assert record["held_out"]["positive"] == "policy:0"
    assert record["incidental"]["completed"] == ["1"] and f"apps.{fx.VIEW_MODE}" in record["incidental"]["added"]
    assert (outcome.status, outcome.successes["policy"]) == ("admitted", 2)


def test_held_out_evidence_is_scored_once_against_the_final_verifier(tmp_path, monkeypatch):
    scored = []
    real = admit_mod.gate.state_score

    async def spy(record, start, end, **kw):
        scored.append((end, json.dumps(record["verifier"], sort_keys=True)))
        return await real(record, start, end, **kw)

    monkeypatch.setattr(admit_mod.gate, "state_score", spy)
    s5, _, repair = positive_broken_by_repair(tmp_path)

    run(s5)

    [held] = [s for s in s5.states if s.id == "policy:0"]
    assert len(repair.requests) == 1
    assert [verifier for end, verifier in scored if end is held.end] == [
        json.dumps(s5.record["verifier"], sort_keys=True)
    ]


def test_a_short_solver_batch_holds_the_candidate(tmp_path):
    s5, *_ = loose_word_count(tmp_path, [FORBID])
    assert run(s5).needs == ("solver",)

    outcome = asyncio.run(
        s5.resume(solver=[fx.write_rollout(tmp_path / "more", 4, None, actor="solver", record=s5.record)])
    )

    assert outcome.status == "held" and "1 of 2 valid attempts" in outcome.reason


def test_a_missing_confirmation_holds_the_candidate(tmp_path):
    s5, *_ = sole_success(tmp_path, LIST_VIEW)
    assert run(s5).needs == ("confirm",)

    outcome = asyncio.run(s5.resume(confirm=[]))

    assert outcome.status == "held" and "confirming" in outcome.reason


# ---- round 3 regressions ------------------------------------------------------------------------------------------


def test_another_final_answer_does_not_make_held_out_evidence_independent(tmp_path):
    # the answer never reaches repair, so a success differing from the explorer's end only by its answer is its alias
    def wrong_record_looks_fine(body):
        seen = fx.changes(body)
        if seen.get(fx.OTHER) is True and fx.DONE not in seen:
            return {"verdict": "completed", "reason": "a to-do is ticked"}
        return None

    rollouts = [(fx.answered("I marked it done."), 1.0), (None, 1.0), (fx.untouched, 0.0), (fx.untouched, 0.0)]
    s5, _, repair = make(tmp_path, rollouts, fx.todo_judge(overrides=wrong_record_looks_fine), repairs=[KEEP] * 2)

    outcome = run(s5)

    held = log(tmp_path)["held_out"]
    assert (held["positive"], held["independent"]) == (None, False)
    assert repair.requests == []
    assert outcome.status == "held"


def test_probes_that_render_alike_are_kept_apart_for_scoring(tmp_path):
    # with the settings masked, the wrong value and the undone change both render as no change, but score apart
    body = cases.masks("notes").to_dict()
    body["patterns"].append(["apps", ["notes", "settings", "notesViewMode"]])
    app, reply, _ = cases.CASES["notes.list_view"]
    s5, *_ = make(tmp_path, [(None, 1.0)], fx.todo_judge(), spec=Spec.from_reply(reply, app),
                  trace_id="notes.list_view", masks=admit_mod.Masks.from_dict(body))  # fmt: skip

    run(s5)

    assert {"probe:wrong_value:0", "probe:partial:0"} <= {s.id for s in s5.states}


# ---- round 4 regressions ------------------------------------------------------------------------------------------


def test_a_negative_never_renders_as_the_explorers_change(tmp_path):
    # with the word count masked, the collateral probe shows the explorer's own change, which every packet carries
    stamp, view = "notes.todos[id=xt_1].updatedAt", "notes.settings.notesViewMode"
    body = cases.masks("notes").to_dict()
    body["patterns"].append(["apps", ["notes", "settings", "showWordCount"]])
    extra = fx.edited(settings={"notesViewMode": "list", "showWordCount": False}, stamp=5)

    def judge(body, images):
        seen = fx.changes(body)
        ok = seen.get(view) == "list" and set(seen) <= {view, stamp}
        return {"verdict": "completed" if ok else "failed", "reason": "fixture"}

    app, reply, _ = cases.CASES["notes.list_view"]
    rollouts = [(extra, 0.0), (fx.untouched, 0.0), (fx.untouched, 0.0), (fx.untouched, 0.0)]
    s5, _, repair = make(tmp_path, rollouts, judge, spec=Spec.from_reply(reply, app), trace_id="notes.list_view",
                         masks=admit_mod.Masks.from_dict(body), repairs=[KEEP] * 2)  # fmt: skip

    run(s5)

    held = log(tmp_path)["held_out"]
    assert (held["negative"], held["independent"]) == ("negative:forbidden", False)
    negative = next(s for s in s5.states if s.id == held["negative"])
    assert all(r["body"]["explorer_changes"] != json.loads(s5._ev(negative)) for r in repair.requests)


@pytest.mark.parametrize("frame_set", ["key", "context"])
def test_s5_shows_the_judge_the_frames_of_its_frozen_frame_set(tmp_path, frame_set):
    from examples.experimental.cua_synth.v2.judge import frame_paths

    s5, _, _ = make(tmp_path, [(None, 1.0)], fx.todo_judge(), frame_set=frame_set)
    rollout = s5.rollouts[0]
    for n in range(12):
        (rollout.trace_dir / "frames" / f"{n}.png").write_bytes(fx.PNG)

    shown = s5._rollout_state(rollout, "policy").frames

    assert shown == frame_paths(rollout.trace, rollout.trace_dir, s5.masks, frame_set)
    assert len(shown) == (2 if frame_set == "key" else 6)


def test_a_probe_and_the_negative_it_serves_as_are_one_cant_tell(tmp_path):
    def answer(body, images):
        seen = fx.changes(body)
        if not images and seen.get(fx.OTHER) is True and fx.DONE not in seen:
            return {"verdict": "cant_tell", "reason": "no title says which to-do changed"}
        return fx.todo_judge()(body, images)

    s5, *_ = make(tmp_path, [(None, 1.0), (None, 1.0), (fx.untouched, 0.0), (fx.untouched, 0.0)], answer)

    outcome = run(s5)

    unsure = [s for s in log(tmp_path)["states"] if s["judge"]["verdict"] == "cant_tell"]
    assert [s["id"] for s in unsure] == ["probe:wrong_record:0", "negative:wrong_record:0"]
    assert len({s["judge"]["digest"] for s in unsure}) == 1
    assert "can't-tell on probe:wrong_record:0, negative:wrong_record:0" in outcome.reason


def test_a_one_setting_task_keeps_a_failure_besides_the_negatives_alias(tmp_path):
    trace_id = "settings.bluetooth_off"
    app, reply, _ = cases.CASES[trace_id]
    explorer = cases.load(trace_id, tmp_path / "trace")
    changed = {describe(c)["path"]: describe(c)["after"]
               for c in material(diff(explorer.start, explorer.last), cases.masks(app))}  # fmt: skip
    rollouts = [(None, 1.0), (None, 1.0), (fx.untouched, 0.0)]
    s5, *_ = make(tmp_path, rollouts, fx.explorer_judge(changed), spec=Spec.from_reply(reply, app), trace_id=trace_id,
                  masks=cases.masks(app))  # fmt: skip

    outcome = run(s5)

    states = {s["id"]: s for s in log(tmp_path)["states"]}
    assert states["probe:collateral"]["mutations"] != states["probe:forbidden"]["mutations"]
    assert log(tmp_path)["held_out"]["negative"] == "negative:collateral"
    assert outcome.status == "admitted", outcome.reason
