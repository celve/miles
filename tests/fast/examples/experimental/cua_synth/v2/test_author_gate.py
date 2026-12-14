"""Design §3 S3 and S3.4 on real X11 parity traces: a fixture author reply per app compiles to a verifier that passes
the offline gate, every gate check and static rule fires both ways, and the incidental step allows only what A5 allows.
"""

import asyncio
import copy
import dataclasses
import os
from pathlib import Path

import pytest
from examples.experimental.cua_synth.v2 import gate
from examples.experimental.cua_synth.v2.bundle import Episode
from examples.experimental.cua_synth.v2.frames import Text, load_frames
from examples.experimental.cua_synth.v2.incidental import incidental_step
from examples.experimental.cua_synth.v2.spec import Spec, compile_spec, task_record

from tests.fast.examples.experimental.cua_synth.v2 import author_cases as cases

ROOT = os.environ.get("MOBILEGYM_ROOT", "")
pytestmark = pytest.mark.skipif(not (Path(ROOT) / "bench_env").is_dir(), reason="needs a MobileGym checkout")


def candidate(trace_id, tmp_path, frames=(), reply=None):
    app, fixture, _ = cases.CASES.get(trace_id, (trace_id.split(".")[0], None, ()))
    trace = cases.load(trace_id, tmp_path, frames)
    spec = Spec.from_reply(reply or fixture, app)
    record = task_record(spec, compile_spec(spec, trace.start), trace.record)
    return trace, spec, record


def run_gate(spec, record, start, end):
    return asyncio.run(gate.offline_gate(spec, record, start, end, mobilegym_root=ROOT))


@pytest.mark.parametrize("trace_id", sorted(cases.CASES))
def test_each_parity_apps_fixture_reply_passes_the_offline_gate_on_its_real_trace(trace_id, tmp_path):
    trace, spec, record = candidate(trace_id, tmp_path)

    report = run_gate(spec, record, trace.start, trace.last)

    assert report.passed, report.failed()
    names = [c.name for c in report.checks]
    assert names[:2] == ["start_start", "start_end"]
    assert "probe:forbidden" in names
    # both of the notes settings are required there, so nothing beside them is left to edit
    assert ("probe:collateral" in names) is (trace_id != "notes.list_view_and_count")
    assert {f"probe:{k}:0" for k in ("wrong_value", "partial")} <= set(names)
    assert sum(n.startswith("malformed:") for n in names) >= 10


def test_the_parity_apps_are_all_covered():
    assert {app for app, *_ in cases.CASES.values()} == {"notes", "gallery", "clock", "settings", "contacts"}


@pytest.mark.parametrize("trace_id", ["notes.todo_done", "clock.enable_alarm", "contacts.star", "notes.create"])
def test_a_wrong_record_with_the_same_value_scores_zero(trace_id, tmp_path):
    trace, spec, record = candidate(trace_id, tmp_path)
    probes = {p.name: p for p in gate.probes(spec, trace.start, trace.last, ROOT)}

    score = asyncio.run(gate.state_score(record, trace.start, probes["wrong_record:0"].bundle, mobilegym_root=ROOT))

    assert score == 0.0


def test_the_gate_fails_a_spec_that_leaves_an_explorer_change_unlisted(tmp_path):
    # the explorer also switched the notes view; a spec of the to-do alone forbids that, so its own end scores 0
    trace, spec, record = candidate("notes.todo_done_side_effect", tmp_path, reply=cases.CASES["notes.todo_done"][1])

    report = run_gate(spec, record, trace.start, trace.last)

    assert [c.name for c in report.failed()] == ["start_end"]


def test_the_gate_fails_a_verifier_that_the_start_already_satisfies(tmp_path):
    trace, spec, record = candidate("notes.list_view", tmp_path)
    record = copy.deepcopy(record)
    record["verifier"]["assertions"] = [{"path": "notes.settings", "op": "nonempty"}]

    report = run_gate(spec, record, trace.start, trace.last)

    assert "start_start" in [c.name for c in report.failed()]


def test_the_gate_fails_a_verifier_a_probe_or_malformed_state_passes(tmp_path):
    # a hand-loosened verifier: any value of the view mode and any change in notes
    trace, spec, record = candidate("notes.list_view", tmp_path)
    record = copy.deepcopy(record)
    record["verifier"] = {
        "kind": "assert",
        "assertions": [{"path": "notes.settings.notesViewMode", "op": "changed"}],
        "expected_changes": ["apps.notes", "os"],
    }

    failed = {c.name for c in run_gate(spec, record, trace.start, trace.last).failed()}

    assert {"probe:wrong_value:0", "probe:collateral", "probe:forbidden"} <= failed
    assert "start_end" not in failed


def test_a_malformed_bundle_that_makes_the_verifier_raise_fails_the_gate_without_stopping_it(tmp_path, monkeypatch):
    trace, spec, record = candidate("notes.list_view", tmp_path)
    real = gate.state_score

    async def raising(record, start, end, **kw):
        if end.meta.get("probe") == "no_os":
            raise KeyError("os")
        return await real(record, start, end, **kw)

    monkeypatch.setattr(gate, "state_score", raising)
    report = run_gate(spec, record, trace.start, trace.last)

    assert [c.name for c in report.failed()] == ["malformed:no_os"]
    assert "raised KeyError" in report.failed()[0].detail
    assert len(report.checks) > 10


def test_the_gate_scores_state_alone_whatever_the_episode_ended_with(tmp_path):
    trace, spec, record = candidate("notes.list_view", tmp_path)
    end = trace.last.with_episode(Episode("MAX_STEPS", 20))

    assert run_gate(spec, record, trace.start, end).passed


# ---- static rules ---------------------------------------------------------------------------------------------


def todo_frames(*texts):
    return [cases.frame(0, "待办"), cases.frame(1, *texts)]


@pytest.mark.parametrize(
    "shown, ok",
    [
        (("明天去车站",), True),
        ((Text("明天去车站", (20, 100, 500, 150), truncated=True),), False),
        ((Text("明天去车站", (20, 1250, 500, 1300)),), False),
        ((Text("明天去车站", (-40, 100, 300, 150)),), False),
        (("给妈妈打电话",), False),
    ],
    ids=["shown", "truncated", "below the viewport", "left of it", "absent"],
)
def test_visibility_wants_each_discovered_value_whole_inside_the_viewport(shown, ok, tmp_path):
    trace, spec, _ = candidate("notes.todo_done", tmp_path, todo_frames(*shown))

    check = gate.visibility(spec, trace.start, load_frames(tmp_path / "notes.todo_done"))

    assert check.ok is ok, check


@pytest.mark.parametrize("shown, ok", [(("给妈妈打电话",), True), (("明天去车站",), False)])
def test_visibility_looks_for_a_discovered_value_as_the_start_state_holds_it(shown, ok, tmp_path):
    reply = cases.reply(
        "Name the view after the second to-do",
        [{"class": "required", "path": "notes.settings.notesViewMode", "entity": "field",
          "value": {"discovered": "apps:notes.todos[id=xt_2].text"}}],
    )  # fmt: skip
    trace, spec, _ = candidate("notes.list_view", tmp_path, [cases.frame(0, *shown)], reply=reply)

    assert gate.visibility(spec, trace.start, load_frames(tmp_path / "notes.list_view")).ok is ok


def test_seeded_items_must_be_shown():
    frames = [cases.frame(0, "Weekly report", "Dentist")]

    assert gate.seeded_shown(["Weekly report"], frames).ok
    assert not gate.seeded_shown(["Weekly report", "Gym"], frames).ok


def test_seed_texts_name_each_seeded_row_and_string():
    patches = [{"apps": {"notes": {"todos": [{"id": "s1", "text": "Gym", "completed": False}], "title": "Plan"}}}]

    assert gate.seed_texts(patches) == ["Gym", "Plan"]


def test_the_trimmed_trajectory_takes_at_most_seventy_percent_of_the_turn_cap(tmp_path):
    trace, spec, _ = candidate("notes.create", tmp_path)

    assert gate.trajectory(14).ok and not gate.trajectory(15).ok
    rules = gate.static_rules(spec, trace, [], masks=cases.masks("notes"), seeded=[])
    assert [c.name for c in rules if not c.ok] == []  # five trimmed steps, no discovered value, nothing seeded
    long = dataclasses.replace(trace, steps=trace.steps * 3)
    assert [c.name for c in gate.static_rules(spec, long, [], seeded=[]) if not c.ok] == ["rule:trajectory"]


# ---- the incidental-field step ----------------------------------------------------------------------------------


def edited(bundle, **settings):
    sources = copy.deepcopy(dict(bundle.sources))
    sources["apps"]["notes"]["settings"].update(settings)
    return dataclasses.replace(bundle, sources=sources)


def test_incidental_fields_come_only_from_completed_successes_that_differ(tmp_path):
    trace, spec, _ = candidate("notes.list_view", tmp_path)
    masks, end = cases.masks("notes"), trace.last
    completed = {"r1": edited(end, showWordCount=False), "r2": end, "held": edited(end, fontSize="large")}

    new, added = incidental_step(spec, trace.start, end, completed, held_out={"held"}, masks=masks)

    assert added == ["apps.notes.settings.showWordCount"]
    assert [e.cls for e in new.entries] == ["required", "incidental"]
    assert new.required() == spec.required()


def test_the_incidental_step_never_loosens_a_required_or_probed_field(tmp_path):
    trace, spec, record = candidate("notes.list_view", tmp_path)
    masks, end = cases.masks("notes"), trace.last
    probed = gate.probes(spec, trace.start, end, ROOT)
    protected = [t for p in probed for t in p.targets]
    collateral = next(p for p in probed if p.name == "collateral")
    completed = {"r1": edited(end, notesViewMode="grid"), "r2": collateral.bundle}

    _, added = incidental_step(spec, trace.start, end, completed, held_out=(), masks=masks, protected=protected)

    assert added == []
    _, unprotected = incidental_step(spec, trace.start, end, {"r2": collateral.bundle}, held_out=(), masks=masks)
    assert unprotected == list(collateral.targets)


def test_an_incidental_field_lets_the_success_that_differs_pass_and_the_probes_still_fail(tmp_path):
    trace, spec, _ = candidate("notes.list_view", tmp_path)
    other = edited(trace.last, showWordCount=False)
    new, _ = incidental_step(spec, trace.start, trace.last, {"r1": other}, held_out=(), masks=cases.masks("notes"))
    record = task_record(new, compile_spec(new, trace.start), trace.record)

    assert asyncio.run(gate.state_score(record, trace.start, other, mobilegym_root=ROOT)) == 1.0
    assert run_gate(new, record, trace.start, trace.last).passed
