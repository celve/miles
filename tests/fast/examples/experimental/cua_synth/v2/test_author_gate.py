"""Design §3 S3 and S3.4 on real X11 parity traces: a fixture author reply per app compiles to a verifier that passes
the offline gate, every gate check and static rule fires both ways, and the incidental step allows only what A5 allows.
"""

import asyncio
import copy
import dataclasses
import json
import os
from pathlib import Path

import pytest
from examples.experimental.browser_page.recipes.mobilegym.mobilegym_synth import resolve
from examples.experimental.cua_synth.v2 import gate
from examples.experimental.cua_synth.v2.bundle import Episode
from examples.experimental.cua_synth.v2.diff import Masks
from examples.experimental.cua_synth.v2.frames import Text, holds, load_frames
from examples.experimental.cua_synth.v2.incidental import incidental_step
from examples.experimental.cua_synth.v2.spec import Spec, SpecError, compile_spec, label_texts, task_record

from tests.fast.examples.experimental.cua_synth.v2 import author_cases as cases
from tests.fast.examples.experimental.cua_synth.v2 import s5_cases

ROOT = os.environ.get("MOBILEGYM_ROOT", "")
pytestmark = pytest.mark.skipif(not (Path(ROOT) / "bench_env").is_dir(), reason="needs a MobileGym checkout")


def candidate(trace_id, tmp_path, frames=(), reply=None):
    app, fixture, _ = cases.CASES.get(trace_id, (trace_id.split(".")[0], None, ()))
    trace = cases.load(trace_id, tmp_path, frames)
    spec = Spec.from_reply(reply or fixture, app)
    record = task_record(spec, compile_spec(spec, trace.start, trace.last), trace.record)
    return trace, spec, record


def run_gate(spec, record, start, end):
    return asyncio.run(gate.offline_gate(spec, record, start, end, mobilegym_root=ROOT))


@pytest.mark.parametrize("trace_id", sorted(cases.CASES))
def test_each_parity_apps_fixture_reply_passes_the_offline_gate_on_its_real_trace(trace_id, tmp_path):
    trace, spec, record = candidate(trace_id, tmp_path)

    report = run_gate(spec, record, trace.start, trace.last)

    assert report.passed, report.failed()
    detail = {c.name: c.detail for c in report.checks}
    assert list(detail)[:2] == ["start_start", "start_end"]
    for i, _ in enumerate(spec.required()):
        for kind in ("wrong_value", "partial"):
            assert detail[f"probe:{kind}:{i}"] == "scored 0.0, wants 0.0"
        assert detail[f"probe:wrong_record:{i}"].startswith(("scored", "n/a: "))
    assert detail["probe:forbidden"] == "scored 0.0, wants 0.0"
    assert sum(n.startswith("malformed:") for n in detail) >= 10


@pytest.mark.parametrize("trace_id", ["notes.create", "notes.todo_done", "gallery.favorite", "clock.enable_alarm"])
def test_a_verifier_that_passes_everything_fails_every_probe_and_malformed_check(trace_id, tmp_path):
    trace, spec, record = candidate(trace_id, tmp_path)
    everything = [f"apps.{spec.app}", *(f"os.{k}" for k in trace.start.sources["os"])]
    record = {**record, "verifier": {"kind": "assert", "assertions": [{"path": f"{spec.app}.nope", "op": "absent"}],
                                     "expected_changes": everything}}  # fmt: skip

    report = run_gate(spec, record, trace.start, trace.last)

    scored = [c for c in report.checks if c.detail.startswith("scored")]
    probes = [c for c in scored if c.name.startswith("probe:")]
    assert len(probes) >= 4 and not any(c.ok for c in probes)
    # removing the apps tree is a side effect even this verifier does not allow
    assert [c.name for c in scored if c.ok] == ["start_end", "malformed:no_apps", "malformed:apps_a_list"]
    assert sum(c.name.startswith("malformed:") and not c.ok for c in scored) >= 8


def test_the_parity_apps_are_all_covered():
    assert {app for app, *_ in cases.CASES.values()} == {"notes", "gallery", "clock", "settings", "contacts"}


@pytest.mark.parametrize("trace_id", ["notes.todo_done", "clock.enable_alarm", "contacts.star", "notes.create"])
def test_a_wrong_record_with_the_same_value_scores_zero(trace_id, tmp_path):
    trace, spec, record = candidate(trace_id, tmp_path)
    probes = {p.name: p for p in gate.probes(spec, trace.start, trace.last, mobilegym_root=ROOT)}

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

    check = gate.visibility(spec, trace.start, trace.last, load_frames(tmp_path / "notes.todo_done"))

    assert check.ok is ok, check


@pytest.mark.parametrize("shown, ok", [(("给妈妈打电话",), True), (("明天去车站",), False)])
def test_visibility_looks_for_a_discovered_value_as_the_start_state_holds_it(shown, ok, tmp_path):
    reply = cases.reply(
        "Name the view after the second to-do",
        [{"class": "required", "path": "notes.settings.notesViewMode", "entity": "field",
          "value": {"discovered": "apps:notes.todos[id=xt_2].text"}}],
    )  # fmt: skip
    trace, spec, _ = candidate("notes.list_view", tmp_path, [cases.frame(0, *shown)], reply=reply)

    assert gate.visibility(spec, trace.start, trace.last, load_frames(tmp_path / "notes.list_view")).ok is ok


@pytest.mark.parametrize("shown, ok", [(("列表视图",), True), (("网格视图",), False)])
def test_visibility_wants_each_label_the_instruction_quotes_on_screen(shown, ok, tmp_path):
    reply = cases.reply('Switch the notes to list view under "列表视图"', [{"class": "required", "path": "notes.settings.notesViewMode",
                        "entity": "field", "value": {"target": "list"}}])  # fmt: skip
    trace, spec, _ = candidate("notes.list_view", tmp_path, [cases.frame(2, *shown)], reply=reply)

    rules = gate.static_rules(spec, trace, load_frames(tmp_path / "notes.list_view"))

    assert {c.name: c.ok for c in rules}["rule:visibility"] is ok


SLEEP_TIMER = {"class": "required", "path": "spotify.settings.playback.sleepTimer", "entity": "field",
               "value": {"discovered": "apps:sms._temp.pendingTimers.0"}}  # fmt: skip


@pytest.mark.parametrize(
    "shown, ok",
    [
        ((cases.frame(1, "铁路12306"), cases.frame(7, "30")), False),
        ((cases.frame(1, "30 分钟"),), True),
        ((cases.frame(1, ".30", "-30", "20:30", "设置为-30分钟"),), False),
    ],
    ids=["inside a number, and in the app it is set in", "whole, with no other app in front", "inside other numbers"],
)
def test_a_value_read_in_one_app_is_never_found_inside_a_number_or_on_another_apps_screen(shown, ok, tmp_path):
    # LIN-3997's sms30 rehearsal: Spotify is in front at frame 7, where its own sleep-timer option reads "30"
    trace = cases.load("spotify.sms30", tmp_path, list(shown), cases.SMS30)
    spec = Spec.from_reply(
        cases.reply("Set the sleep timer to the minutes the SMS app holds", [SLEEP_TIMER]), "spotify"
    )

    rules = gate.static_rules(spec, trace, load_frames(tmp_path / "spotify.sms30"))

    assert {c.name: c.ok for c in rules}["rule:visibility"] is ok


@pytest.mark.parametrize(
    "text, needle, ok",
    [("铁路12306", "30", False), ("30", "30", True), ("30 分钟", "30", True), ("30.5", "30", False),
     ("1,30", "30", False), (".30", "30", False), ("-30", "30", False), ("20:30", "30", False), ("v30", "30", False),
     ("第30名", "30", True), ("设置为-30分钟", "30", False), ("Room-30", "30", True), ("-30 分钟", "30 分钟", False), ("Gymnastics", "Gym", False), ("Gym day", "Gym", True),
     ("提醒我明天去车站吧", "明天去车站", True)],
)  # fmt: skip
def test_a_text_holds_a_needle_only_as_a_whole_token(text, needle, ok):
    assert holds(text, needle) is ok


def test_a_value_discovered_under_a_quoted_app_key_is_scoped_to_that_app(tmp_path):
    trace = cases.load("spotify.sms30", tmp_path, fixture=cases.SMS30)
    value = {"discovered": 'apps:["sms"]._temp.pendingTimers.0'}
    spec = Spec.from_reply(
        cases.reply("Set the sleep timer to the minutes the SMS app holds", [{**SLEEP_TIMER, "value": value}]),
        "spotify",
    )

    check = gate.visibility(spec, trace.start, trace.last, [cases.frame(7, "30")], {7: "sms"})

    assert check.ok, check


def test_an_integer_seed_must_be_shown_too():
    assert gate.seed_texts([{"apps": {"sms": {"_temp": {"pendingTimers": [30]}, "unread": True}}}]) == ["30"]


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


def ran(trace, ends):
    """Episodes that ran from the explorer's own reset."""
    return {rid: (trace.start, end) for rid, end in ends.items()}


def edited(bundle, **settings):
    sources = copy.deepcopy(dict(bundle.sources))
    sources["apps"]["notes"]["settings"].update(settings)
    return dataclasses.replace(bundle, sources=sources)


def test_incidental_fields_come_only_from_completed_successes_that_differ(tmp_path):
    trace, spec, _ = candidate("notes.list_view", tmp_path)
    masks, end = cases.masks("notes"), trace.last
    completed = {"r1": edited(end, showWordCount=False), "r2": end, "held": edited(end, fontSize="large")}

    new, added, _ = incidental_step(spec, trace.start, end, ran(trace, completed), held_out={"held"}, masks=masks)

    assert added == ["apps.notes.settings.showWordCount"]
    assert [e.cls for e in new.entries] == ["required", "incidental"]
    assert new.required() == spec.required()


def test_a_field_its_reset_seeded_differently_is_reset_noise_never_incidental(tmp_path):
    trace, spec, _ = candidate("notes.list_view", tmp_path)
    start = s5_cases.other_reset(trace.start)
    end = s5_cases.other_reset(edited(trace.last, showWordCount=False))
    root = next(r for r in end.sources["os"]["fileSystem"]["nodes"] if r["id"] == "root")
    root["modifiedAt"] += 1000

    new, added, noise = incidental_step(spec, trace.start, trace.last, {"r1": (start, end)}, held_out=(),
                                        masks=cases.masks("notes"))  # fmt: skip

    assert added == ["apps.notes.settings.showWordCount"]
    assert noise == {"r1": ["os.fileSystem.nodes[id=root].modifiedAt"]}
    assert [e.cls for e in new.entries] == ["required", "incidental"]


def test_a_reset_varying_field_is_refused_even_for_a_rollout_from_the_explorers_reset(tmp_path):
    trace, spec, _ = candidate("notes.list_view", tmp_path)

    def touched(bundle):
        root = next(r for r in bundle.sources["os"]["fileSystem"]["nodes"] if r["id"] == "root")
        root["modifiedAt"] += 1000
        return bundle

    later = (s5_cases.other_reset(trace.start), touched(s5_cases.other_reset(trace.last)))
    same = (trace.start, touched(edited(trace.last, showWordCount=False)))

    new, added, noise = incidental_step(spec, trace.start, trace.last, {"r1": later, "r2": same}, held_out=(),
                                        masks=cases.masks("notes"))  # fmt: skip

    assert added == ["apps.notes.settings.showWordCount"]
    root = "os.fileSystem.nodes[id=root].modifiedAt"
    assert noise == {"r1": [root], "r2": [root]}


def test_the_incidental_step_never_loosens_a_required_or_probed_field(tmp_path):
    trace, spec, record = candidate("notes.list_view", tmp_path)
    masks, end = cases.masks("notes"), trace.last
    probed = gate.probes(spec, trace.start, end, mobilegym_root=ROOT)
    protected = [t for p in probed for t in p.targets]
    collateral = next(p for p in probed if p.name == "collateral")
    completed = {"r1": edited(end, notesViewMode="grid"), "r2": collateral.bundle}

    _, added, _ = incidental_step(
        spec, trace.start, end, ran(trace, completed), held_out=(), masks=masks, protected=protected
    )

    assert added == []
    _, unprotected, _ = incidental_step(
        spec, trace.start, end, ran(trace, {"r2": collateral.bundle}), held_out=(), masks=masks
    )
    assert unprotected == list(collateral.targets)


def test_an_incidental_field_lets_the_success_that_differs_pass_and_the_probes_still_fail(tmp_path):
    trace, spec, _ = candidate("notes.list_view", tmp_path)
    other = edited(trace.last, showWordCount=False)
    new, *_ = incidental_step(
        spec, trace.start, trace.last, ran(trace, {"r1": other}), held_out=(), masks=cases.masks("notes")
    )
    record = task_record(new, compile_spec(new, trace.start, trace.last), trace.record)

    assert asyncio.run(gate.state_score(record, trace.start, other, mobilegym_root=ROOT)) == 1.0
    assert run_gate(new, record, trace.start, trace.last).passed


def test_the_collateral_probe_flips_another_rows_flag_never_its_identity(tmp_path):
    trace = cases.load("wechat.moment_a", tmp_path, (), cases.WECHAT)
    sources = copy.deepcopy(dict(trace.start.sources))
    next(c for c in sources["apps"]["wechat"]["chats"] if c["user"]["name"] == "Boss")["isSticky"] = False
    spec = Spec.model_validate({
        "app": "wechat", "instruction": 'In WeChat, open the chat with "Boss" and turn off the "置顶聊天" option.',
        "entries": [{"class": "required", "path": "wechat.chats", "entity": "row", "key": {"user.name": "Boss"},
                     "field": "isSticky", "value": {"target": False}}],
        "literals": [{"text": "Boss", "entry": 0, "to": "key"}, {"text": "置顶聊天", "entry": 0, "to": "label"}],
        "actor": {"senderId": "xiaoming001"},
    })  # fmt: skip
    end = dataclasses.replace(trace.start, sources=sources)
    probed = {p.name: p for p in gate.probes(spec, trace.start, end, mobilegym_root=ROOT)}
    assert probed["collateral"].values == (("apps.wechat.chats[id=wxid_blank_001].isAlert", False, True),)


def test_the_collateral_probe_passes_over_a_masked_setting(tmp_path):
    trace, spec, _ = candidate("notes.list_view", tmp_path)
    body = cases.masks("notes").to_dict()
    body["patterns"].append(["apps", ["notes", "settings", "showWordCount"]])
    probed = {p.name: p for p in gate.probes(spec, trace.start, trace.last, mobilegym_root=ROOT,
                                             masks=Masks.from_dict(body))}  # fmt: skip
    assert probed["collateral"].missing == "n/a: no forbidden field beside the change"


def test_the_collateral_probe_never_adds_a_member_the_masks_hide(tmp_path):
    trace, spec, _ = candidate("gallery.favorite", tmp_path)
    body = cases.masks("gallery").to_dict()
    body["patterns"].append(["os", ["providers", "media", "favorites"]])
    probed = {p.name: p for p in gate.probes(spec, trace.start, trace.last, mobilegym_root=ROOT,
                                             masks=Masks.from_dict(body))}  # fmt: skip
    assert probed["collateral"].missing == "n/a: no forbidden field beside the change"


def test_partial_leaves_a_new_rows_field_empty_never_missing(tmp_path):
    trace, spec, _ = candidate("notes.create", tmp_path)
    probed = {p.name: p for p in gate.probes(spec, trace.start, trace.last, mobilegym_root=ROOT)}
    assert probed["partial:0"].values[0][1:] == ("Groceries", "")
    assert gate._emptied(True, [], "f") is False and gate._emptied(3, [], "f") == 0
    assert all(gate._emptied(v, [], "f") is gate._NONE for v in ("", 0, 0.0, False, None))
    assert type(gate._emptied(2.5, [], "f")) is float
    assert gate._emptied(["a"], [{"f": ["b"]}], "f") is gate._NONE and gate._emptied(["a"], [{"f": []}], "f") == []


# ---- round 1 regressions: each builds its candidate from a real trace ----------------------------------------


def score(record, trace, end):
    return asyncio.run(gate.state_score(record, trace.start, end, mobilegym_root=ROOT))


def new_note(**fields):
    title = {"class": "required", "path": "notes.notes", "entity": "new_row", "field": "title",
             "value": {"target": "Groceries"}}  # fmt: skip
    return [{**title, **fields}, {"class": "required", "path": "notes.notes", "entity": "new_row", "field": "content",
                                  "value": {"target": "milk"}}]  # fmt: skip


def edited_new_note(trace, **fields):
    sources = copy.deepcopy(dict(trace.last.sources))
    row = next(r for r in sources["apps"]["notes"]["notes"] if r["title"] == "Groceries")
    row.update(fields)
    return dataclasses.replace(trace.last, sources=sources)


@pytest.mark.parametrize("forbid", [False, True], ids=["unlisted", "explicitly forbidden"])
def test_a_new_rows_other_fields_keep_the_explorers_values(forbid, tmp_path):
    extra = [{"class": "forbidden", "path": "notes.notes", "entity": "new_row", "field": "folderId"}] if forbid else []
    literals = [{"text": "Groceries", "entry": 0}, {"text": "milk", "entry": 1}]
    reply = cases.reply('Add a note titled "Groceries" that says "milk"', new_note() + extra, literals)
    trace, spec, record = candidate("notes.create", tmp_path, reply=reply)

    assert score(record, trace, edited_new_note(trace, folderId="call")) == 0.0
    report = run_gate(spec, record, trace.start, trace.last)
    assert report.passed, report.failed()
    assert {c.name: c.detail for c in report.checks}["probe:collateral_new_row:0"] == "scored 0.0, wants 0.0"


@pytest.mark.parametrize(
    "extra, error",
    [
        ([{"class": "incidental", "path": "notes.settings"}], "not a container"),
        ([{"class": "forbidden", "path": "notes.settings"}], "overlap"),
        ([{"class": "incidental", "path": "notes.settings.notesViewMode"}], "overlap"),
    ],
)
def test_an_incidental_container_and_overlapping_entries_are_refused(extra, error, tmp_path):
    view = {"class": "required", "path": "notes.settings.notesViewMode", "value": {"target": "list"}}

    with pytest.raises(SpecError, match=error):
        candidate("notes.list_view", tmp_path, reply=cases.reply("Show the notes as a single list", [view, *extra]))


@pytest.mark.parametrize(
    "instruction, literals, error",
    [
        ('Add a note titled "Medication" that says "milk"', [("Medication", 0), ("milk", 1)], "never states"),
        ('Add a note titled Medication that says "milk"', [("milk", 1)], "never states"),
        ('Add a note titled "Groceries" that says "milk" by 5:00', [("Groceries", 0), ("milk", 1)], "bound to no"),
        ('Add a note titled "Groceries" that says "milk" by 5:00', [("Groceries", 0), ("milk", 1), ("5:00", 1)],
         "does not state"),
    ],
)  # fmt: skip
def test_instruction_literals_must_state_what_they_bind(instruction, literals, error, tmp_path):
    bindings = [{"text": text, "entry": entry} for text, entry in literals]

    with pytest.raises(SpecError, match=error):
        candidate("notes.create", tmp_path, reply=cases.reply(instruction, new_note(), bindings))


@pytest.mark.parametrize("overwritten", [False, True], ids=["kept to the end", "overwritten before the end"])
def test_a_text_the_try_writes_is_never_a_label(overwritten, tmp_path):
    title, content = new_note()
    reply = cases.reply('Add a note titled "Groceries" that says "milk"', [title, {**content, "class": "incidental", "value": None}],
                        [{"text": "Groceries", "entry": 0}])  # fmt: skip
    trace = cases.load("notes.create", tmp_path, [cases.frame(6, "Groceries", "milk")])
    end = edited_new_note(trace, content="coffee") if overwritten else trace.last
    spec = Spec.from_reply(reply, "notes")

    assert "milk" not in label_texts(spec, trace.start, end, trace.steps)
    with pytest.raises(SpecError, match=r"\['milk'\] are bound to no entry"):
        compile_spec(spec, trace.start, end, trace.steps)
    if overwritten:  # a record saved before the steps were checked is refused again by the gate
        record = task_record(spec, compile_spec(spec, trace.start, end), trace.record)
        with pytest.raises(SpecError, match="milk"):
            asyncio.run(gate.offline_gate(spec, record, trace.start, end, mobilegym_root=ROOT, during=trace.steps))


def test_a_label_never_stands_for_a_rows_key(tmp_path):
    _, good, _ = cases.CASES["notes.todo_done"]
    reply = cases.reply('In "待办", tick off the item', [e.model_dump(by_alias=True) for e in good.entries],
                        [{"text": "待办", "entry": 0, "to": "key"}])  # fmt: skip

    with pytest.raises(SpecError, match="never names by its key"):
        candidate("notes.todo_done", tmp_path, reply=reply)


@pytest.mark.parametrize("key_text, ok", [("5:00", True), ("05:00", True), ("6:00", False)])
def test_a_rows_key_literal_must_read_as_its_key(key_text, ok, tmp_path):
    entry = {"class": "required", "path": "clock.alarms", "entity": "row", "key": {"hour": 5, "minute": 0},
             "field": "enabled", "value": {"target": True}}  # fmt: skip
    mirror = {"class": "incidental", "source": "os", "path": cases.ALARM_MIRROR.format("a2")}
    reply = cases.reply(
        f"Turn on the {key_text} alarm", [entry, mirror], [{"text": key_text, "entry": 0, "to": "key"}]
    )

    if ok:
        candidate("clock.enable_alarm", tmp_path, reply=reply)
    else:
        with pytest.raises(SpecError, match="does not state the key"):
            candidate("clock.enable_alarm", tmp_path, reply=reply)


@pytest.mark.parametrize(
    "entry, error",
    [
        ({"entity": "row", "path": "notes.todos", "key": {"id": "xt_1"}, "field": "completed"}, "natural key"),
        ({"entity": "field", "path": "notes.todos[id=xt_1].completed"}, "selects no row"),
        ({"entity": "field", "path": ""}, "names a path"),
    ],
)
def test_a_row_is_never_named_by_its_generated_id(entry, error, tmp_path):
    entry = {"class": "required", "value": {"target": True}, **entry}

    with pytest.raises(SpecError, match=error):
        candidate("notes.todo_done", tmp_path, reply=cases.reply("Tick off the first to-do", [entry]))


@pytest.mark.parametrize(
    "options",
    [["Pantry", "Groceries"], ["Groceries", "Groceries x", "zz Groceries", "zzz", "Groceries x0"]],
    ids=["two", "the old wrong-value menu"],
)
def test_any_of_values_get_every_probe_and_wrong_values_outside_every_option(options, tmp_path):
    entries = new_note(match="any_of", options=options, value={"target": options[0]})
    named = " or ".join(f'"{o}"' for o in options)
    literals = [{"text": o, "entry": 0} for o in options] + [{"text": "milk", "entry": 1}]
    reply = cases.reply(f'Add a note titled {named} that says "milk"', entries, literals)
    trace, spec, record = candidate("notes.create", tmp_path, reply=reply)

    report = run_gate(spec, record, trace.start, trace.last)

    assert report.passed, report.failed()
    detail = {c.name: c.detail for c in report.checks}
    assert all(detail[f"probe:{k}:{i}"].startswith("scored") for k in ("wrong_value", "partial") for i in (0, 1))
    assert score(record, trace, edited_new_note(trace, title=options[-1])) == 1.0


def test_an_unstated_any_of_option_is_refused(tmp_path):
    entries = new_note(match="any_of", options=["Groceries", "Medication"])
    literals = [{"text": "Groceries", "entry": 0}, {"text": "milk", "entry": 1}]

    with pytest.raises(SpecError, match="admits 'Medication'"):
        candidate(
            "notes.create",
            tmp_path,
            reply=cases.reply('Add a note titled "Groceries" that says "milk"', entries, literals),
        )


def test_normalized_is_refused(tmp_path):
    entry = {"class": "required", "path": "notes.settings.notesViewMode", "value": {"target": "list"},
             "match": "normalized"}  # fmt: skip

    with pytest.raises(SpecError, match="normalized is refused"):
        candidate("notes.list_view", tmp_path, reply=cases.reply("Show the notes as a list", [entry]))


@pytest.mark.parametrize("forbid", [False, True], ids=["unlisted", "explicitly forbidden"])
def test_a_flag_the_explorers_new_row_lacks_is_free_unless_forbidden(forbid, tmp_path):
    # Notes' list page pins a note by adding pinned, which a new note does not hold
    extra = [{"class": "forbidden", "path": "notes.notes", "entity": "new_row", "field": "pinned"}] if forbid else []
    literals = [{"text": "Groceries", "entry": 0}, {"text": "milk", "entry": 1}]
    reply = cases.reply('Add a note titled "Groceries" that says "milk"', new_note() + extra, literals)
    trace, spec, record = candidate("notes.create", tmp_path, reply=reply)

    pinned = score(record, trace, edited_new_note(trace, pinned=True, updatedAt=1797273300000))
    report = run_gate(spec, record, trace.start, trace.last)
    assert report.passed, report.failed()
    assert pinned == (0.0 if forbid else 1.0)
    # unlisted, the unset probe sets trashedAt, the later-edit stamp that still stays unset
    assert {c.name: c.detail for c in report.checks}["probe:unset_new_row:0"] == "scored 0.0, wants 0.0"


@pytest.mark.parametrize(
    "extra, error",
    [
        ({"class": "forbidden", "field": "title"}, "listed once"),
        ({"class": "forbidden", "field": "updatedAt"}, "stamped by the app"),
        ({"class": "incidental", "field": "nope"}, "not fields of this list's rows"),
    ],
)
def test_a_new_rows_fields_are_declared_once_and_never_forbid_a_stamp(extra, error, tmp_path):
    entries = new_note() + [{"path": "notes.notes", "entity": "new_row", **extra}]
    literals = [{"text": "Groceries", "entry": 0}, {"text": "milk", "entry": 1}]

    with pytest.raises(SpecError, match=error):
        candidate(
            "notes.create",
            tmp_path,
            reply=cases.reply('Add a note titled "Groceries" that says "milk"', entries, literals),
        )


@pytest.mark.parametrize(
    "target, options, error",
    [
        (None, [None, "Groceries", "Medication"], "texts or numbers"),
        (True, [1, "Groceries", "Medication"], "among them"),
    ],
)
def test_a_null_or_boolean_any_of_option_is_refused(target, options, error, tmp_path):
    entries = new_note(match="any_of", options=options, value={"target": target})
    literals = [{"text": "Groceries", "entry": 0}, {"text": "milk", "entry": 1}]

    with pytest.raises(SpecError, match=error):
        candidate(
            "notes.create",
            tmp_path,
            reply=cases.reply('Add a note titled "Groceries" that says "milk"', entries, literals),
        )


@pytest.mark.parametrize(
    "owner, actor, ok", [("actor", "actor", True), ("other", "actor", False), ("other", None, False)]
)
def test_the_acting_user_constrains_a_list_of_one_users_rows(owner, actor, ok, tmp_path):
    trace = cases.load("notes.todo_done", tmp_path)
    for bundle in (trace.start, trace.last):
        for todo in bundle.sources["apps"]["notes"]["todos"]:
            todo["ownerId"] = owner
    spec = Spec.from_reply(cases.CASES["notes.todo_done"][1], "notes", actor=actor and {"ownerId": actor})

    if not ok:
        with pytest.raises(SpecError, match="selects 0 rows" if actor else "need the acting user"):
            compile_spec(spec, trace.start, trace.last)
        return
    verifier = compile_spec(spec, trace.start, trace.last)
    assert verifier["assertions"][0]["path"] == "notes.todos[id=xt_1].completed"
    record = task_record(spec, verifier, trace.record)
    assert run_gate(spec, record, trace.start, trace.last).passed


def test_a_second_unrequested_new_row_scores_zero(tmp_path):
    trace, spec, record = candidate("notes.create", tmp_path)
    sources = copy.deepcopy(dict(trace.last.sources))
    sources["apps"]["notes"]["notes"].append({"id": "extra", "title": "Other", "content": "", "folderId": "unfiled"})

    assert score(record, trace, dataclasses.replace(trace.last, sources=sources)) == 0.0


def test_the_incidental_step_runs_on_a_create_task_and_keeps_its_rows_and_probes(tmp_path):
    trace, spec, record = candidate("notes.create", tmp_path)
    masks, end = cases.masks("notes"), trace.last
    probed = gate.probes(spec, trace.start, end, mobilegym_root=ROOT)
    protected = [t for p in probed for t in p.targets]
    completed = {
        "r1": edited(end, notesViewMode="list"),
        "r2": edited_new_note(trace, folderId="call"),
        "held": edited(end, showWordCount=False),
    }

    new, added, _ = incidental_step(
        spec, trace.start, end, ran(trace, completed), held_out={"held"}, masks=masks, protected=protected
    )

    assert added == ["apps.notes.settings.notesViewMode"]
    relaxed = task_record(new, compile_spec(new, trace.start, end), trace.record)
    assert score(relaxed, trace, completed["r1"]) == 1.0
    assert score(relaxed, trace, completed["r2"]) == 0.0
    assert run_gate(new, relaxed, trace.start, end).passed


def test_an_incidental_field_inside_an_existing_row_round_trips(tmp_path):
    trace, spec, _ = candidate("notes.list_view", tmp_path)
    sources = copy.deepcopy(dict(trace.last.sources))
    todo = next(r for r in sources["apps"]["notes"]["todos"] if r["id"] == "xt_1")
    todo["completed"] = True
    other = dataclasses.replace(trace.last, sources=sources)

    new, added, _ = incidental_step(
        spec, trace.start, trace.last, ran(trace, {"r1": other}), held_out=(), masks=cases.masks("notes")
    )

    assert added == ["apps.notes.todos[id=xt_1].completed"]
    record = task_record(new, compile_spec(new, trace.start, trace.last), trace.record)
    assert score(record, trace, other) == 1.0
    assert run_gate(new, record, trace.start, trace.last).passed


@pytest.mark.parametrize("removed", ["folders", "todos"])
def test_a_completed_rollout_that_removes_a_subtree_leaves_the_incidental_spec_compilable(removed, tmp_path):
    trace, spec, _ = candidate("notes.list_view", tmp_path)
    sources = copy.deepcopy(dict(trace.last.sources))
    del sources["apps"]["notes"][removed]
    other = edited(dataclasses.replace(trace.last, sources=sources), showWordCount=False)

    new, added, _ = incidental_step(
        spec, trace.start, trace.last, ran(trace, {"r1": other}), held_out=(), masks=cases.masks("notes")
    )

    assert added == ["apps.notes.settings.showWordCount"]
    record = task_record(new, compile_spec(new, trace.start, trace.last), trace.record)
    assert run_gate(new, record, trace.start, trace.last).passed


def test_the_incidental_step_never_loosens_an_explicitly_forbidden_field(tmp_path):
    view = {"class": "required", "path": "notes.settings.notesViewMode", "value": {"target": "list"}}
    count = {"class": "forbidden", "path": "notes.settings.showWordCount"}
    trace, spec, _ = candidate(
        "notes.list_view", tmp_path, reply=cases.reply("Show the notes as a single list", [view, count])
    )

    completed = ran(trace, {"r1": edited(trace.last, showWordCount=False)})
    _, added, _ = incidental_step(spec, trace.start, trace.last, completed, held_out=(), masks=cases.masks("notes"))

    assert added == []


@pytest.mark.parametrize("second", ["notes.notes", '["notes"].notes', 'notes["notes"]'])
@pytest.mark.parametrize("entity", ["new_row", "member"])
def test_a_list_takes_one_new_row_however_its_path_is_spelled(second, entity, tmp_path):
    other = {"class": "required", "path": second, "entity": entity, "value": {"target": "eggs"},
             **({"row": "b", "field": "content"} if entity == "new_row" else {})}  # fmt: skip
    literals = [{"text": "Groceries", "entry": 0}, {"text": "milk", "entry": 1}, {"text": "eggs", "entry": 2}]
    reply = cases.reply('Add notes titled "Groceries" saying "milk" and "eggs"', new_note() + [other], literals)

    with pytest.raises(SpecError, match="at most one new row" if entity == "new_row" else "new row or members"):
        candidate("notes.create", tmp_path, reply=reply)


MOMENT = cases.reply(
    '关闭加好友验证，然后发一条朋友圈，配文为"春天真好"',
    [{"class": "required", "path": "wechat.settings.privacy.friendConfirmation", "value": {"target": False}},
     {"class": "required", "path": "wechat.moments", "entity": "new_row", "field": "content",
      "value": {"target": "春天真好"}},
     {"class": "incidental", "path": "wechat.moments", "entity": "new_row", "field": "images"}],
    [{"text": "春天真好", "entry": 1}],
)  # fmt: skip


def test_a_new_rows_clock_stamp_is_not_pinned_so_a_later_run_passes(tmp_path):
    explorer = cases.load("wechat.moment_a", tmp_path, fixture=cases.WECHAT)
    later = cases.load("wechat.moment_b", tmp_path, fixture=cases.WECHAT)
    spec = Spec.from_reply(MOMENT, "wechat")
    verifier = compile_spec(spec, explorer.start, explorer.last)
    record = task_record(spec, verifier, explorer.record)

    assert asyncio.run(gate.state_score(record, later.start, later.last, mobilegym_root=ROOT)) == 1.0
    assert asyncio.run(gate.state_score(record, later.start, later.start, mobilegym_root=ROOT)) == 0.0
    assert run_gate(spec, record, explorer.start, explorer.last).passed
    (row,) = [a["expected"] for a in verifier["assertions"] if a["op"] == "new_contains_exactly_once"]
    assert row == {"content": "春天真好"}


def test_an_explicitly_forbidden_stamp_is_pinned(tmp_path):
    explorer = cases.load("wechat.moment_a", tmp_path, fixture=cases.WECHAT)
    later = cases.load("wechat.moment_b", tmp_path, fixture=cases.WECHAT)
    forbid = {"class": "forbidden", "path": "wechat.moments", "entity": "new_row", "field": "timestamp"}
    reply = MOMENT.model_copy(update={"entries": [*MOMENT.entries, type(MOMENT.entries[0]).model_validate(forbid)]})
    spec = Spec.from_reply(reply, "wechat")
    record = task_record(spec, compile_spec(spec, explorer.start, explorer.last), explorer.record)

    assert run_gate(spec, record, explorer.start, explorer.last).passed
    assert asyncio.run(gate.state_score(record, later.start, later.last, mobilegym_root=ROOT)) == 0.0


@pytest.mark.parametrize("titles", [["Groceries"], ["Groceries", "Pantry"]], ids=["one title", "alternative titles"])
def test_a_stamp_a_later_edit_sets_on_a_new_row_varies_but_must_be_present(titles, tmp_path):
    # Notes trashes a note by stamping trashedAt, so a note created and trashed in one episode ends with one
    trace = cases.load("notes.create", tmp_path)
    now = trace.last.sources["os"]["time"]["timestamp"]
    title = {"match": "any_of", "options": titles} if len(titles) > 1 else {}
    literals = [{"text": t, "entry": 0} for t in titles] + [{"text": "milk", "entry": 1}]
    named = " or ".join(f'"{t}"' for t in titles)
    reply = cases.reply(f'Add a note titled {named} that says "milk", then delete it', new_note(**title), literals)
    spec = Spec.from_reply(reply, "notes")
    explorer = edited_new_note(trace, trashedAt=now)
    record = task_record(spec, compile_spec(spec, trace.start, explorer), trace.record)

    assert run_gate(spec, record, trace.start, explorer).passed
    for t in titles:
        assert score(record, trace, edited_new_note(trace, title=t, trashedAt=now + 50_000)) == 1.0
    assert score(record, trace, edited_new_note(trace, title=titles[-1])) == 0.0


def calendar_event(field, value, cls="incidental"):
    return {"class": cls, "path": "calendar.events", "entity": "new_row", "row": "the new calendar event",
            "field": field, "value": {"target": value}}  # fmt: skip


# LIN-3995's funnel reply: the title asked for, every other field the app filled in allowed
CALENDAR_EVENT = cases.reply(
    "在日历里新建一个日程，标题写“读书笔记”并保存。",
    [calendar_event("title", "读书笔记", "required"), calendar_event("type", "event"),
     calendar_event("calendarAccount", "小米日历"), calendar_event("allDay", False),
     calendar_event("alarmEnabled", False), calendar_event("reminderMinutesBefore", 15),
     calendar_event("startTs", 1797208200000), calendar_event("endTs", 1797211800000)],
    [{"text": "读书笔记", "entry": 0}],
)  # fmt: skip


def test_a_new_row_on_a_list_that_starts_empty_passes_the_gate_and_rejects_a_wrapped_row(tmp_path):
    trace = cases.load("calendar.create", tmp_path, fixture=cases.CALENDAR)
    spec = Spec.from_reply(CALENDAR_EVENT, "calendar")
    record = task_record(spec, compile_spec(spec, trace.start, trace.last), trace.record)
    sources = copy.deepcopy(dict(trace.last.sources))
    sources["apps"]["calendar"]["events"] = [[row] for row in sources["apps"]["calendar"]["events"]]

    assert run_gate(spec, record, trace.start, trace.last).passed
    assert score(record, trace, dataclasses.replace(trace.last, sources=sources)) == 0.0


def test_partial_is_na_when_the_required_entry_admits_the_empty_value(tmp_path):
    trace = cases.load("calendar.create", tmp_path, fixture=cases.CALENDAR)
    reminder = {**calendar_event("reminderMinutesBefore", 15, "required"), "match": "any_of", "options": [15, 0]}
    reply = cases.reply("在日历里新建一个日程，标题写“读书笔记”，提前15分钟或0分钟提醒。",
                        [calendar_event("title", "读书笔记", "required"), reminder],
                        [{"text": "读书笔记", "entry": 0}, {"text": "15", "entry": 1}, {"text": "0", "entry": 1}])  # fmt: skip
    spec = Spec.from_reply(reply, "calendar")
    record = task_record(spec, compile_spec(spec, trace.start, trace.last), trace.record)

    report = run_gate(spec, record, trace.start, trace.last)

    assert report.passed, report.failed()
    assert {c.name: c.detail for c in report.checks}["probe:partial:1"].startswith("n/a")


def edited_event(trace, **fields):
    sources = copy.deepcopy(dict(trace.last.sources))
    sources["apps"]["calendar"]["events"][-1].update(fields)
    return dataclasses.replace(trace.last, sources=sources)


def test_a_new_events_unstated_defaults_are_free_while_its_title_and_kind_stay_pinned(tmp_path):
    # LIN-3993's S5 diagnosis: the judge accepts any alarm, colour or slot the instruction leaves open
    trace = cases.load("calendar.create", tmp_path, fixture=cases.CALENDAR)
    title = cases.reply("在日历里新建一个日程，标题写“读书笔记”。", [calendar_event("title", "读书笔记", "required")],
                        [{"text": "读书笔记", "entry": 0}])  # fmt: skip
    spec = Spec.from_reply(title, "calendar")
    verifier = compile_spec(spec, trace.start, trace.last)
    record = task_record(spec, verifier, trace.record)

    assert verifier["assertions"][0]["expected"] == {"type": "event", "title": "读书笔记"}
    assert run_gate(spec, record, trace.start, trace.last).passed
    free = edited_event(trace, alarmEnabled=True, color="#f00", startTs=1797300000000, location="Library")
    assert score(record, trace, free) == 1.0
    assert score(record, trace, edited_event(trace, type="birthday")) == 0.0
    assert score(record, trace, edited_event(trace, title="读书")) == 0.0


@pytest.mark.parametrize(
    "instruction, title",
    [("为下个月新建一个日程，标题写‘读书笔记’", "读书笔记"), ('Create an event next month called "读书笔记".', "读书笔记"),
     ('Create an event tomorrow titled "tomorrow".', "tomorrow"),
     ('Create an event for "tomorrow" titled "tomorrow".', "tomorrow"), ('Create an event for "tomorrow".', "tomorrow")],
)  # fmt: skip
def test_a_new_event_whose_time_is_said_in_words_needs_its_time_entry(instruction, title, tmp_path):
    # sol's #305 round-1 to round-4 cases on the real calendar trace: an event moved a day or a month must not pass
    trace = cases.load("calendar.create", tmp_path, fixture=cases.CALENDAR)
    end = edited_event(trace, title=title)
    reply = cases.reply(instruction, [calendar_event("title", title, "required")], [{"text": title, "entry": 0}])

    with pytest.raises(SpecError, match="says when"):
        compile_spec(Spec.from_reply(reply, "calendar"), trace.start, end)


def test_a_new_note_created_straight_into_trash_scores_zero(tmp_path):
    # sol's #305 round-1 case: Notes' trash write (system/Notes/state.ts:158) stamps trashedAt and updatedAt
    trace, spec, record = candidate("notes.create", tmp_path)
    now = trace.last.sources["os"]["time"]["timestamp"]

    assert score(record, trace, edited_new_note(trace, trashedAt=now, updatedAt=now)) == 0.0
    assert score(record, trace, trace.last) == 1.0


def test_a_text_another_apps_state_holds_is_never_a_label(tmp_path):
    # sol's #305 round-1 and round-2 case: WeChat holds 张伟, claimed as the note's content while the note says milk
    literals = [{"text": "Groceries", "entry": 0}]
    reply = cases.reply('Create a note titled "Groceries" whose content is "张伟"', [new_note()[0]], literals)

    with pytest.raises(SpecError, match=r"'张伟' is held in the app's state at apps:wechat"):
        candidate("notes.create", tmp_path, reply=reply)


def test_a_new_note_hidden_into_private_scores_zero(tmp_path):
    # sol's #305 round-2 case: Notes' hideNote (system/Notes/state.ts:176) sets isPrivate and updatedAt
    trace, spec, record = candidate("notes.create", tmp_path)
    now = trace.last.sources["os"]["time"]["timestamp"]

    assert score(record, trace, edited_new_note(trace, isPrivate=True, updatedAt=now)) == 0.0


def test_a_new_row_wrapped_alone_on_a_list_with_rows_scores_zero(tmp_path):
    trace, spec, record = candidate("notes.create", tmp_path)
    sources = copy.deepcopy(dict(trace.last.sources))
    notes = sources["apps"]["notes"]["notes"]
    notes[:] = [[r] if r["title"] == "Groceries" else r for r in notes]

    assert run_gate(spec, record, trace.start, trace.last).passed
    assert score(record, trace, dataclasses.replace(trace.last, sources=sources)) == 0.0


def played(trace, history):
    sources = copy.deepcopy(dict(trace.start.sources))
    settings = {"playback": {"crossfade": False, "gapless": True}}
    sources["apps"]["spotify"] = {"playHistory": history, "settings": settings}
    return sources


def test_the_forbidden_probe_passes_over_a_row_added_to_a_list_without_identity(tmp_path):
    # Spotify's playTrack adds play history rows with no id, which bench_env diffs as one addition
    trace = cases.load("notes.create", tmp_path)
    now = trace.last.sources["os"]["time"]["timestamp"]
    song = {"id": "t1", "title": "晴天", "artist": "周杰伦", "cover": "c", "coverLarge": "c", "duration": "4:29"}
    row = {"sourceType": "album", "sourceId": "al_1", "sourceTitle": "叶惠美", "track": song, "timestamp": now}
    start = dataclasses.replace(trace.start, sources=played(trace, []))
    end = dataclasses.replace(trace.last, sources=played(trace, [row]))
    entries = [
        {"class": "required", "path": "spotify.playHistory", "entity": "new_row", "field": "sourceTitle",
         "value": {"target": "叶惠美"}},
        *[{"class": "incidental", "path": "spotify.playHistory", "entity": "new_row", "field": f,
           "value": {"target": row[f]}} for f in ("sourceType", "sourceId", "track")],
    ]  # fmt: skip
    spec = Spec.from_reply(
        cases.reply('Play the album "叶惠美"', entries, [{"text": "叶惠美", "entry": 0}]), "spotify"
    )
    record = task_record(spec, compile_spec(spec, start, end), trace.record)

    report = run_gate(spec, record, start, end)

    assert {c.name: c.detail for c in report.checks}["probe:forbidden"] == "scored 0.0, wants 0.0"
    assert report.passed


def test_a_user_set_time_the_instruction_leaves_unsaid_is_free_and_one_it_says_needs_an_entry(tmp_path):
    # Notes sets alarmAt from the reminder the user picks, so a note with another reminder still holds the title and text
    trace = cases.load("notes.create", tmp_path)
    now = trace.last.sources["os"]["time"]["timestamp"]
    explorer = edited_new_note(trace, alarmAt=now + 30_000)
    spec = Spec.from_reply(cases.CASES["notes.create"][1], "notes")
    record = task_record(spec, compile_spec(spec, trace.start, explorer), trace.record)
    literals = [{"text": "Groceries", "entry": 0}, {"text": "milk", "entry": 1}]
    tomorrow = cases.reply('Add a note titled "Groceries" that says "milk" for tomorrow', new_note(), literals)

    assert run_gate(spec, record, trace.start, explorer).passed
    assert score(record, trace, edited_new_note(trace, alarmAt=now + 7_200_000)) == 1.0
    with pytest.raises(
        SpecError, match=r"says when \(\['tomorrow'\]\) but no required entry checks the new row's time"
    ):
        compile_spec(Spec.from_reply(tomorrow, "notes"), trace.start, explorer)


# (trace, fixture, app, source, list, the removed row's natural key, its key text, instruction); gallery is recorded, the
# others remove the row from a real start as the app's store does (Calendar deleteEvent, Clock deleteAlarms, WeChat
# deauthorizeApp, the file system's node removal)
REMOVALS = {
    "gallery": ("gallery.delete", cases.GALLERY_DELETE, "gallery", "os", "fileSystem.nodes",
                {"name": "IMG_20260320_yiheyuan_wanshoushan.jpg"}, "IMG_20260320_yiheyuan_wanshoushan.jpg",
                'Delete the photo "IMG_20260320_yiheyuan_wanshoushan.jpg"'),
    "file_manager": ("notes.create", cases.FIXTURE, "file_manager", "os", "fileSystem.nodes", {"name": "morning_alarm.ogg"},
                     "morning_alarm.ogg", 'Delete the file "morning_alarm.ogg"'),
    "clock": ("notes.create", cases.FIXTURE, "clock", "apps", "clock.alarms", {"hour": 5, "minute": 0}, "5:00",
              "Delete the 5:00 alarm"),
    "wechat": ("notes.create", cases.FIXTURE, "wechat", "apps", "wechat.authorizedApps", {"name": "微信读书"}, "微信读书",
               'Remove "微信读书" from the apps authorized to use WeChat'),
    "calendar": ("calendar.create", cases.CALENDAR, "calendar", "apps", "calendar.events", {"title": "读书笔记"}, "读书笔记",
                 'Delete the event "读书笔记"'),
}  # fmt: skip
OTHER_EVENT = {"alarmEnabled": False, "allDay": False, "calendarAccount": "小米日历", "endTs": 1797298200000,
               "id": "evt_morning_run", "reminderMinutesBefore": 15, "startTs": 1797294600000, "title": "晨跑", "type": "event"}  # fmt: skip


def removal(name, tmp_path, frames=()):
    trace_id, fixture, app, source, path, key, text, instruction = REMOVALS[name]
    trace = cases.load(trace_id, tmp_path, frames, fixture)
    if fixture is cases.GALLERY_DELETE:
        start, end = trace.start, trace.last
    else:
        before = copy.deepcopy(dict((trace.last if name == "calendar" else trace.start).sources))
        if name == "calendar":
            resolve(before[source], path).append(OTHER_EVENT)
        after = copy.deepcopy(before)
        rows = resolve(after[source], path)
        rows.remove(next(r for r in rows if all(r.get(k) == v for k, v in key.items())))
        start, end = dataclasses.replace(trace.start, sources=before), dataclasses.replace(trace.last, sources=after)
    reply = cases.reply(instruction, [{"class": "required", "source": source, "path": path, "entity": "removed_row",
                                       "key": key}], [{"text": text, "entry": 0, "to": "key"}])  # fmt: skip
    spec = Spec.from_reply(reply, app)
    return trace, start, end, spec, task_record(spec, compile_spec(spec, start, end), trace.record)


@pytest.mark.parametrize("name", sorted(REMOVALS))
def test_a_removed_row_compiles_to_its_absence_and_passes_the_gate_with_both_removal_probes_scoring_zero(
    name, tmp_path
):
    _, start, end, spec, record = removal(name, tmp_path)
    source, path = spec.entries[0].source, spec.entries[0].path
    row = next(
        r for r in resolve(start.sources[source], path) if all(r.get(k) == v for k, v in spec.entries[0].key.items())
    )

    report = run_gate(spec, record, start, end)

    held = {"source": source, "path": f"{path}[id={row['id']}]"}
    assert record["verifier"]["assertions"] == [{**held, "op": "absent"}, {**held, "op": "changed"}]
    assert record["verifier"]["expected_changes"] == [f"{source}.{path}[id={row['id']}]"]
    assert report.passed, report.failed()
    built = {c.name: c for c in report.checks}
    assert built["probe:partial:0"].detail == "scored 0.0, wants 0.0"
    assert built["probe:wrong_record:0"].detail == "scored 0.0, wants 0.0"
    for change in ("another row removed too", "another row edited"):
        sources = copy.deepcopy(dict(end.sources))
        rows = resolve(sources[source], path)
        if change == "another row removed too":
            rows.pop()
        else:
            rows[0]["id_probe"] = 1
        probe = dataclasses.replace(end, sources=sources)
        assert asyncio.run(gate.state_score(record, start, probe, mobilegym_root=ROOT)) == 0.0, change


@pytest.mark.parametrize("shown, ok", [(("微信读书",), True), (("腾讯会议",), False)])
def test_a_removed_rows_key_must_be_shown(shown, ok, tmp_path):
    trace, start, end, spec, _ = removal("wechat", tmp_path, [cases.frame(1, *shown)])

    assert gate.visibility(spec, start, end, load_frames(tmp_path / "notes.create")).ok is ok


def test_a_reset_naming_the_row_by_another_identity_never_reads_as_its_removal(tmp_path):
    _, start, end, spec, record = removal("wechat", tmp_path)
    other = copy.deepcopy(dict(start.sources))
    next(r for r in resolve(other["apps"], "wechat.authorizedApps") if r["name"] == "微信读书")["id"] = "reader_2"
    reset = dataclasses.replace(start, sources=other)

    assert asyncio.run(gate.state_score(record, reset, reset, mobilegym_root=ROOT)) == 0.0


def test_a_row_whose_identity_carries_the_resets_clock_is_never_removed(tmp_path):
    trace = cases.load("gallery.delete", tmp_path, fixture=cases.GALLERY_DELETE)
    sources = copy.deepcopy(dict(trace.start.sources))
    rows = resolve(sources["os"], "fileSystem.nodes")
    rows.remove(next(r for r in rows if r.get("path") == "/sdcard/Alarms"))
    spec = Spec.from_reply(cases.reply('Delete the "Alarms" folder', [{"class": "required", "source": "os", "path":
                           "fileSystem.nodes", "entity": "removed_row", "key": {"path": "/sdcard/Alarms"}}],
                           [{"text": "Alarms", "entry": 0, "to": "key"}]), "file_manager")  # fmt: skip

    with pytest.raises(SpecError, match="carries the reset's clock"):
        compile_spec(spec, trace.start, dataclasses.replace(trace.last, sources=sources))


@pytest.mark.parametrize("instruction, text, ok", [("Delete the 6:00 alarm", "6:00", True),
                                                   ("Delete the alarm that has hour 6", "6", False)])  # fmt: skip
def test_a_removed_row_states_every_field_of_its_key(instruction, text, ok, tmp_path):
    trace = cases.load("notes.create", tmp_path)
    sources = copy.deepcopy(dict(trace.start.sources))
    rows = resolve(sources["apps"], "clock.alarms")
    rows.remove(next(r for r in rows if (r["hour"], r["minute"]) == (6, 0)))
    spec = Spec.from_reply(cases.reply(instruction, [{"class": "required", "path": "clock.alarms", "entity":
                           "removed_row", "key": {"hour": 6, "minute": 0}}], [{"text": text, "entry": 0, "to": "key"}]),
                           "clock")  # fmt: skip
    end = dataclasses.replace(trace.last, sources=sources)

    if ok:
        assert compile_spec(spec, trace.start, end)
    else:
        with pytest.raises(SpecError, match=r"key fields \['minute'\]"):
            compile_spec(spec, trace.start, end)


@pytest.mark.parametrize("text, ok", [("/sdcard/Android/data/com.tencent.mm/cache", True), ("cache", False)])
def test_a_removed_rows_key_texts_name_it_alone_among_its_lists_rows(text, ok, tmp_path):
    trace = cases.load("gallery.delete", tmp_path, fixture=cases.GALLERY_DELETE)
    path = "/sdcard/Android/data/com.tencent.mm/cache"
    sources = copy.deepcopy(dict(trace.start.sources))
    rows = resolve(sources["os"], "fileSystem.nodes")
    rows.remove(next(r for r in rows if r.get("path") == path))
    spec = Spec.from_reply(cases.reply(f'Delete the file "{text}"', [{"class": "required", "source": "os", "path":
                           "fileSystem.nodes", "entity": "removed_row", "key": {"path": path}}],
                           [{"text": text, "entry": 0, "to": "key"}]), "file_manager")  # fmt: skip
    end = dataclasses.replace(trace.last, sources=sources)

    if ok:
        assert compile_spec(spec, trace.start, end)
    else:
        with pytest.raises(SpecError, match="name 3 rows"):
            compile_spec(spec, trace.start, end)


def probe(name, spec, trace, masks=None):
    extra = {} if masks is None else {"masks": masks}
    return next(p for p in gate.probes(spec, trace.start, trace.last, mobilegym_root=ROOT, **extra) if p.name == name)


def test_a_wrong_string_is_another_value_and_the_probe_records_it(tmp_path):
    trace, spec, record = candidate("notes.create", tmp_path)

    [(path, before, after)] = probe("wrong_value:0", spec, trace).values

    assert path.endswith(".title") and before == "Groceries" and before not in after
    assert run_gate(spec, record, trace.start, trace.last).passed


def test_the_far_forbidden_edit_is_a_setting_never_an_identity_or_a_hidden_field(tmp_path):
    trace, spec, record = candidate("notes.todo_done", tmp_path)

    assert probe("forbidden", spec, trace).targets == ("apps.notes.settings.showWordCount",)
    settings = probe("forbidden", spec, trace, Masks(frozenset({("apps", ("notes", "settings"))})))
    assert settings.targets and not any(".settings." in t or t.endswith((".id", "].id")) for t in settings.targets)
    assert probe("forbidden", spec, trace, Masks(frozenset({("apps", ("notes",))}))).missing.startswith(gate.NA)
    assert run_gate(spec, record, trace.start, trace.last).passed


def test_hidden_fields_are_passed_over_without_a_whole_state_diff_each(tmp_path, monkeypatch):
    trace, spec, _ = candidate("notes.todo_done", tmp_path)
    calls, real = [], gate.diff
    monkeypatch.setattr(gate, "diff", lambda *a, **k: calls.append(1) or real(*a, **k))
    everything = Masks(frozenset({("apps", ("notes",))}))

    built = gate.probes(spec, trace.start, trace.last, mobilegym_root=ROOT, masks=everything)

    assert next(p for p in built if p.name == "forbidden").missing.startswith(gate.NA)
    assert len(calls) <= len(built) + 1


# LIN-3995's round-2 author reply on x/communicate@0, attempt 2, verbatim
X_REPLY = cases.reply(
    'Reply to the post by "金融汪" with the message "项目周报进展顺利".',
    [{"class": "required", "path": "x.posts", "entity": "new_row", "row": "the reply to 金融汪's post", "field": "content",
      "value": {"target": "项目周报进展顺利"}},
     {"class": "incidental", "path": "x.user.likedPostIds", "entity": "member", "value": {"target": "p_1879539450872778943"}},
     {"class": "incidental", "path": "x.user.replyIds", "entity": "member", "value": {"target": "reply_1797296256448"}}],
    [{"text": "金融汪", "entry": 0, "to": "label"}, {"text": "项目周报进展顺利", "entry": 0}],
)  # fmt: skip


def test_a_reply_added_to_a_map_keyed_by_its_rows_ids_passes_the_gate_and_only_under_its_own_thread(tmp_path):
    trace = cases.load("x.reply", tmp_path, fixture=cases.X_REPLY)
    spec = Spec.from_reply(X_REPLY, "x")
    record = task_record(spec, compile_spec(spec, trace.start, trace.last, trace.steps), trace.record)
    sources = copy.deepcopy(dict(trace.last.sources))
    sources["apps"]["x"]["posts"]["reply_1797296256448"]["threadId"] = "p_1879539450872778944"

    assert run_gate(spec, record, trace.start, trace.last).passed
    assert score(record, trace, dataclasses.replace(trace.last, sources=sources)) == 0.0


def test_a_row_removed_from_a_map_keyed_by_its_rows_ids_passes_the_gate_with_its_removal_probes_at_zero(tmp_path):
    trace = cases.load("x.reply", tmp_path, fixture=cases.X_REPLY)
    rows = {f"p_old{i}": {"id": f"p_old{i}", "authorId": "xiaoming_dev", "content": f"旧回复{i}", "threadId": "p_1"}
            for i in (1, 2)}  # fmt: skip
    start = copy.deepcopy(dict(trace.start.sources))
    start["apps"]["x"]["posts"] = rows
    end = copy.deepcopy(start)
    del end["apps"]["x"]["posts"]["p_old1"]
    start, end = (dataclasses.replace(trace.start, sources=s) for s in (start, end))
    reply = cases.reply('Delete my reply "旧回复1"', [{"class": "required", "path": "x.posts", "entity": "removed_row",
                                                    "key": {"content": "旧回复1"}}], [{"text": "旧回复1", "entry": 0, "to": "key"}])  # fmt: skip
    spec = Spec.from_reply(reply, "x", actor={"authorId": "xiaoming_dev"})
    verifier = compile_spec(spec, start, end)
    report = run_gate(spec, task_record(spec, verifier, trace.record), start, end)

    assert verifier["expected_changes"] == ["apps.x.posts.p_old1"]
    assert report.passed, report.failed()
    assert {c.name for c in report.checks} >= {"probe:wrong_record:0", "probe:partial:0", "probe:key_kept:0"}
    # sol's #309 round-1 case: the key left in place, under another id or holding a list
    for kept in ({**rows["p_old1"], "id": "replacement_id"}, [rows["p_old1"]]):
        sources = copy.deepcopy(dict(end.sources))
        sources["apps"]["x"]["posts"]["p_old1"] = kept
        assert asyncio.run(gate.state_score(task_record(spec, verifier, trace.record), start,
                                            dataclasses.replace(end, sources=sources), mobilegym_root=ROOT)) == 0.0  # fmt: skip


@pytest.mark.parametrize(
    "source, error",
    [("apps:notes.notes[id=nope].folderId", "holds nothing in the start state"), ("apps:", "is not <apps|os>:<path>"),
     ("apps:notes.notes[", "discovered source"), ("", "is not <apps|os>:<path>")],
    ids=["a row the start lacks", "no path", "an unclosed selector", "empty"],
)  # fmt: skip
def test_static_rules_lose_a_saved_spec_whose_discovered_value_the_start_lacks(source, error, tmp_path):
    # a spec saved before check_spec refused it must lose at the static stage, not raise out of the run
    trace = cases.load("notes.create", tmp_path)
    reply = cases.reply('Add a note titled "Groceries" that says "milk"', new_note(),
                        [{"text": "Groceries", "entry": 0}, {"text": "milk", "entry": 1}])  # fmt: skip
    spec = Spec.from_reply(reply, "notes")
    spec.entries.append(spec.entries[0].model_copy(update={
        "cls": "incidental", "field": "folderId", "value": spec.entries[0].value.model_copy(
            update={"target": None, "discovered": source})}))  # fmt: skip

    (rule, *_) = gate.static_rules(spec, trace, [])

    assert rule.name == "rule:visibility" and not rule.ok
    assert error in rule.detail


@pytest.mark.parametrize("held, wrong", [(True, "r/self"), (False, "r/other")], ids=["held by the start", "named"])
def test_a_wrong_member_id_keeps_the_ids_form(held, wrong, tmp_path):
    # round 5: a bare "other" for r/AskReddit left the judge unable to tell it from the right community
    start = cases.load("notes.create", tmp_path).start
    sources = copy.deepcopy(dict(start.sources))
    if not held:
        sources = json.loads(json.dumps(sources, ensure_ascii=False).replace('"r/self"', '"self"'))
    start = dataclasses.replace(start, sources=sources)
    joined = copy.deepcopy(sources)
    joined["apps"]["reddit"]["user"]["joinedCommunityIds"] = ["r/AskReddit"]
    end = dataclasses.replace(start, sources=joined)
    entry = {"class": "required", "path": "reddit.user.joinedCommunityIds", "entity": "member",
             "value": {"target": "r/AskReddit"}}  # fmt: skip
    spec = Spec.from_reply(cases.reply('In Reddit, join the "r/AskReddit" community', [entry], [{"text": "r/AskReddit", "entry": 0}]), "reddit")

    probe = next(p for p in gate.probes(spec, start, end, mobilegym_root=ROOT) if p.name == "wrong_value:0")

    assert resolve(probe.bundle.sources["apps"], "reddit.user.joinedCommunityIds") == [wrong]

