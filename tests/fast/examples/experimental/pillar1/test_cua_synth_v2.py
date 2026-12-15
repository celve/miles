"""The opt-in cua_synth v2 path: load, materialize, open, judge and reward a v2 row, and import it for training only
as its S6 export manifest admits it."""

import base64
import dataclasses
import json
import shlex

import pytest
from examples.experimental.cua_synth.adapters.desktop_osworld import GUEST_GUARD
from examples.experimental.cua_synth.runtime_catalog import RuntimeTaskRecord
from examples.experimental.cua_synth.v2 import export_manifest as em
from examples.experimental.pillar1 import agent, desktop
from examples.experimental.pillar1 import records as pr
from examples.experimental.pillar1 import verify as pv
from examples.experimental.pillar1.x11 import open_screen
from examples.experimental.pillar1.x11_chrome import session as x11
from examples.experimental.pillar1.x11_chrome import templates

from miles.rollout.agentic.errors import InfraAbort

from .test_agent import FakeScreen, scripted
from .test_launcher import _launch
from .test_records import _jsonl, _mobilegym, _record
from .x11_chrome.test_session import MOBILE

ASSERT = {
    "assertions": [{"source": "apps", "path": "notes.notes", "op": "length_at_least", "expected": 1}],
    "expected_changes": ["notes.notes"],
}
SAVED = "/home/user/Documents/report.txt"
# a v2 desktop verifier reads the start and end bundles it is given
REWARD = f"""import json, sys
end = json.load(open(sys.argv[2]))
print('REWARD:', 1.0 if end['sources']['files'].get({SAVED!r}) == 'saved' else 0.5)
"""


def save(box):
    box.guest["files"][SAVED] = "saved"


def mobile_v2(**update) -> RuntimeTaskRecord:
    record = RuntimeTaskRecord(
        id="cua_synth:notes-1a2b-3c4d",
        template=templates.mobilegym_x11_template().alias,
        instruction="Add a note titled Groceries.",
        reset={"apps": ["notes"], "patches": [{"apps": {"notes": {"notes": []}}}]},
        verify={"lang": "mobilegym-assert", "source": json.dumps(ASSERT), "reward": "success"},
        split="train",
        family="notes",
    )
    return record.model_copy(update=update)


def desktop_v2(**update) -> RuntimeTaskRecord:
    record = RuntimeTaskRecord(
        id="cua_synth:writer-5e6f-7a8b",
        template="scalecua-desktop-home-d6345b87a8",
        instruction="Save the document.",
        reset={"config": [], "files": {"seed.txt": base64.b64encode(b"x").decode()}},
        verify={"lang": "python-reward", "source": REWARD, "reward": "success"},
        split="train",
        family="writer",
    )
    return record.model_copy(update=update)


def export(path, labelled, *, records=None):
    _jsonl(path, records if records is not None else [r for r, _ in labelled], gz=path.suffix == ".gz")
    em.write_manifest(path, labelled)
    return path


# loading


def test_a_v2_row_dispatches_by_template_and_verify_lang():
    assert pr.kind_of(mobile_v2()) == "mobilegym" and pr.kind_of(desktop_v2()) == "desktop"
    with pytest.raises(pr.RecordError, match="judged by \\['mobilegym-assert'\\], not 'mobilegym-judge'"):
        pr.kind_of(mobile_v2(verify={**mobile_v2().verify, "lang": "mobilegym-judge"}))
    with pytest.raises(pr.RecordError, match="judged by \\['python-reward'\\], not 'osworld-evaluator'"):
        pr.kind_of(desktop_v2(verify={**desktop_v2().verify, "lang": "osworld-evaluator"}))
    with pytest.raises(pr.RecordError, match="runs on a desktop template or mobilegym-x11-"):
        pr.kind_of(mobile_v2(template="wildawm/webharbor:shop-v1"))


def test_a_v1_pilot_row_is_refused_and_d3_stays_off_upstream_rows():
    pilot = mobile_v2(template="mobilegym-f2e917c531", verify={"lang": "mobilegym-assert", "source": "{}"})
    with pytest.raises(pr.RecordError, match="v1 pilot row"):
        pr.materialize(pilot)
    upstream = _mobilegym()
    with pytest.raises(pr.RecordError, match="only cua_synth v2 rows set verify.reward"):
        pr.materialize(upstream.model_copy(update={"verify": {**upstream.verify, "reward": "success"}}))


def test_the_legacy_importer_still_leaves_out_and_refuses_cua_synth_rows(tmp_path):
    path = export(tmp_path / "v2.jsonl", [(mobile_v2(), "trainable")], records=[mobile_v2(), _record()])
    assert [r.id for r in pr.load_records([path])] == ["scalecua:x"]
    with pytest.raises(pr.RecordError, match="not \\['cua_synth'\\]"):
        pr.load_records([path], sources=["cua_synth"])


def test_training_imports_only_trainable_rows_its_manifest_binds(tmp_path):
    held = desktop_v2(id="cua_synth:writer-held", split="held_out")
    path = export(tmp_path / "v2.jsonl.gz", [(mobile_v2(), "trainable"), (held, "trainable")])
    assert em.manifest_path(path) == tmp_path / "v2.manifest.json"
    assert [r.id for r in pr.load_cua_synth([path])] == [mobile_v2().id, held.id]
    assert [r.id for r in pr.load_cua_synth([path], splits=["train"])] == [mobile_v2().id]


def test_a_pending_record_runs_in_s4_yet_fails_training_import(tmp_path):
    pending = mobile_v2()
    assert isinstance(pr.materialize(pending), pr.MobileGymTask)
    _jsonl(tmp_path / "pending.jsonl", [pending])
    with pytest.raises(pr.RecordError, match="has no S6 export manifest"):
        pr.load_cua_synth([tmp_path / "pending.jsonl"])
    other = desktop_v2()
    export(tmp_path / "unbound.jsonl", [(other, "trainable")], records=[other, pending])
    with pytest.raises(pr.RecordError, match="not admitted; its manifest does not bind it"):
        pr.load_cua_synth([tmp_path / "unbound.jsonl"])


@pytest.mark.parametrize(
    "label,changed,match",
    [
        ("reserve", {}, "labelled reserve; only trainable"),
        (
            "trainable",
            {"verify": {**mobile_v2().verify, "source": json.dumps({**ASSERT, "expected_changes": []})}},
            "digest",
        ),
        ("trainable", {"template": "mobilegym-x11-0000000000"}, "digest"),
        ("trainable", {"split": "held_out"}, "digest"),
    ],
)
def test_a_changed_verifier_or_image_or_an_unadmitted_label_invalidates_admission(tmp_path, label, changed, match):
    admitted = mobile_v2()
    path = export(tmp_path / "v2.jsonl", [(admitted, label)], records=[admitted.model_copy(update=changed)])
    with pytest.raises(pr.RecordError, match=match):
        pr.load_cua_synth([path])


def test_a_rebuilt_image_invalidates_admission_of_a_record_pinned_to_the_old_one(tmp_path, monkeypatch):
    path = export(tmp_path / "v2.jsonl", [(mobile_v2(), "trainable")])
    monkeypatch.setattr(pr, "mobilegym_pin", lambda: "mobilegym-x11-ffffffffff")
    with pytest.raises(pr.RecordError, match="admission does not hold for this image"):
        pr.load_cua_synth([path])
    with pytest.raises(pr.RecordError, match="admission does not hold for this image"):
        pr.materialize(mobile_v2())


async def test_a_v2_desktop_row_on_a_rebuilt_in_place_alias_is_refused_at_every_step(tmp_path, desktop_box):
    alias = desktop_v2(template="cuagym-desktop")
    with pytest.raises(pr.RecordError, match="cuagym-desktop names no fixed image"):
        pr.materialize(alias)
    with pytest.raises(pr.RecordError, match="names no fixed image"):
        pr.load_cua_synth([export(tmp_path / "v2.jsonl", [(alias, "trainable")])])
    task = dataclasses.replace(pr.materialize(desktop_v2()), record=alias)
    with pytest.raises(pr.RecordError, match="names no fixed image"):
        async with desktop.open_desktop_session(task):
            pass
    assert not hasattr(desktop_box, "template")
    async with desktop.open_desktop_session(pr.materialize(desktop_v2())):
        assert desktop_box.template == "scalecua-desktop-home-d6345b87a8"


def test_a_manifest_naming_records_the_file_lacks_is_refused(tmp_path):
    path = export(
        tmp_path / "v2.jsonl", [(mobile_v2(), "trainable"), (desktop_v2(), "trainable")], records=[mobile_v2()]
    )
    with pytest.raises(pr.RecordError, match="binds records the file does not hold"):
        pr.load_cua_synth([path])


# materializing


def test_a_native_apps_and_patches_reset_becomes_the_recipes_synth_row():
    task = pr.materialize(mobile_v2())
    assert (task.template, task.reward) == (mobile_v2().template, "success")
    assert task.task == {
        "task_id": "synth.notes-1a2b-3c4d",
        "task_seed": None,
        "suite": "notes",
        "task_name": "cua_synth:notes-1a2b-3c4d",
        "data_source": "cua_synth",
        "instruction": "Add a note titled Groceries.",
        "verifier": {**ASSERT, "kind": "assert"},
        "synth": {"apps": ["notes"], "difficulty": "L2"},
        "apps": ["notes"],
        "patches": [{"apps": {"notes": {"notes": []}}}],
    }
    assert pr.materialize(_mobilegym()).reward == "upstream" and pr.materialize(_mobilegym()).template is None


@pytest.mark.parametrize(
    "reset,source,match",
    [
        ({"task_id": "notes.CreateNewNote", "task_seed": 1}, ASSERT, "holds \\['apps', 'difficulty', 'patches'\\]"),
        ({"patches": []}, ASSERT, "names the task's apps"),
        ({"apps": ["notes"], "patches": [{"apps": {"wechat": {}}}]}, ASSERT, "outside the task's apps"),
        ({"apps": ["notes"], "patches": {}}, ASSERT, "patches must be a list"),
        ({"apps": ["notes"], "patches": ""}, ASSERT, "patches must be a list"),
        ({"apps": ["notes"]}, {**ASSERT, "kind": "judge"}, "an object of assertions"),
        ({"apps": ["notes"]}, {"assertions": []}, "non-empty assertions"),
    ],
)
def test_a_v2_mobilegym_row_the_recipe_cannot_set_up_is_refused(reset, source, match):
    with pytest.raises(pr.RecordError, match=match):
        pr.materialize(mobile_v2(reset=reset, verify={**mobile_v2().verify, "source": json.dumps(source)}))


def test_a_generated_desktop_verifier_is_untrusted_and_its_harbor_test_runs_the_guard():
    task = pr.materialize(desktop_v2())
    assert task.trusted is False and task.source == "scalecua"
    assert "guard" in task.harbor_files()["tests/test.sh"].decode()


# the session and its verdict


async def test_the_session_opens_the_records_exact_template_or_refuses(sandbox):
    task = pr.materialize(mobile_v2())
    async with x11.open_session(task):
        assert sandbox.template == mobile_v2().template
    stale = pr.MobileGymTask(record=mobile_v2(), task=task.task, template="mobilegym-x11-0000000000", reward="success")
    with pytest.raises(pr.RecordError, match="pinned to template mobilegym-x11-0000000000"):
        async with x11.open_session(stale):
            pass
    async with x11.open_session(MOBILE):
        assert sandbox.template == templates.mobilegym_x11_template().alias


def report(passed: bool, sent: list):
    """MobileGym's report: `is_correct` needs a COMPLETE stop and a passed state, as bench_env's EpisodeResult does."""

    async def task_reward(task):
        sent.append(task)
        complete = task["episode"]["stop_reason"] == "COMPLETE"
        signals = {"passed": float(passed), "progress": 0.4}
        return {"reward": 0.4, "is_correct": passed and complete, "signals": signals, "goal_checks": [], "error": None}

    return task_reward


@pytest.mark.parametrize("passed,end,score", [(True, "done", 1.0), (True, "max_turns", 0.0), (False, "done", 0.0)])
async def test_a_v2_mobilegym_verdict_is_binary_on_is_correct_with_the_state_apart(sandbox, passed, end, score):
    record, sent = mobile_v2(), []
    async with x11.open_session(pr.materialize(record)) as session:
        session.client.task_reward = report(passed, sent)
        verdict = await pv.Verifier().verify(record, session, "ok" if end == "done" else None, end=end)
    assert (verdict.score, verdict.success, verdict.error) == (score, passed, None)
    assert verdict.details["reward"] == 0.4 and verdict.details["signals"]["passed"] == float(passed)
    assert sent[0]["verifier"]["kind"] == "assert" and sent[0]["patches"] == mobile_v2().reset["patches"]


async def test_upstream_mobilegym_rewards_are_unchanged(sandbox):
    sent = []
    async with x11.open_session(MOBILE) as session:
        session.client.task_reward = report(True, sent)
        verdict = await session.verify("ok")
    assert (verdict.score, verdict.success) == (0.4, True)


async def test_a_v2_report_without_the_state_verdict_is_a_verifier_error(sandbox):
    async with x11.open_session(pr.materialize(mobile_v2())) as session:

        async def bare(task):
            return {"reward": 1.0, "is_correct": True, "error": None}

        session.client.task_reward = bare
        verdict = await session.verify("ok", "done")
    assert "signals.passed" in verdict.error


async def test_a_v2_desktop_reward_is_binary_under_the_guard(tmp_path, desktop_box):
    record = desktop_v2()
    async with desktop.open_desktop_session(pr.materialize(record)) as session:
        partial = await pv.Verifier().verify(record, session)
        save(desktop_box)
        full = await pv.Verifier().verify(record, session)
    assert (partial.score, partial.success, partial.details["raw_score"]) == (0.0, False, 0.5)
    assert (full.score, full.success) == (1.0, True)
    assert desktop_box.ran[-1].startswith(f"sh {GUEST_GUARD} ")


def load_trace(path):
    from examples.experimental.cua_synth.v2.bundle import Trace

    return Trace.load(path)


def guest_json(box, name):
    return json.loads(box.written[f"/tmp/cua_synth/evidence/{name}"])


async def test_a_v2_desktop_verdict_reads_the_reset_state_and_the_state_after_the_settle_step(desktop_box):
    record = desktop_v2()
    async with desktop.open_desktop_session(pr.materialize(record)) as session:
        assert json.loads(desktop_box.written["/tmp/cua_synth/reset.json"])["open"] == "gio"
        assert b"def hold_still" in desktop_box.written["/tmp/cua_synth/capture.py"]
        save(desktop_box)
        session.steps = 4
        verdict = await pv.Verifier().verify(record, session, "ok", end="done", gate=agent.GATE)
    start, end = guest_json(desktop_box, "start.json"), guest_json(desktop_box, "end.json")
    assert (verdict.score, verdict.success) == (1.0, True)
    assert start["kind"] == "start" and SAVED not in start["sources"]["files"]
    assert end["sources"]["files"][SAVED] == "saved" and end["sources"]["gate"] == agent.GATE
    assert end["episode"] == {"stop_reason": "COMPLETE", "steps": 4, "answer": "ok"} and end["step"] == 4
    assert end["meta"] == {}
    ran = [c for c in desktop_box.ran if "capture.py" in c or "evidence/end.json" in c]
    assert ["capture.py start" in ran[0], "capture.py settle" in ran[1], ran[2].startswith(f"sh {GUEST_GUARD} ")] == [
        True
    ] * 3


async def test_config_files_that_never_settle_hold_the_episode_and_keep_its_bundle(tmp_path, desktop_box):
    record = desktop_v2()
    desktop_box.settle["stable"] = False
    with pytest.raises(InfraAbort) as e:
        async with desktop.open_desktop_session(pr.materialize(record), evidence=tmp_path / "trace") as session:
            await pv.Verifier().verify(record, session, "ok", end="done")
    assert e.value.exit_status == "DesktopSettleTimeout"
    assert not any("evidence/end.json" in c and "python3 -c" in c for c in desktop_box.ran)
    assert load_trace(tmp_path / "trace").end.meta["settle"]["stable"] is False


async def test_the_verifier_reads_the_same_bundles_live_as_the_trace_keeps(tmp_path, desktop_box):
    from examples.experimental.cua_synth.v2 import desktop_evidence

    record = desktop_v2()
    async with desktop.open_desktop_session(pr.materialize(record), evidence=tmp_path / "trace") as session:
        save(desktop_box)
        await pv.Verifier().verify(record, session, "ok", end="done")
    trace = load_trace(tmp_path / "trace")
    assert trace.end.meta["exit"] == "returned"
    for name, bundle in (("start.json", trace.start), ("end.json", trace.end)):
        assert desktop_box.written[f"/tmp/cua_synth/evidence/{name}"] == desktop_evidence.bundle_json(bundle)


@pytest.mark.parametrize("forced", ["terminated", "killed"])
async def test_an_app_signalled_after_the_close_deadline_holds_the_episode(tmp_path, desktop_box, forced):
    record = desktop_v2()
    desktop_box.settle[forced] = ["vlc (pid 12)"]
    with pytest.raises(InfraAbort) as e:
        async with desktop.open_desktop_session(pr.materialize(record), evidence=tmp_path / "trace") as session:
            save(desktop_box)
            await pv.Verifier().verify(record, session, "ok", end="done")
    assert e.value.exit_status == "DesktopCloseForced"
    assert not any("evidence/end.json" in c and "python3 -c" in c for c in desktop_box.ran)


BIG = {"size": 20 << 20, "sha256": "a" * 64, "omitted": "size"}


@pytest.mark.parametrize(
    ("after", "held"), [(BIG, False), ({**BIG, "sha256": "b" * 64}, True), ("now 12 MiB of text", True)]
)
async def test_a_file_past_the_capture_limit_holds_the_episode_unless_it_is_the_same_digest(desktop_box, after, held):
    big = "/home/user/Videos/talk.mp4"
    record = desktop_v2()
    desktop_box.guest["files"][big] = BIG
    async with desktop.open_desktop_session(pr.materialize(record)) as session:
        desktop_box.guest["files"] = {big: after, SAVED: "saved"}
        if held:
            with pytest.raises(InfraAbort, match="talk.mp4") as e:
                await pv.Verifier().verify(record, session, "ok", end="done")
            assert e.value.exit_status == "DesktopFileNotCaptured"
        else:
            assert (await pv.Verifier().verify(record, session, "ok", end="done")).success


@pytest.mark.parametrize(
    "replies,stop",
    [
        (("Action: wait(seconds=1)", "I am done."), "FORMAT_ERROR"),
        (("Action: wait(seconds=1)", None), "MAX_STEPS"),
        (("Action: wait(seconds=1)", "Action: wait(seconds=1)"), "MAX_STEPS"),
        (("Action: done(answer='ok')",), "COMPLETE"),
    ],
)
async def test_every_desktop_exit_saves_the_judged_end_bundle_in_the_trace(tmp_path, desktop_box, replies, stop):
    record = desktop_v2()
    async with desktop.open_desktop_session(pr.materialize(record), evidence=tmp_path / "trace") as session:
        screen = FakeScreen(family="desktop", max_turns=2)
        screen.session = session
        save(desktop_box)
        chat, _ = scripted(*replies)
        result = await agent.run_episode(screen, record, pv.Verifier(), chat, coordinates="pixel")
    trace = load_trace(tmp_path / "trace")
    assert trace.family == "desktop" and trace.record["id"] == record.id
    assert trace.end.episode.stop_reason == stop and trace.end.sources["files"][SAVED] == "saved"
    assert trace.end.sources == session.judged.sources and trace.end.meta["exit"] == "returned"
    assert result["pillar1"]["state_success"] is True
    assert sum("capture.py settle" in c for c in desktop_box.ran) == 1


async def test_a_desktop_end_bundle_names_its_last_frame_and_the_actions_taken(tmp_path, desktop_box):
    async with desktop.open_desktop_session(pr.materialize(desktop_v2()), evidence=tmp_path / "trace") as session:
        session.steps, session.actions = 2, [{"name": "key", "args": {"key": "ctrl+s"}}, {"name": "wait", "args": {}}]
    trace = load_trace(tmp_path / "trace")
    assert (trace.start.frame, trace.end.frame, trace.end.step) == (0, 2, 2)
    assert trace.actions == session.actions


async def test_an_episode_that_raises_still_saves_an_end_bundle_taken_after_the_settle_step(tmp_path, desktop_box):
    with pytest.raises(RuntimeError, match="lost"):
        async with desktop.open_desktop_session(pr.materialize(desktop_v2()), evidence=tmp_path / "trace") as session:
            session.end_episode("FORMAT_ERROR", None)
            raise RuntimeError("lost")
    end = load_trace(tmp_path / "trace").end
    assert end.meta["exit"].startswith("raised RuntimeError") and end.meta["settle"]["stable"] is True
    assert end.episode.stop_reason == "FORMAT_ERROR"


# the episode's three values


async def mobile_episode(sandbox, *replies, passed=True, record=None):
    record, sent = record or mobile_v2(), []
    async with open_screen(pr.materialize(record), x11.SandboxSpec()) as screen:
        screen.session.client.task_reward = report(passed, sent)
        chat, _ = scripted(*replies)
        result = await agent.run_episode(screen, record, pv.Verifier(), chat, coordinates="pixel")
    return result, [task["episode"]["stop_reason"] for task in sent]


def values(result):
    return result["reward"], result["pillar1"]["state_success"], result["pillar1"]["eligible"]


async def test_a_mobilegym_success_is_rewarded_eligible_and_correct(sandbox):
    result, stops = await mobile_episode(sandbox, "Action: click(x=10, y=20)", "Action: done(answer='ok')")
    assert values(result) == (1.0, True, True) and stops == ["COMPLETE"]


async def test_a_correct_state_at_the_mobilegym_turn_cap_is_a_success_but_ineligible_and_unrewarded(sandbox):
    result, stops = await mobile_episode(sandbox, *["Action: click(x=10, y=20)"] * 20)
    assert result["exit_status"] == "max_turns" and values(result) == (0.0, True, False)
    assert stops == ["MAX_STEPS"]


@pytest.mark.parametrize(
    "replies,reward,end,stop",
    [
        (("Action: click(x=10, y=20)", "I am done."), -1.0, "format_error", "FORMAT_ERROR"),
        (("Action: click(x=10, y=20)", None), 0.0, "model_refused", "MAX_STEPS"),
    ],
)
async def test_a_v2_early_exit_keeps_its_reward_and_still_judges_the_state(sandbox, replies, reward, end, stop):
    result, stops = await mobile_episode(sandbox, *replies)
    assert result["exit_status"] == end and values(result) == (reward, True, False) and stops == [stop]


async def test_a_v2_episode_keeps_the_whole_raw_report(sandbox):
    record, checks = mobile_v2(), [
        {"field": f"notes.notes[{i}]", "passed": True, "note": "x" * 200} for i in range(40)
    ]
    async with open_screen(pr.materialize(record), x11.SandboxSpec()) as screen:
        judged = report(True, [])

        async def long_report(task):
            return {**await judged(task), "goal_checks": checks}

        screen.session.client.task_reward = long_report
        chat, _ = scripted("Action: done(answer='ok')")
        result = await agent.run_episode(screen, record, pv.Verifier(), chat, coordinates="pixel")
    assert json.loads(result["pillar1"]["details"])["goal_checks"] == checks


async def test_an_upstream_early_exit_is_still_not_judged(sandbox):
    sent = []
    record = _mobilegym()
    async with open_screen(pr.materialize(record), x11.SandboxSpec()) as screen:
        screen.session.client.task_reward = report(True, sent)
        chat, _ = scripted("I am done.")
        result = await agent.run_episode(screen, record, pv.Verifier(), chat, coordinates="pixel")
    assert values(result) == (-1.0, None, False) and sent == []


async def test_a_correct_state_at_the_desktop_turn_cap_keeps_its_reward_but_is_ineligible(tmp_path, desktop_box):
    record = desktop_v2()
    save(desktop_box)
    async with desktop.open_desktop_session(pr.materialize(record)) as session:
        screen = FakeScreen(family="desktop", max_turns=2)
        screen.session = session
        chat, _ = scripted("Action: wait(seconds=1)", "Action: wait(seconds=1)")
        result = await agent.run_episode(screen, record, pv.Verifier(), chat, coordinates="pixel")
    assert result["exit_status"] == "max_turns" and values(result) == (1.0, True, False)


async def test_typed_code_on_a_v2_desktop_zeroes_the_reward_and_eligibility_not_the_state(tmp_path, desktop_box):
    record = desktop_v2()
    save(desktop_box)
    async with desktop.open_desktop_session(pr.materialize(record)) as session:
        screen = FakeScreen(family="desktop")
        screen.session = session
        chat, _ = scripted("Action: type(text='ls -la /home/user')", "Action: done()")
        result = await agent.run_episode(screen, record, pv.Verifier(), chat, coordinates="pixel")
    assert values(result) == (0.0, True, False)


# training import and the launcher


def test_write_prompts_adds_admitted_v2_rows_to_the_catalogs(tmp_path):
    catalog = _jsonl(tmp_path / "mobilegym.jsonl", [_mobilegym()])
    v2 = export(tmp_path / "v2.jsonl", [(mobile_v2(), "trainable"), (desktop_v2(), "trainable")])
    summary = agent.write_prompts(tmp_path / "train.jsonl", [catalog], splits=["train"], cua_synth=[v2])
    assert summary["by_source"] == {"cua_synth": 2, "mobilegym": 1}
    rows = [json.loads(line) for line in (tmp_path / "train.jsonl").read_text().splitlines()]
    assert [r["metadata"]["id"] for r in rows] == [_mobilegym().id, mobile_v2().id, desktop_v2().id]
    _jsonl(tmp_path / "pending.jsonl", [mobile_v2()])
    with pytest.raises(pr.RecordError, match="no S6 export manifest"):
        agent.write_prompts(tmp_path / "x.jsonl", [catalog], splits=["train"], cua_synth=[tmp_path / "pending.jsonl"])


def test_the_launcher_gives_v2_rows_their_own_quota_and_prompt_data(monkeypatch, tmp_path):
    v2 = {"cua_synth_catalog": "/data/v2/round1.jsonl", "cua_synth_quota": 4}
    recording, _ = _launch(monkeypatch, tmp_path, "execute", **v2)
    tokens = shlex.split(recording.commands[-1])
    quotas = tokens[tokens.index("--feedback-source-quotas") + 1 : tokens.index("--feedback-resample-seed-sources")]
    assert quotas == ["scalecua=7", "hybridcua=7", "webharbor=12", "mobilegym=6", "cua_synth=4"]
    assert tokens[tokens.index("--feedback-resample-seed-sources") + 1] == "mobilegym"
    recording, _ = _launch(monkeypatch, tmp_path, "prepare", model_dir=str(tmp_path), **v2)
    (write,) = [shlex.split(c) for c in recording.commands if "--write-prompts" in c]
    assert write[write.index("--cua-synth") + 1] == "/data/v2/round1.jsonl"


@pytest.mark.parametrize(
    "overrides",
    [
        {"cua_synth_catalog": "/data/v2.jsonl"},
        {"cua_synth_quota": 4},
        {"cua_synth_catalog": "/data/v2.jsonl", "cua_synth_quota": 4, "source_quotas": "mobilegym=6 cua_synth=4"},
    ],
)
def test_the_launcher_refuses_a_v2_quota_without_its_catalog_or_inside_the_upstream_quotas(
    monkeypatch, tmp_path, overrides
):
    with pytest.raises(ValueError, match="cua-synth"):
        _launch(monkeypatch, tmp_path, "execute", **overrides)


def test_the_upstream_launch_is_unchanged_without_a_v2_catalog(monkeypatch, tmp_path):
    recording, _ = _launch(monkeypatch, tmp_path, "prepare", model_dir=str(tmp_path))
    assert not any("--cua-synth" in c for c in recording.commands)
