"""The S5 judge's inputs and family rule, repair's freeze, and the P3 calibration harness on fixture rollouts built
from real r4 traces (design §5, D1, A1, A5)."""

import json

import pytest
from examples.experimental.cua_synth.calls import read_calls
from examples.experimental.cua_synth.v2 import calibrate
from examples.experimental.cua_synth.v2 import judge as judge_mod
from examples.experimental.cua_synth.v2.bundle import Trace
from examples.experimental.cua_synth.v2.judge import Evidence, Judge, context_frames, messages
from examples.experimental.cua_synth.v2.repair import Repairer, build_packet, check_frozen
from examples.experimental.cua_synth.v2.spec import Entry, Spec, SpecError

from tests.fast.examples.experimental.cua_synth.v2 import author_cases as cases
from tests.fast.examples.experimental.cua_synth.v2 import s5_cases as fx

MASKS = cases.masks("notes")


def rollout(tmp_path, n, edit=None):
    return fx.write_rollout(tmp_path / "rollouts", n, edit)


def judge(tmp_path, answer=None):
    gen, chat = fx.generator(answer or fx.todo_judge(), tmp_path / "calls.jsonl", "glm-judge")
    return Judge(gen, family="glm", author_family="qwen"), chat


def test_the_judge_sees_the_instruction_answer_diff_and_key_frames_never_the_verifier(tmp_path):
    r = rollout(tmp_path, 0)
    j, chat = judge(tmp_path)

    verdict = j.label(
        Evidence.of_trace("Tick off the to-do", r.trace_dir, MASKS), MASKS, context={"state": "policy:0"}
    )

    sent = chat.requests[0]
    assert set(sent["body"]) == {"request", "final_answer", "changes", "screenshots", "reply_schema"}
    assert sent["body"]["final_answer"] == "done" and sent["images"] == 2
    assert [c["path"] for c in sent["body"]["changes"]] == [fx.DONE, "notes.todos[id=xt_1].updatedAt"]
    text = json.dumps(sent["messages"], ensure_ascii=False)
    assert not any(word in text for word in ("assertions", "expected_changes", '"class"', '明天去车站\\" '))
    assert verdict.verdict == "completed" and verdict.mode == "frames"
    [call] = read_calls(tmp_path / "calls.jsonl")
    assert (call.stage, call.context) == ("judge", {"state": "policy:0", "mode": "frames"})


def test_diff_only_mode_sends_no_screenshot(tmp_path):
    r = rollout(tmp_path, 0)
    evidence = Evidence.of_trace("Tick off the to-do", r.trace_dir, MASKS, frames=False)

    content = messages(evidence, MASKS)[1]["content"]

    assert [p["type"] for p in content] == ["text"]
    assert "none" in json.loads(content[0]["text"])["screenshots"]


def test_the_same_prompt_is_judged_once(tmp_path):
    r = rollout(tmp_path, 0)
    j, chat = judge(tmp_path)
    evidence = Evidence.of_trace("Tick off the to-do", r.trace_dir, MASKS)

    assert j.label(evidence, MASKS) == j.label(evidence, MASKS)
    assert len(chat.requests) == 1


def test_context_frames_add_the_screen_before_each_change_and_the_last_frames(tmp_path, monkeypatch):
    trace = Trace.load(rollout(tmp_path, 0).trace_dir)

    assert context_frames(trace, MASKS, range(12)) == [0, 1, 2, 9, 10, 11]
    monkeypatch.setattr(judge_mod, "MAX_CONTEXT_FRAMES", 5)
    assert context_frames(trace, MASKS, range(12)) == [0, 9, 10, 11]


def test_the_context_cap_keeps_each_change_with_the_screen_before_it(tmp_path, monkeypatch):
    trace = Trace.load(rollout(tmp_path, 0).trace_dir)
    monkeypatch.setattr(judge_mod, "change_frames", lambda trace, masks: [0, 2, 4, 6, 8, 10, 12, 14, 28])

    shown = context_frames(trace, MASKS, range(31))

    assert len(shown) <= judge_mod.MAX_CONTEXT_FRAMES
    assert shown == [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 27, 28, 29, 30]


def test_context_evidence_shows_more_frames_than_key_evidence(tmp_path):
    r = rollout(tmp_path, 0)
    for n in range(12):
        (r.trace_dir / "frames" / f"{n}.png").write_bytes(fx.PNG)

    key = Evidence.of_trace("Tick off the to-do", r.trace_dir, MASKS)
    context = Evidence.of_trace("Tick off the to-do", r.trace_dir, MASKS, frame_set="context")

    assert [p.stem for p in key.frames] == ["0", "2"]
    assert [p.stem for p in context.frames] == ["0", "1", "2", "9", "10", "11"]


def test_prompt_v2_adds_the_strict_rules_and_v1_is_unchanged(tmp_path):
    r = rollout(tmp_path, 0)
    gen, chat = fx.generator(fx.todo_judge(), tmp_path / "calls.jsonl", "glm-judge")
    evidence = Evidence.of_trace("Tick off the to-do", r.trace_dir, MASKS)

    Judge(gen, family="glm", author_family="qwen", prompt="v2").label(evidence, MASKS)

    assert chat.requests[0]["messages"][0]["content"] == judge_mod.SYSTEM + judge_mod.RULES
    assert messages(evidence, MASKS)[0]["content"] == judge_mod.SYSTEM
    with pytest.raises(ValueError, match="prompt"):
        Judge(gen, family="glm", author_family="qwen", prompt="v3")


@pytest.mark.parametrize("family, author", [("qwen", "qwen"), ("Qwen ", "qwen"), ("", "qwen")])
def test_the_judge_is_never_the_authors_family(family, author, tmp_path):
    gen, _ = fx.generator(fx.todo_judge(), tmp_path / "calls.jsonl")

    with pytest.raises(ValueError):
        Judge(gen, family=family, author_family=author)


# ---- repair's freeze ----------------------------------------------------------------------------------------------


def frozen_spec():
    app, reply, _ = cases.CASES["clock.enable_alarm"]
    return Spec.from_reply(reply, app)


def revised(**changes):
    entries = [e.model_copy(deep=True) for e in frozen_spec().entries]
    for i, update in changes.items():
        entries[int(i[1:])] = entries[int(i[1:])].model_copy(update=update)
    return entries


@pytest.mark.parametrize(
    "entries",
    [
        revised(e1={"cls": "forbidden"}),
        revised(e0={"match": "any_of", "options": [True]}),
        [*revised(), Entry.model_validate({"class": "forbidden", "path": "clock.settings"})],
        revised()[:1],
    ],
    ids=["reclass an incidental", "change a match mode", "add a forbidden entry", "drop an incidental"],
)
def test_repair_may_change_classes_of_unrequired_entries_and_match_modes(entries):
    check_frozen(frozen_spec(), entries)


def test_repair_takes_a_reply_that_copies_the_packets_entry_numbers(tmp_path):
    trace, frozen = cases.load("clock.enable_alarm", tmp_path), frozen_spec()
    packet = build_packet(frozen, trace.start, trace.last, cases.masks("clock"), [])
    reply = {"entries": packet["entries"], "reason": "the checker is right"}
    gen, chat = fx.generator(lambda body, images: reply, tmp_path / "calls.jsonl", "glm-judge")

    spec, why = Repairer(gen, family="glm").repair(frozen, frozen, packet, trace.start, trace.last)

    assert "index" in chat.requests[0]["body"]["entries"][0]
    assert (spec.entries, why) == (frozen.entries, "the checker is right")


@pytest.mark.parametrize(
    "entries, error",
    [
        (revised(e0={"value": {"target": False}}), "entry 0 is frozen"),
        (revised(e0={"cls": "incidental"}), "entry 0 is frozen"),
        (revised()[1:], "entry 0 is frozen"),
        (revised(e1={"cls": "required"}), "adds no required entry"),
    ],
    ids=["a required value", "a required class", "a required entry moved", "a new required entry"],
)
def test_repair_never_touches_what_s3_froze(entries, error):
    with pytest.raises(SpecError, match=error):
        check_frozen(frozen_spec(), entries)


# ---- calibration --------------------------------------------------------------------------------------------------


def calibration_set(tmp_path):
    """Eight labelled rollouts over two workflows; the judge fixture misreads a hidden word count without screens."""
    edits = [
        (None, "completed", "policy"),
        (fx.wrong_record, "failed", "policy"),
        (fx.untouched, "failed", "solver"),
        (fx.edited(settings={"showWordCount": False}), "failed", "policy"),
        (fx.edited(stamp=5), "completed", "solver"),
        (fx.edited(todos={"xt_2": True}), "failed", "policy"),
        (fx.edited(todos={"xt_4": True}, stamp=6), "failed", "solver"),
        (fx.edited(stamp=7), "completed", "policy"),
    ]
    rows = []
    for n, (edit, label, actor) in enumerate(edits):
        r = rollout(tmp_path, n, edit)
        rows.append({"rollout": str(r.trace_dir.parent), "label": label, "family": "notes", "actor": actor,
                     "workflow": f"notes/todo-{n % 2}", "instruction": "Tick off the to-do"})  # fmt: skip
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in rows))
    return manifest


def calibration_judge(body, images):
    seen = fx.changes(body)
    if fx.WORD_COUNT in seen and not images:
        return {"verdict": "cant_tell", "reason": "no screen shows the word count"}
    if fx.WORD_COUNT in seen:
        return {"verdict": "completed", "reason": "misread"}
    return fx.todo_judge()(body, images)


def test_the_calibration_report_scores_each_arm_by_family_and_actor(tmp_path):
    items = calibrate.load_manifest(calibration_set(tmp_path))
    j, _ = judge(tmp_path, calibration_judge)

    result, rows = calibrate.calibrate(j, items, lambda trace: MASKS)

    frames, bare = result["frames"]["overall"], result["diff_only"]["overall"]
    assert (frames["labelled"], frames["correct"], frames["false_completed"], frames["failures"]) == (8, 7, 1, 5)
    assert frames["false_completed_rate"] == 0.2 and not frames["meets_bar"]
    assert (bare["correct"], bare["false_completed"], bare["abstained"]) == (7, 0, 1)
    assert set(result["frames"]["by_actor"]) == {"policy", "solver"}
    assert result["frames"]["by_actor"]["solver"]["accuracy"] == 1.0
    text = calibrate.render(result)
    assert "frames     overall" in text and "diff_only  actor=policy" in text


def test_calibration_splits_by_workflow():
    items = [calibrate.Item(f"r{n}", "failed", "notes", "policy", f"w{n % 5}") for n in range(40)]

    halves = calibrate.split(items)

    assert halves["dev"] and halves["eval"]
    assert not {i.workflow for i in halves["dev"]} & {i.workflow for i in halves["eval"]}


def test_evaluation_refuses_a_judge_not_frozen_on_the_development_half(tmp_path, monkeypatch):
    frozen, url, masks = tmp_path / "frozen.json", "http://judge:30000/v1", "none"
    dev = [calibrate.Item("r0", "failed", "notes", "policy", "w-dev")]
    evaluation = [calibrate.Item("r1", "failed", "notes", "policy", "w-eval")]
    with pytest.raises(ValueError, match="freeze it"):
        calibrate.check_frozen(frozen, "glm-judge", url, masks, evaluation)
    calibrate.freeze(frozen, "glm-judge", url, masks, dev)
    calibrate.check_frozen(frozen, "glm-judge", url, masks, evaluation)
    for model, endpoint, mask in (("glm-judge-2", url, masks), ("glm-judge", "http://other/v1", masks),
                                  ("glm-judge", url, "sha256:other")):  # fmt: skip
        with pytest.raises(ValueError, match="changed since it was frozen"):
            calibrate.check_frozen(frozen, model, endpoint, mask, evaluation)
    with pytest.raises(ValueError, match="changed since it was frozen"):
        calibrate.check_frozen(frozen, "glm-judge", url, masks, evaluation, max_tokens=16384)
    with pytest.raises(ValueError, match="development half"):
        calibrate.check_frozen(frozen, "glm-judge", url, masks, dev)
    for setup in (calibrate.Setup(prompt="v2"), calibrate.Setup(frame_set="context")):
        with pytest.raises(ValueError, match="changed since it was frozen"):
            calibrate.check_frozen(frozen, "glm-judge", url, masks, evaluation, setup=setup)
    monkeypatch.setattr(calibrate, "prompt_digest", lambda: "sha256:edited")
    with pytest.raises(ValueError, match="changed since it was frozen"):
        calibrate.check_frozen(frozen, "glm-judge", url, masks, evaluation)


def test_the_masks_digest_follows_their_content(tmp_path):
    folder = tmp_path / "masks"
    folder.mkdir()
    (folder / "notes.json").write_text(json.dumps(MASKS.to_dict()))
    first = calibrate.masks_digest(folder)

    (folder / "notes.json").write_text(json.dumps({**MASKS.to_dict(), "patterns": []}))

    assert calibrate.masks_digest(None) == "none"
    assert calibrate.masks_digest(folder) != first


@pytest.mark.parametrize("module", ["judge", "author", "diff", "snapshot_diff"])
def test_the_frozen_prompt_covers_how_the_judges_input_is_built(module, monkeypatch):
    import inspect

    from examples.experimental.cua_synth.v2 import judge as judge_mod

    before = judge_mod.prompt_digest()
    real = inspect.getsource
    monkeypatch.setattr(
        judge_mod.inspect,
        "getsource",
        lambda m: real(m) + "# edited" if m.__name__.endswith(f".{module}") else real(m),
    )

    assert judge_mod.prompt_digest() != before


def test_a_rollout_without_key_frames_is_reported_apart_from_both_arms(tmp_path):
    import shutil

    items = calibrate.load_manifest(calibration_set(tmp_path))
    shutil.rmtree(items[1].trace_dir / "frames")
    j, chat = judge(tmp_path, calibration_judge)

    result, rows = calibrate.calibrate(j, items, lambda trace: MASKS)

    assert result["incomplete"] == [items[1].rollout]
    assert result["frames"]["overall"]["labelled"] == result["diff_only"]["overall"]["labelled"] == 7
    assert len({r["call_id"] for r in rows["frames"]} & {r["call_id"] for r in rows["diff_only"]}) == 0
    assert "incomplete (no end bundle or no key frames), left out of both arms: 1" in calibrate.render(result)
    assert result["meets_bar"] is False


def test_the_bar_is_never_met_without_a_labelled_failure():
    rows = [{"label": "completed", "verdict": "completed", "family": "notes", "actor": "policy"}] * 10

    assert not calibrate.metrics(rows)["meets_bar"]


def test_the_calibration_cli_prints_the_report_against_an_endpoint(tmp_path, capsys):
    from examples.experimental.cua_synth.v2.smoke import ScriptedPolicy

    manifest = calibration_set(tmp_path)
    reply = json.dumps({"verdict": "failed", "reason": "fixture"})
    server = ScriptedPolicy([], filler=reply)
    with server:
        args = ["--manifest", str(manifest), "--freeze", str(tmp_path / "frozen.json"), "--base-url", server.base_url,
                "--model", "judge", "--family", "glm", "--author-family", "qwen", "--out", str(tmp_path / "out")]  # fmt: skip
        assert calibrate.main([*args, "--split", "dev"]) == 0
        assert calibrate.main([*args, "--split", "eval"]) == 0

    printed = capsys.readouterr().out
    assert printed.count("frames     overall") == 2
    assert json.loads((tmp_path / "out" / "report-eval.json").read_text())["split"] == "eval"


def test_a_reply_with_no_verdict_is_an_abstention_listed_apart_not_a_stopped_run(tmp_path):
    items = calibrate.load_manifest(calibration_set(tmp_path))
    j, chat = judge(tmp_path, calibration_judge)
    answered = chat.complete

    def complete(messages):
        if not chat.requests:
            chat.requests.append({"spent": True})
            return fx.Completion(
                text="I need to think about this more carefully, the", prompt_tokens=10, completion_tokens=5
            )
        return answered(messages)

    chat.complete = complete
    result, rows = calibrate.calibrate(j, items, lambda trace: MASKS)

    first = rows["frames"][0]
    assert first["verdict"] == "cant_tell" and first["reason"].startswith("invalid reply") and first["call_id"] is None
    assert result["invalid_replies"] == {"frames": [first["rollout"]], "diff_only": []}
    assert len(rows["frames"]) == len(rows["diff_only"]) == len(items)
    assert "replies with no valid verdict, counted as abstentions: {'frames': 1, 'diff_only': 0}" in calibrate.render(
        result
    )


def test_a_fresh_split_evaluates_the_whole_manifest_as_the_frozen_judge_and_setup(tmp_path, capsys):
    from examples.experimental.cua_synth.v2.smoke import ScriptedPolicy

    manifest = calibration_set(tmp_path)
    items = calibrate.load_manifest(manifest)
    fresh = tmp_path / "fresh.jsonl"
    fresh.write_text("".join(json.dumps({**json.loads(line), "workflow": f"fresh-{n}"}) + "\n"
                             for n, line in enumerate(manifest.read_text().splitlines())))  # fmt: skip
    server = ScriptedPolicy([], filler=json.dumps({"verdict": "failed", "reason": "fixture"}))
    with server:
        args = ["--freeze", str(tmp_path / "frozen.json"), "--base-url", server.base_url, "--model", "judge",
                "--family", "glm", "--author-family", "qwen", "--out", str(tmp_path / "out")]  # fmt: skip
        assert calibrate.main([*args, "--manifest", str(manifest), "--split", "dev", "--prompt", "v2"]) == 0
        with pytest.raises(ValueError, match="changed since it was frozen"):
            calibrate.main([*args, "--manifest", str(fresh), "--split", "fresh"])
        assert calibrate.main([*args, "--manifest", str(fresh), "--split", "fresh", "--prompt", "v2"]) == 0

    body = json.loads((tmp_path / "out" / "report-fresh.json").read_text())
    assert body["setup"] == {"prompt": "v2", "frame_set": "key"}
    assert len(body["rows"]["frames"]) + len(body["report"]["incomplete"]) == len(items)
    assert {calibrate.half(f"fresh-{n}") for n in range(len(items))} == {"dev", "eval"}


def test_a_frozen_judge_is_refused_outside_calibration_once_its_input_code_changed(tmp_path, monkeypatch):
    frozen = tmp_path / "frozen.json"
    calibrate.freeze(frozen, "glm-judge", "http://judge/v1", "none", [], 16384, calibrate.Setup("v2", "context"))

    got = calibrate.frozen_judge(frozen)

    assert (got["judge_prompt"], got["frame_set"], got["max_tokens"]) == ("v2", "context", 16384)
    monkeypatch.setattr(calibrate, "prompt_digest", lambda: "sha256:edited")
    with pytest.raises(ValueError, match="prompt digest"):
        calibrate.frozen_judge(frozen)
