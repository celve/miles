"""P3's MobileGym measurement on fixture rollouts: blind packets, the manifest's labels, the solver table, latency, and
calibration masks for upstream tasks (design §5, A1)."""

import json

import pytest
from examples.experimental.cua_synth.v2 import calibrate, p3
from examples.experimental.cua_synth.v2.bundle import Trace

from tests.fast.examples.experimental.cua_synth.v2 import author_cases as cases
from tests.fast.examples.experimental.cua_synth.v2 import s5_cases as fx

TASK = "notes.AddNewTodo"


def candidate(tmp_path, task=TASK):
    c = next(c for c in p3.candidates() if c.id == task)
    c.save(tmp_path / "candidates" / task)
    return c


SHOWN = "Add a to-do on the date the reset rendered"


def rollout(tmp_path, n, *, task=TASK, folder="rollouts", edit=None, reward=0.0, valid=True, shown=SHOWN, passed=None):
    r = fx.write_rollout(tmp_path / "candidates" / task / folder, n, edit, reward=reward, valid=valid)
    body = json.loads((r.trace_dir.parent / "rollout.json").read_text())
    passed = float(reward == 1.0) if passed is None else passed
    report = (
        {"reward": reward, "is_correct": reward == 1.0, "signals": {"passed": passed}} if passed != "unscored" else {}
    )
    body["pillar1"] |= {"details": json.dumps(report)} if report else {}
    (r.trace_dir.parent / "rollout.json").write_text(json.dumps(body))
    if shown is not None:
        first = {"stage": "s4-policy", "context": {"rollout": f"{folder}/{n}", "turn": 1}, "messages": [
            {"role": "system", "content": "rules"},
            {"role": "user", "content": [{"type": "text", "text": "<image>"}, {"type": "text", "text": f"Task: {shown}"}]},
        ]}  # fmt: skip
        with (tmp_path / "candidates" / task / "calls.jsonl").open("a") as log:
            log.write(json.dumps(first) + "\n")
    return r


def test_every_upstream_train_task_is_a_candidate_and_its_workflow_is_the_task():
    found = p3.candidates()
    assert len(found) == 160 and len({c.id for c in found}) == 160
    assert all(c.record.reset["task_id"] == c.id and c.record.verify["lang"] == "mobilegym-judge" for c in found)
    assert {calibrate.half(c.id) for c in found} == {"dev", "eval"}


def test_the_test_split_is_mobilegyms_benchmark_tasks_none_shared_with_train():
    train, test = p3.candidates(), p3.candidates(split="test")

    assert len(test) == 256 and not {c.id for c in test} & {c.id for c in train}
    assert all(c.record.split == "held_out" and c.record.reset["task_id"] == c.id for c in test)
    assert {c.record.template for c in test} == {c.record.template for c in train}
    with pytest.raises(ValueError, match="test tasks"):
        p3.candidates([TASK], split="test")


def test_a_packet_shows_frames_answer_and_masked_changes_and_nothing_that_names_the_actor_or_the_verdict(tmp_path):
    assert candidate(tmp_path).record.instruction != SHOWN
    r = rollout(tmp_path, 0, reward=1.0)
    rollout(tmp_path, 1, valid=False)
    masks = tmp_path / "masks"
    masks.mkdir()
    (masks / "notes.json").write_text(json.dumps(cases.masks("notes").to_dict()))

    key = p3.write_packets(p3.rollouts(tmp_path), tmp_path / "packets", masks)

    assert list(key.values()) == [str(r.trace_dir.parent)]
    pid = next(iter(key))
    assert TASK not in pid
    body = json.loads((tmp_path / "packets" / pid / "packet.json").read_text())
    assert set(body) == {"schema", "packet", "instruction", "final_answer", "apps", "changes", "frames"}
    assert body["instruction"] == SHOWN and body["final_answer"] == "done"
    assert [c["path"] for c in body["changes"]] == [fx.DONE, "notes.todos[id=xt_1].updatedAt"]
    assert len(body["frames"]) == len(list((tmp_path / "packets" / pid / "frames").iterdir())) > 1
    text = json.dumps(body)
    assert not any(word in text for word in ("state_success", "reward", "policy", "iter_39", "verifier"))


def test_the_manifest_takes_a_decided_independent_label_over_the_verifiers_and_drops_cant_tell(tmp_path):
    candidate(tmp_path)
    agree, overturned, unsure, unlabelled = (rollout(tmp_path, n, reward=float(n % 2)) for n in range(4))
    labels = {p3.packet_id(str(r.trace_dir.parent)): {"label": label}
              for r, label in ((agree, "failed"), (overturned, "failed"), (unsure, "cant_tell"))}  # fmt: skip

    manifest, table = p3.manifest_rows(p3.rollouts(tmp_path), labels, "policy", require=frozenset())

    assert [(t["verifier"], t["independent"], t["used"]) for t in table] == [
        ("failed", "failed", "failed"),
        ("completed", "failed", "failed"),
        ("failed", "cant_tell", None),
        ("completed", None, "completed"),
    ]
    assert [m["label"] for m in manifest] == ["failed", "failed", "completed"]
    assert {m["workflow"] for m in manifest} == {TASK} and all(m["family"] == "notes" for m in manifest)
    assert {m["instruction"] for m in manifest} == {SHOWN}
    items = [calibrate.Item(**m) for m in manifest]
    assert calibrate.split(items)[calibrate.half(TASK)] == items


def test_the_verifiers_label_is_its_state_verdict_not_the_episodes_correctness(tmp_path):
    candidate(tmp_path)
    right_state_never_done = rollout(tmp_path, 0, reward=0.5, passed=1.0)
    unscored = rollout(tmp_path, 1, passed="unscored")
    rollout(tmp_path, 2, reward=0.5, passed=0.0)

    manifest, table = p3.manifest_rows(p3.rollouts(tmp_path), {}, "policy", require=frozenset())

    assert [(t["verifier"], t["used"]) for t in table] == [
        ("completed", "completed"),
        (None, None),
        ("failed", "failed"),
    ]
    assert [m["rollout"] for m in manifest][0] == str(right_state_never_done.trace_dir.parent)
    assert str(unscored.trace_dir.parent) not in {m["rollout"] for m in manifest}


def test_a_half_that_needs_independent_labels_refuses_a_rollout_without_one(tmp_path):
    candidate(tmp_path)
    labelled, unlabelled = rollout(tmp_path, 0), rollout(tmp_path, 1, reward=1.0)
    labels = {p3.packet_id(str(labelled.trace_dir.parent)): {"label": "cant_tell"}}

    with pytest.raises(ValueError, match="1 rollouts .* no independent label"):
        p3.manifest_rows(p3.rollouts(tmp_path), labels, "policy", require=frozenset({calibrate.half(TASK)}))
    manifest, _ = p3.manifest_rows(p3.rollouts(tmp_path), labels, "policy", require=frozenset())
    assert [m["rollout"] for m in manifest] == [str(unlabelled.trace_dir.parent)]


def test_a_held_out_rollout_needs_an_independent_label_whichever_half_it_hashes_to(tmp_path):
    test_tasks = [c for c in p3.candidates(split="test")]
    task = next(c for c in test_tasks if calibrate.half(c.id) == "dev")
    task.save(tmp_path / "candidates" / task.id)
    rollout(tmp_path, 0, task=task.id, reward=1.0)

    with pytest.raises(ValueError, match="held out have no independent label"):
        p3.manifest_rows(p3.rollouts(tmp_path), {}, "policy")


def test_a_rollout_with_no_logged_first_turn_is_refused_not_given_the_catalog_prompt(tmp_path):
    candidate(tmp_path)
    rollout(tmp_path, 0, shown=None)

    with pytest.raises(ValueError, match="no logged first turn"):
        p3.rollouts(tmp_path)


def test_solver_rates_count_eligible_reward_1_successes_overall_and_on_shared_tasks(tmp_path):
    other = "notes.PinNote"
    for task in (TASK, other):
        candidate(tmp_path, task)
    rollout(tmp_path, 0, reward=1.0)
    rollout(tmp_path, 1)
    rollout(tmp_path, 0, task=other, reward=1.0)
    rollout(tmp_path, 0, folder="solver-glm", reward=1.0)
    rollout(tmp_path, 1, folder="solver-glm", reward=1.0)

    table = p3.success_table(tmp_path)

    assert table["shared_tasks"] == 1
    assert table["rollouts"]["all"] | {"rate": 0} == {"tasks": 2, "rollouts": 3, "successes": 2, "rate": 0,
                                                      "task_mean": 0.75, "tasks_solved": 2}  # fmt: skip
    assert table["rollouts"]["shared"]["rate"] == 0.5 and table["solver-glm"]["shared"]["rate"] == 1.0


def test_latency_reads_every_tasks_call_log_by_stage(tmp_path):
    home = tmp_path / "candidates" / TASK
    home.mkdir(parents=True)
    calls = [{"stage": "s4-policy", "wall_s": w, "error": None} for w in (1.0, 2.0, 3.0, 10.0)]
    calls.append({"stage": "s4-solver-glm-solver", "wall_s": 5.0, "error": "timeout"})
    (home / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))

    got = p3.latency(tmp_path)

    assert got["s4-policy"] | {"mean": 0} == {"calls": 4, "errors": 0, "mean": 0, "p50": 2.0, "p90": 10.0,
                                              "p99": 10.0, "max": 10.0}  # fmt: skip
    assert got["s4-solver-glm-solver"]["errors"] == 1


def test_calibration_masks_join_every_app_of_an_upstream_task(tmp_path):
    r = rollout(tmp_path, 0)
    meta = json.loads((r.trace_dir / "trace.json").read_text())
    meta["record"] = {"task_id": "crossapp.X", "apps": ["notes", "wechat"]}
    (r.trace_dir / "trace.json").write_text(json.dumps(meta))
    folder = tmp_path / "masks"
    folder.mkdir()
    notes = cases.masks("notes")
    wechat = type(notes)(frozenset({("apps", ("wechat", "lastSeen"))}))
    (folder / "notes.json").write_text(json.dumps(notes.to_dict()))
    (folder / "wechat.json").write_text(json.dumps(wechat.to_dict()))

    masks = calibrate.masks_from(folder)(Trace.load(r.trace_dir))

    assert masks.patterns == notes.patterns | wechat.patterns


def test_a_synth_trace_keeps_its_first_apps_masks_as_learned(tmp_path):
    r = rollout(tmp_path, 0)
    meta = json.loads((r.trace_dir / "trace.json").read_text())
    meta["record"] = {"task_id": "synth.x", "synth": {"apps": ["notes", "wechat"]}, "apps": ["notes", "wechat"]}
    (r.trace_dir / "trace.json").write_text(json.dumps(meta))
    folder = tmp_path / "masks"
    folder.mkdir()
    notes = cases.masks("notes")
    (folder / "notes.json").write_text(json.dumps({**notes.to_dict(), "meta": {"app": "notes"}}))
    (folder / "wechat.json").write_text(json.dumps(type(notes)(frozenset({("apps", ("wechat", "x"))})).to_dict()))

    masks = calibrate.masks_from(folder)(Trace.load(r.trace_dir))

    assert masks.patterns == notes.patterns and masks.meta == {"app": "notes"}
