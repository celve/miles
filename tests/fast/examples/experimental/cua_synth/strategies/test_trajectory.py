"""Trajectory converters on recorded rows: LIN-3739's MobileGym train-split eval and LIN-3676's Harbor trials."""

import json
from pathlib import Path

from examples.experimental.cua_synth.strategies.trajectory import convert, load_catalog, load_trajectories, main

FIXTURES = Path(__file__).parent / "fixtures"
MOBILEGYM = FIXTURES / "mobilegym_eval_train_i29.jsonl"
HARBOR = FIXTURES / "harbor_trials_lin3676.jsonl"


def test_mobilegym_eval_rows_keep_ordered_goal_checks_and_flag_aborts_as_infra():
    trajs = {t.task_id: t for t in convert("mobilegym-eval", [MOBILEGYM], {})}
    assert trajs["calendar.CreateEvent"].success and trajs["calendar.CreateEvent"].world_id == "calendar"
    assert trajs["bilibili.FavVideoAndCountTask"].infra_error == "ModelCallFailed"
    max_steps = trajs["redbook.LikeFirstFeedNote"]
    assert not max_steps.success and max_steps.infra_error is None and max_steps.stop_reason
    progress = [
        t for t in trajs.values() if not t.success and t.infra_error is None and any(c.passed for c in t.checks)
    ]
    assert progress and all(c.expected is not None or c.passed for t in progress for c in t.checks)


def test_harbor_trials_split_learner_outcomes_from_infra():
    trajs = convert("harbor-trials", [HARBOR], {})
    learner = [t for t in trajs if t.infra_error is None]
    assert [t.task_id for t in learner] == ["622de2-d10-m1", "4d03aa-d16-m1"]
    assert learner[1].stop_reason == "AgentTimeoutError"
    assert [c.name for c in learner[1].checks if c.passed] == ["check_parking_plan.py:drop_off_calendar_event"]
    assert sorted(t.infra_error for t in trajs if t.infra_error) == [
        "CancelledError",
        "SandboxException",
        "no_rewards",
    ]


def test_harbor_native_result_json_and_a_catalog_override(tmp_path):
    trial = tmp_path / "4d03aa-d16-m1__x" / "result.json"
    trial.parent.mkdir()
    trial.write_text(json.dumps({
        "task_name": "4d03aa-d16-m1", "trial_name": "4d03aa-d16-m1__x",
        "verifier_result": {"rewards": {"reward": 1.0, "check.py:a": 1}}, "exception_info": None,
    }))  # fmt: skip
    catalog = tmp_path / "catalog.jsonl"
    catalog.write_text(json.dumps({"task_id": "4d03aa-d16-m1", "world_id": "4d03aa", "instruction": "Plan parking."}))
    (t,) = convert("harbor-trials", [trial], load_catalog(catalog))
    assert (t.world_id, t.instruction, t.success, t.infra_error) == ("4d03aa", "Plan parking.", True, None)


def test_cli_writes_trajectories_and_counts(tmp_path, capsys):
    out = tmp_path / "t.jsonl"
    summary = main(["--format", "mobilegym-eval", "--out", str(out), str(MOBILEGYM)])
    assert summary == {
        "trajectories": 11,
        "worlds": 3,
        "success": 5,
        "failure_with_progress": 1,
        "failure": 4,
        "infra": 1,
    }
    assert len(load_trajectories([out])) == 11
