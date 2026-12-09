"""Trajectory converters on recorded rows: LIN-3739's MobileGym evals, LIN-3676's Harbor trials, #200's task map."""

import json
from pathlib import Path

from examples.experimental.cua_synth.strategies.trajectory import (
    CatalogEntry,
    convert,
    load_catalog,
    load_trajectories,
    main,
)

FIXTURES = Path(__file__).parent / "fixtures"
MOBILEGYM = FIXTURES / "mobilegym_eval_train_i29.jsonl"
MOBILEGYM_HELD_OUT = FIXTURES / "mobilegym_eval_test_i29_p1_head.jsonl"
TASK_MAP = (
    FIXTURES / "browser_page_tasks_subset.jsonl"
)  # rows of #200's adapters/browser_page_tasks.jsonl at c412c9463
HARBOR = FIXTURES / "harbor_trials_lin3676.jsonl"
HARBOR_TASKS = ["622de2-d10-m1", "4d03aa-d16-m1", "16bfe8-d10-h2", "08951d-d11-h1", "08951d-d11-h2"]


def _harbor_catalog():
    return {t: CatalogEntry(task_id=t, world_id=f"wildawm.{t[:6]}") for t in HARBOR_TASKS}


def test_mobilegym_eval_rows_keep_ordered_goal_checks_and_flag_aborts_as_infra():
    trajs, uncatalogued = convert("mobilegym-eval", [MOBILEGYM], load_catalog(TASK_MAP))
    trajs = {t.task_id: t for t in trajs}
    assert uncatalogued == 0 and trajs["calendar.CreateEvent"].success
    assert trajs["calendar.CreateEvent"].world_id == "calendar" and trajs["calendar.CreateEvent"].instruction
    assert trajs["bilibili.FavVideoAndCountTask"].infra_error == "ModelCallFailed"
    max_steps = trajs["redbook.LikeFirstFeedNote"]
    assert not max_steps.success and max_steps.infra_error is None and max_steps.stop_reason


def test_benchmark_held_out_rows_never_become_trajectories():
    trajs, uncatalogued = convert("mobilegym-eval", [MOBILEGYM_HELD_OUT, MOBILEGYM], load_catalog(TASK_MAP))
    held_out = {json.loads(line)["task_id"] for line in MOBILEGYM_HELD_OUT.read_text().splitlines()}
    assert uncatalogued == len(held_out) == 6 and not held_out & {t.task_id for t in trajs}


def test_harbor_trials_split_learner_outcomes_from_infra():
    trajs, _ = convert("harbor-trials", [HARBOR], _harbor_catalog())
    learner = [t for t in trajs if t.infra_error is None]
    assert [t.task_id for t in learner] == ["622de2-d10-m1", "4d03aa-d16-m1"]
    assert learner[1].stop_reason == "AgentTimeoutError" and learner[1].world_id == "wildawm.4d03aa"
    assert [c.name for c in learner[1].checks if c.passed] == ["check_parking_plan.py:drop_off_calendar_event"]
    assert sorted(t.infra_error for t in trajs if t.infra_error) == [
        "CancelledError",
        "SandboxException",
        "no_rewards",
    ]
    assert convert("harbor-trials", [HARBOR], {}) == ([], 5)


def test_harbor_native_result_json(tmp_path):
    trial = tmp_path / "4d03aa-d16-m1__x" / "result.json"
    trial.parent.mkdir()
    trial.write_text(json.dumps({
        "task_name": "4d03aa-d16-m1", "trial_name": "4d03aa-d16-m1__x",
        "verifier_result": {"rewards": {"reward": 1.0, "check.py:a": 1}}, "exception_info": None,
    }))  # fmt: skip
    catalog = {"4d03aa-d16-m1": CatalogEntry(task_id="4d03aa-d16-m1", world_id="4d03aa", instruction="Plan parking.")}
    ((t,), _) = convert("harbor-trials", [trial], catalog)
    assert (t.world_id, t.instruction, t.success, t.infra_error) == ("4d03aa", "Plan parking.", True, None)


def test_cli_writes_trajectories_and_counts(tmp_path):
    out = tmp_path / "t.jsonl"
    summary = main(
        [
            "--format",
            "mobilegym-eval",
            "--catalog",
            str(TASK_MAP),
            "--out",
            str(out),
            str(MOBILEGYM_HELD_OUT),
            str(MOBILEGYM),
        ]
    )
    assert summary == {
        "trajectories": 12, "uncatalogued": 6, "worlds": 4, "success": 5, "failure_with_progress": 2, "failure": 4, "infra": 1,
    }  # fmt: skip
    assert len(load_trajectories([out])) == 12
