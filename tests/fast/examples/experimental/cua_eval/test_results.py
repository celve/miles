import copy
import dataclasses
import json
import shutil
from pathlib import Path

import pytest

from examples.experimental.cua_eval import results

FIXTURES = Path(__file__).parent / "fixtures"
HARBOR_JOB = FIXTURES / "harbor" / "tb2-5-off"
OSWORLD_RUN = FIXTURES / "osworld"
HARBOR_LABELS = dict(benchmark="terminal-bench", release="2.0", mode="terminal", thinking="off")
OSWORLD_LABELS = dict(benchmark="osworld-verified", release="test", mode="gui", thinking="on")


def _harbor_trial(task: str) -> dict:
    (path,) = HARBOR_JOB.glob(f"{task}__*/result.json")
    return json.loads(path.read_text())


def _rows(attempts) -> list[dict]:
    return [dataclasses.asdict(a) for a in attempts]


def test_harbor_job_converts_every_trial():
    attempts = results.convert_harbor(HARBOR_JOB, **HARBOR_LABELS)

    assert len(attempts) == 5
    fix_git = next(a for a in attempts if a.task_id == "fix-git")
    assert (fix_git.success, fix_git.score, fix_git.failure) == (True, 1.0, None)
    assert fix_git.model == "qwen3.8-27b"
    assert fix_git.input_tokens > 0 and fix_git.output_tokens > 0 and fix_git.steps > 0 and fix_git.wall_seconds > 0


def _convert_one(trial: dict) -> results.Attempt:
    return results.harbor_attempt(trial, model="qwen3.8-27b", source="t", **HARBOR_LABELS)


def test_harbor_agent_timeout_keeps_its_verdict():
    trial = copy.deepcopy(_harbor_trial("fix-git"))
    trial["verifier_result"] = {"rewards": {"reward": 0.0}}
    trial["exception_info"] = {"exception_type": "AgentTimeoutError", "exception_message": "agent ran 900 s"}

    attempt = _convert_one(trial)

    assert (attempt.success, attempt.failure, attempt.excluded) == (False, "timeout", False)


def test_harbor_reward_harbor_marks_invalid_is_excluded():
    trial = copy.deepcopy(_harbor_trial("fix-git"))
    trial["verifier_result"] = {"rewards": {"reward": 0.0}}
    trial["exception_info"] = {"exception_type": "ApiConnectionError", "exception_message": "endpoint unreachable"}
    trial["reward_valid"] = False

    attempt = _convert_one(trial)

    assert (attempt.success, attempt.score, attempt.failure) == (None, None, "infra")


@pytest.mark.parametrize(
    ("exception_type", "failure"),
    [
        ("ConnectionError", "infra"),
        ("EnvironmentStartTimeoutError", "infra"),
        ("AgentSetupTimeoutError", "setup"),
        ("RewardFileNotFoundError", "grader"),
        (None, "grader"),
    ],
)
def test_harbor_trial_without_reward_is_excluded_by_cause(exception_type, failure):
    trial = copy.deepcopy(_harbor_trial("fix-git"))
    trial["verifier_result"] = None
    trial["reward_valid"] = False
    trial["exception_info"] = {"exception_type": exception_type, "exception_message": "x"} if exception_type else None

    attempt = _convert_one(trial)

    assert (attempt.failure, attempt.excluded) == (failure, True)


def test_harbor_interrupted_job_keeps_its_declared_denominator(tmp_path):
    job = tmp_path / "job"
    shutil.copytree(HARBOR_JOB, job)
    (trial_result,) = job.glob("regex-log__*/result.json")
    trial_result.unlink()
    job_result = json.loads((job / "result.json").read_text())
    job_result["n_total_trials"] = 7
    (job / "result.json").write_text(json.dumps(job_result))

    attempts = results.convert_harbor(job, **HARBOR_LABELS)

    missing = [a for a in attempts if a.failure == "missing"]
    assert len(attempts) == 7
    assert sorted(a.task_id for a in missing) == ["<not started>", "<not started>", "regex-log"]
    assert {a.model for a in attempts} == {"qwen3.8-27b"}


def test_harbor_regrade_source_cache_is_not_a_trial(tmp_path):
    job = tmp_path / "job"
    shutil.copytree(HARBOR_JOB, job)
    (job / ".sources" / "1b2c").mkdir(parents=True)

    attempts = results.convert_harbor(job, **HARBOR_LABELS)

    assert len(attempts) == 5 and not any(a.failure for a in attempts)


def test_harbor_archive_keeping_only_trial_results_converts_every_trial(tmp_path):
    job = tmp_path / "job"
    shutil.copytree(HARBOR_JOB, job)
    for trial_config in job.glob("*/config.json"):
        trial_config.unlink()

    attempts = results.convert_harbor(job, **HARBOR_LABELS)

    assert [a.success for a in attempts] == [True] * 5


def test_harbor_job_with_more_trials_than_declared_is_refused(tmp_path):
    job = tmp_path / "job"
    shutil.copytree(HARBOR_JOB, job)
    job_result = json.loads((job / "result.json").read_text())
    job_result["n_total_trials"] = 4
    (job / "result.json").write_text(json.dumps(job_result))

    with pytest.raises(SystemExit):
        results.convert_harbor(job, **HARBOR_LABELS)


def test_harbor_truncated_turn_keeps_its_verdict_with_a_length_flag():
    trial = copy.deepcopy(_harbor_trial("fix-git"))
    trial["verifier_result"] = {"rewards": {"reward": 0.0}}
    trial["exception_info"] = {"exception_type": "SingleTurnMaxSeqLenExceededError", "exception_message": "x"}

    attempt = _convert_one(trial)

    assert (attempt.success, attempt.failure) == (False, "length")


def test_osworld_second_resolution_timestamps_parse_exactly(tmp_path):
    task_dir = tmp_path / "os" / "t1"
    task_dir.mkdir(parents=True)
    (task_dir / "result.txt").write_text("1.0\n")
    steps = [
        {"step_num": 1, "action_timestamp": "20260609@103005"},
        {"step_num": 2, "action_timestamp": "20260609@103050"},
    ]
    (task_dir / "traj.jsonl").write_text("".join(json.dumps(step) + "\n" for step in steps))

    (attempt,) = results.convert_osworld(tmp_path, task_list=None, model="m", **OSWORLD_LABELS)

    assert attempt.wall_seconds == 45.0


def test_osworld_run_scores_results_and_names_the_rest():
    attempts = results.convert_osworld(
        OSWORLD_RUN, task_list=OSWORLD_RUN / "test_list.json", model="MiniMax-M3", **OSWORLD_LABELS
    )
    by_task = {a.task_id: a for a in attempts}

    chrome = by_task["chrome/121ba48f-9e17-48ce-9bc6-a4fb17a7ebba"]
    assert (chrome.success, chrome.score, chrome.steps, chrome.wall_seconds) == (True, 1.0, 90, 1423.4)
    gimp = by_task["gimp/2a729ded-3296-423d-aec4-7dd55ed5fbb3"]
    assert (gimp.success, gimp.score, gimp.steps) == (False, 0.0, 100)
    errored = by_task["vlc/59f21cfb-0120-4326-b255-a5b827b38967"]
    assert (errored.failure, errored.success) == ("infra", None)
    assert "ConnectionError" in errored.failure_detail
    assert by_task["vlc/bba3381f-b5eb-4439-bd9e-80c22218d5a7"].failure == "missing"


def test_osworld_qwen_runner_error_entry_is_infra_with_its_cause(tmp_path):
    task_dir = tmp_path / "os" / "94d95f96-9699-4208-98ba-3c3119edf9c2"
    task_dir.mkdir(parents=True)
    # run_multienv_qwen.py appends only this line on an exception, with no error.json.
    (task_dir / "traj.jsonl").write_text(json.dumps({"Error": "os/94d95f96 - VM reset timed out"}) + "\n")

    (attempt,) = results.convert_osworld(tmp_path, task_list=None, model="m", **OSWORLD_LABELS)

    assert (attempt.failure, attempt.failure_detail) == ("infra", "os/94d95f96 - VM reset timed out")


def test_report_counts_denominator_scored_and_exclusions():
    rows = _rows(
        results.convert_osworld(OSWORLD_RUN, task_list=OSWORLD_RUN / "test_list.json", model="m", **OSWORLD_LABELS)
    ) + _rows(results.convert_harbor(HARBOR_JOB, **HARBOR_LABELS))

    text = results.report(rows)

    assert (
        "| osworld-verified | test | gui | m | on | 4 | 2 | 2 | 1/2 = 0.500 | 0.250 | 0.500 (2) | 0 | 0 | 0 |" in text
    )
    assert "`vlc/59f21cfb-0120-4326-b255-a5b827b38967`" in text and "missing" in text
    assert "| terminal-bench | 2.0 | terminal | qwen3.8-27b | off |" in text


def test_report_means_only_native_scores():
    row = dict(task_id="t", benchmark="b", release="r", mode="m", model="x", thinking="off", attempt="a")
    rows = [{**row, "success": True, "score": None}, {**row, "attempt": "b", "success": False, "score": 0.5}]

    assert "| 2 | 2 | 0 | 1/2 = 0.500 | 0.500 | 0.500 (1) |" in results.report(rows)


@pytest.mark.parametrize(("success", "failure"), [(False, "infra"), (None, None)])
def test_attempt_has_a_verdict_exactly_when_scored(success, failure):
    with pytest.raises(ValueError):
        results.Attempt(
            task_id="t", benchmark="b", release="r", mode="m", model="x", thinking="off", attempt="a",
            success=success, score=None, failure=failure,
        )  # fmt: skip
