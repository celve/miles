import copy
import dataclasses
import json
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

    assert len(attempts) == len(list(HARBOR_JOB.glob("*/result.json")))
    fix_git = next(a for a in attempts if a.task_id == "fix-git")
    assert (fix_git.success, fix_git.score, fix_git.failure) == (True, 1.0, None)
    assert fix_git.model == "qwen3.8-27b"
    assert fix_git.input_tokens > 0 and fix_git.output_tokens > 0 and fix_git.steps > 0 and fix_git.wall_seconds > 0


def test_harbor_agent_timeout_keeps_its_verdict():
    trial = copy.deepcopy(_harbor_trial("fix-git"))
    trial["verifier_result"] = {"rewards": {"reward": 0.0}}
    trial["exception_info"] = {"exception_type": "AgentTimeoutError", "exception_message": "agent ran 900 s"}

    attempt = results.harbor_attempt(trial, source="t", **HARBOR_LABELS)

    assert (attempt.success, attempt.failure, attempt.excluded) == (False, "timeout", False)


@pytest.mark.parametrize(
    ("exception_type", "failure"),
    [
        ("ConnectionError", "infra"),
        ("EnvironmentStartTimeoutError", "infra"),
        ("AgentSetupTimeoutError", "setup"),
        ("RewardFileNotFoundError", "grader"),
        (None, "grader"),
        ("ContextLengthExceededError", "format"),
    ],
)
def test_harbor_trial_without_reward_is_classified(exception_type, failure):
    trial = copy.deepcopy(_harbor_trial("fix-git"))
    trial["verifier_result"] = None
    trial["exception_info"] = {"exception_type": exception_type, "exception_message": "x"} if exception_type else None

    attempt = results.harbor_attempt(trial, source="t", **HARBOR_LABELS)

    assert attempt.failure == failure
    assert attempt.excluded == (failure != "format")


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


def test_report_counts_denominator_scored_and_exclusions():
    rows = _rows(
        results.convert_osworld(OSWORLD_RUN, task_list=OSWORLD_RUN / "test_list.json", model="m", **OSWORLD_LABELS)
    ) + _rows(results.convert_harbor(HARBOR_JOB, **HARBOR_LABELS))

    text = results.report(rows)

    assert "| osworld-verified | test | gui | m | on | 4 | 2 | 2 | 1/2 = 0.500 | 0.250 | 0.500 | 0 | 0 |" in text
    assert "`vlc/59f21cfb-0120-4326-b255-a5b827b38967`" in text and "missing" in text
    assert "| terminal-bench | 2.0 | terminal | qwen3.8-27b | off |" in text


def test_excluded_attempt_cannot_carry_a_verdict():
    with pytest.raises(ValueError):
        results.Attempt(
            task_id="t", benchmark="b", release="r", mode="m", model="x", thinking="off", attempt="a",
            success=False, score=0.0, failure="infra",
        )  # fmt: skip
