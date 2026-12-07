"""run.py labels the run's sandboxes and, on an E2B backend, sweeps them once its job has stopped, however it ended."""

import importlib.util
import json
import shlex

import pytest
from tests.fast.utils.command_recorder import record_commands

import miles.utils.external_utils.ray_job as ray_job

from . import EXAMPLE_DIR

_spec = importlib.util.spec_from_file_location("harbor_run_launcher", EXAMPLE_DIR / "run.py")
launcher = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(launcher)


@pytest.fixture
def args(monkeypatch):
    monkeypatch.setattr(launcher, "preflight_task_dirs", lambda *a: None)
    monkeypatch.setattr(launcher, "harbor_env_vars", lambda args, agent_worker: {"HARBOR_ENV_TYPE": "e2b"})

    def make(env_type="e2b"):
        return launcher.ScriptArgs(run_id="run-7", harbor_env_type=env_type, e2b_api_key_file="/keys/e2b")

    return make


def _submit_and_sweeps(commands):
    [submit] = [i for i, c in enumerate(commands) if c.startswith("[launcher lifetime] ray job submit")]
    sweeps = [i for i, c in enumerate(commands) if "miles.rollout.agentic.sandbox_run --kill-run run-7" in c]
    env = json.loads(shlex.split(commands[submit].split("--runtime-env-json=", 1)[1])[0])["env_vars"]
    return env, submit, sweeps


def test_the_job_carries_the_run_id_and_the_sweep_follows_it(monkeypatch, args):
    commands = record_commands(monkeypatch)

    launcher.execute(args())

    env, submit, [sweep] = _submit_and_sweeps(commands)
    assert env["MILES_SANDBOX_RUN_ID"] == "run-7"
    assert sweep > submit and "E2B_API_KEY_FILE=/keys/e2b python3 -m" in commands[sweep]


def test_a_launcher_stopped_by_a_signal_still_sweeps(monkeypatch, args):
    commands = record_commands(monkeypatch)
    submit = ray_job._run_launcher_owned_job

    def stopped_by_sigterm(**kwargs):
        submit(**kwargs)
        raise SystemExit(143)

    monkeypatch.setattr(ray_job, "_run_launcher_owned_job", stopped_by_sigterm)

    with pytest.raises(SystemExit):
        launcher.execute(args())

    _, submit_index, [sweep] = _submit_and_sweeps(commands)
    assert sweep > submit_index


def test_a_backend_that_is_not_e2b_is_not_swept(monkeypatch, args):
    commands = record_commands(monkeypatch)

    launcher.execute(args("daytona"))

    assert _submit_and_sweeps(commands)[2] == []
