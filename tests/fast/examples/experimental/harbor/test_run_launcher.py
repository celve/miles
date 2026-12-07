"""run.py sweeps its run's sandboxes once the job is confirmed stopped, and only where the launcher holds the key.

The job runs through the real launcher-owned path, its signal handling included; only Ray's job client and the
``ray job stop`` command are fakes.
"""

import importlib.util
import signal
import subprocess

import pytest
from tests.fast.utils.command_recorder import record_commands
from tests.fast.utils.external_utils.conftest import FakeJobSubmissionClient

import miles.utils.external_utils.ray_job as ray_job

from . import EXAMPLE_DIR

_spec = importlib.util.spec_from_file_location("harbor_run_launcher", EXAMPLE_DIR / "run.py")
launcher = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(launcher)

_RUN_LAUNCHER_OWNED_JOB = ray_job._run_launcher_owned_job
_STOP = "[ray job stop]"


@pytest.fixture
def launch(monkeypatch):
    monkeypatch.setattr(launcher, "preflight_task_dirs", lambda *a: None)
    monkeypatch.setattr(launcher, "harbor_env_vars", lambda args, agent_worker: {"HARBOR_ENV_TYPE": "e2b"})
    commands = record_commands(monkeypatch)
    monkeypatch.setattr(ray_job, "_run_launcher_owned_job", _RUN_LAUNCHER_OWNED_JOB)
    client = FakeJobSubmissionClient()
    monkeypatch.setattr(ray_job, "JobSubmissionClient", client.connect)

    def stop(argv, **kwargs):
        commands.append(_STOP)
        return client.stop(argv, **kwargs)

    monkeypatch.setattr(ray_job.subprocess, "run", stop)

    def make(env_type="e2b", agent_worker=""):
        args = launcher.ScriptArgs(
            run_id="run-7", harbor_env_type=env_type, e2b_api_key_file="/keys/e2b", agent_worker=agent_worker
        )
        return args, client, commands

    return make


def _sweeps(commands):
    return [i for i, command in enumerate(commands) if "miles.rollout.agentic.sandbox_run --kill-run" in command]


def _run_uuid(client):
    argv = client.submitted[0]["entrypoint"].split()
    return argv[argv.index("--run-uuid") + 1]


@pytest.mark.parametrize("stopped_by", [None, signal.SIGTERM])
def test_the_sweep_kills_the_runs_uuid_once_the_job_is_stopped(launch, stopped_by):
    args, client, commands = launch()
    client.signal_while_following = stopped_by

    if stopped_by is None:
        launcher.execute(args)
    else:
        with pytest.raises(SystemExit):
            launcher.execute(args)

    [sweep] = _sweeps(commands)
    assert sweep > commands.index(_STOP)
    assert (
        f"E2B_API_KEY_FILE=/keys/e2b python3 -m miles.rollout.agentic.sandbox_run --kill-run {_run_uuid(client)} "
        in (commands[sweep])
    )


def test_a_job_that_could_not_be_stopped_is_not_swept(launch):
    args, client, commands = launch()
    client.signal_while_following = signal.SIGTERM
    client.stop_error = subprocess.CalledProcessError(1, "ray job stop")

    with pytest.raises(subprocess.CalledProcessError):
        launcher.execute(args)

    assert _sweeps(commands) == []


@pytest.mark.parametrize("env_type, agent_worker", [("daytona", ""), ("e2b", "http://cpu-box:11100")])
def test_no_sweep_without_an_e2b_key_on_the_launcher(launch, env_type, agent_worker):
    args, client, commands = launch(env_type, agent_worker)

    launcher.execute(args)

    assert commands.index(_STOP) >= 0 and _sweeps(commands) == []
