"""The MobileGym launcher sweeps its run's sandboxes once the job is confirmed stopped, and only then.

The job runs through the real launcher-owned path, its signal handling included; only Ray's job client and the
``ray job stop`` command are fakes.
"""

import signal
import subprocess

import pytest
from examples.experimental.browser_page.recipes.mobilegym import run_mobilegym_qwen3_vl_4b as launcher
from tests.fast.utils.command_recorder import record_commands
from tests.fast.utils.external_utils.conftest import FakeJobSubmissionClient

import miles.utils.external_utils.ray_job as ray_job

_RUN_LAUNCHER_OWNED_JOB = ray_job._run_launcher_owned_job
_STOP = "[ray job stop]"


@pytest.fixture
def launch(monkeypatch, tmp_path):
    commands = record_commands(monkeypatch)
    monkeypatch.setattr(ray_job, "_run_launcher_owned_job", _RUN_LAUNCHER_OWNED_JOB)
    client = FakeJobSubmissionClient()
    monkeypatch.setattr(ray_job, "JobSubmissionClient", client.connect)

    def stop(argv, **kwargs):
        commands.append(_STOP)
        return client.stop(argv, **kwargs)

    monkeypatch.setattr(ray_job.subprocess, "run", stop)
    key = tmp_path / "e2b_key"
    key.write_text("e2b_" + "0" * 40)
    args = launcher.ScriptArgs(run_id="run-7", e2b_api_key_file=str(key), template="mobilegym-t")
    return args, client, commands


def _sweeps(commands):
    return [i for i, command in enumerate(commands) if "miles.rollout.agentic.sandbox_run --kill-run" in command]


def _run_uuid(client):
    argv = client.submitted[0]["entrypoint"].split()
    return argv[argv.index("--run-uuid") + 1]


@pytest.mark.parametrize("stopped_by", [None, signal.SIGTERM, signal.SIGINT])
def test_the_sweep_kills_the_runs_uuid_once_the_job_is_stopped(launch, stopped_by):
    args, client, commands = launch
    client.signal_while_following = stopped_by

    if stopped_by is None:
        launcher.execute(args)
    else:
        with pytest.raises(SystemExit) as exit_info:
            launcher.execute(args)
        assert exit_info.value.code == 128 + stopped_by

    [sweep] = _sweeps(commands)
    assert sweep > commands.index(_STOP)
    assert f"--kill-run {_run_uuid(client)} " in commands[sweep]
    assert f"E2B_API_KEY_FILE={args.e2b_api_key_file} python3 -m" in commands[sweep]


def test_a_job_that_could_not_be_stopped_is_not_swept(launch):
    args, client, commands = launch
    client.signal_while_following = signal.SIGTERM
    client.stop_error = subprocess.CalledProcessError(1, "ray job stop")

    with pytest.raises(subprocess.CalledProcessError):
        launcher.execute(args)

    assert _STOP in commands and _sweeps(commands) == []


def test_a_named_run_uuid_is_the_one_swept(launch):
    args, client, commands = launch
    args.run_uuid = "0123456789abcdef"

    launcher.execute(args)

    assert _run_uuid(client) == "0123456789abcdef"
    assert "--kill-run 0123456789abcdef " in commands[_sweeps(commands)[0]]
