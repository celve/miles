"""The MobileGym launcher labels the run's sandboxes and sweeps them once its job has stopped, however it ended."""

import json
import shlex

import pytest
from examples.experimental.browser_page.recipes.mobilegym import run_mobilegym_qwen3_vl_4b as launcher
from tests.fast.utils.command_recorder import record_commands

import miles.utils.external_utils.ray_job as ray_job


def _args(tmp_path) -> launcher.ScriptArgs:
    key = tmp_path / "e2b_key"
    key.write_text("e2b_" + "0" * 40)
    return launcher.ScriptArgs(run_id="run-7", e2b_api_key_file=str(key), template="mobilegym-t")


def _submit_and_sweep(commands: list[str]) -> tuple[dict, int, int]:
    [submit] = [i for i, command in enumerate(commands) if command.startswith("[launcher lifetime] ray job submit")]
    [sweep] = [
        i for i, command in enumerate(commands) if "miles.rollout.agentic.sandbox_run --kill-run run-7" in command
    ]
    runtime_env = json.loads(shlex.split(commands[submit].split("--runtime-env-json=", 1)[1])[0])
    return runtime_env["env_vars"], submit, sweep


def test_the_job_carries_the_run_id_and_the_sweep_follows_it(monkeypatch, tmp_path):
    commands = record_commands(monkeypatch)

    launcher.execute(_args(tmp_path))

    env, submit, sweep = _submit_and_sweep(commands)
    assert env["MILES_SANDBOX_RUN_ID"] == "run-7"
    assert sweep > submit
    assert f"E2B_API_KEY_FILE={tmp_path}/e2b_key python3 -m" in commands[sweep]


def test_a_launcher_stopped_by_a_signal_still_sweeps(monkeypatch, tmp_path):
    commands = record_commands(monkeypatch)
    submit = ray_job._run_launcher_owned_job

    def stopped_by_sigterm(**kwargs):
        submit(**kwargs)
        raise SystemExit(143)

    monkeypatch.setattr(ray_job, "_run_launcher_owned_job", stopped_by_sigterm)

    with pytest.raises(SystemExit):
        launcher.execute(_args(tmp_path))

    _, submit_index, sweep = _submit_and_sweep(commands)
    assert sweep > submit_index
