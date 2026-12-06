import json
import shutil
import subprocess
import sys

import prepare_web_tasks as prep
import pytest
import tomllib

_WEBHARBOR_TOML = """\
version = "1.0"

[task]
name = "webharbor/4shared--0"

[environment]
docker_image = "wildawm/webharbor:4shared-v1"
cpus = 2

[environment.env]
WH_SITE = "4shared"

[environment.healthcheck]
command = "curl -fsS http://localhost:40056/ >/dev/null"
interval_sec = 5.0
retries = 40

[agent]
user = "ubuntu"
"""


def _task(root, name, toml=_WEBHARBOR_TOML, dockerfile=None):
    task = root / name
    (task / "tests").mkdir(parents=True)
    (task / "task.toml").write_text(toml)
    (task / "instruction.md").write_text("Find the track.\n")
    (task / "tests" / "test.sh").write_text("exit 0\n")
    if dockerfile is not None:
        (task / "environment").mkdir()
        (task / "environment" / "Dockerfile").write_text(dockerfile)
    return task


def _run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["prepare_web_tasks.py", *map(str, argv)])
    prep.main()


def test_webharbor_tasks_start_the_site_image_entrypoint_once_then_check_as_before(tmp_path, monkeypatch):
    src = _task(tmp_path / "src", "4shared--0")
    out, rows = tmp_path / "tasks", tmp_path / "rows.jsonl"

    _run(monkeypatch, "--kind", "webharbor", "--agent-name", "openwebrl", "--out", out, "--rows", rows, src)

    written = tomllib.loads((out / "4shared--0" / "task.toml").read_text())
    original = tomllib.loads(_WEBHARBOR_TOML)
    command = written["environment"]["healthcheck"].pop("command")
    original["environment"]["healthcheck"].pop("command")
    assert written == original
    assert command == prep.start_once(prep.WEBHARBOR_ENTRYPOINT, "curl -fsS http://localhost:40056/ >/dev/null")
    assert (out / "4shared--0" / "tests" / "test.sh").read_text() == "exit 0\n"
    assert [json.loads(line) for line in rows.read_text().splitlines()] == [
        {"prompt": "Find the track.\n", "metadata": {"instance_id": "4shared--0", "agent_name": "openwebrl"}}
    ]


def test_wildawm_tasks_start_their_dockerfile_entrypoint_and_carry_the_contract(tmp_path, monkeypatch):
    toml = _WEBHARBOR_TOML.replace(
        "curl -fsS http://localhost:40056/ >/dev/null", "bash /opt/wildawm-harbor/healthcheck.sh"
    )
    dockerfile = 'FROM base\nCOPY runtime/ /opt/\nENTRYPOINT ["/bin/bash", "/opt/wildawm-harbor/entrypoint.sh"]\n'
    src = _task(tmp_path / "src", "08951d-d11-h1", toml=toml, dockerfile=dockerfile)
    contract = tmp_path / "contract.md"
    contract.write_text("Completion protocol:\n- write /workspace/.wildawm-completion.md\n")
    out, rows = tmp_path / "tasks", tmp_path / "rows.jsonl"

    _run(
        monkeypatch,
        "--kind",
        "wildawm",
        "--agent-name",
        "opencode",
        "--contract",
        contract,
        "--out",
        out,
        "--rows",
        rows,
        src,
    )

    task = out / "08951d-d11-h1"
    command = tomllib.loads((task / "task.toml").read_text())["environment"]["healthcheck"]["command"]
    assert command == prep.start_once(
        "/bin/bash /opt/wildawm-harbor/entrypoint.sh", "bash /opt/wildawm-harbor/healthcheck.sh"
    )
    instruction = (task / "instruction.md").read_text()
    assert instruction == "Find the track.\n\nCompletion protocol:\n- write /workspace/.wildawm-completion.md\n"
    assert json.loads(rows.read_text())["prompt"] == instruction


def test_two_tasks_with_one_id_are_refused(tmp_path, monkeypatch):
    first, second = _task(tmp_path / "a", "t1"), _task(tmp_path / "b", "t1")

    with pytest.raises(FileExistsError, match="t1"):
        _run(
            monkeypatch,
            "--kind",
            "webharbor",
            "--agent-name",
            "openwebrl",
            "--out",
            tmp_path / "out",
            "--rows",
            tmp_path / "r.jsonl",
            first,
            second,
        )


def test_a_dockerfile_without_one_entrypoint_is_refused(tmp_path):
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text("FROM base\n")

    with pytest.raises(ValueError, match="0 ENTRYPOINT"):
        prep.dockerfile_entrypoint(dockerfile)


@pytest.mark.skipif(shutil.which("setsid") is None, reason="the sandbox images' setsid is util-linux's")
def test_the_healthcheck_starts_the_entrypoint_once_and_passes_once_it_is_up(tmp_path):
    marker = tmp_path / "up"
    entrypoint = tmp_path / "entrypoint.sh"
    entrypoint.write_text(f"#!/bin/sh\necho started >> {tmp_path}/starts\nsleep 1\ntouch {marker}\nexec sleep 30\n")
    entrypoint.chmod(0o755)
    command = prep.start_once(str(entrypoint), f"test -e {marker}").replace(prep._STARTED_MARKER, str(tmp_path / "m"))

    results = []
    for _ in range(6):
        results.append(subprocess.run(["bash", "-c", command], timeout=10).returncode)
        if results[-1] == 0:
            break
        subprocess.run(["sleep", "0.5"])

    assert results[0] != 0 and results[-1] == 0
    assert (tmp_path / "starts").read_text() == "started\n"


def test_the_written_task_is_one_harbor_loads(tmp_path, monkeypatch):
    task_config = pytest.importorskip("harbor.models.task.config")
    src = _task(tmp_path / "src", "4shared--0")
    _run(
        monkeypatch,
        "--kind",
        "webharbor",
        "--agent-name",
        "openwebrl",
        "--out",
        tmp_path / "out",
        "--rows",
        tmp_path / "r.jsonl",
        src,
    )

    config = task_config.TaskConfig.model_validate_toml((tmp_path / "out" / "4shared--0" / "task.toml").read_text())

    assert config.environment.healthcheck.command.endswith("curl -fsS http://localhost:40056/ >/dev/null")
    assert config.environment.healthcheck.command.startswith("if mkdir ")
