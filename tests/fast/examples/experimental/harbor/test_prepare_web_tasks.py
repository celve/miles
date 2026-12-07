import hashlib
import json
import sys

import prepare_web_tasks as prep
import pytest
import tomllib

_QUESTION = "Find the <b>nature ambience</b> track lasting 10:45."
_WEBHARBOR_TOML = f"""\
version = "1.0"

[task]
name = "webharbor/4shared--0"

[environment]
docker_image = "wildawm/webharbor:4shared-v1"
cpus = 2

[environment.env]
WH_SITE = "4shared"
WH_TASK_QUES = {json.dumps(_QUESTION)}
WH_START_URL = "http://localhost:40056/"

[environment.healthcheck]
command = "curl -fsS http://localhost:40056/ >/dev/null"
interval_sec = 5.0
retries = 40

[agent]
user = "ubuntu"

[verifier]
environment_mode = "shared"
timeout_sec = 300.0
"""
_WEBHARBOR_TEST_SH = """\
#!/bin/bash
cp /var/lib/webharbor/initial.db "$RUN_DIR/initial.db"
mkdir -p /logs/verifier
cp "$RUN_DIR/after.db" /logs/verifier/after.db 2>/dev/null || true
cp /var/log/site_access.jsonl /logs/verifier/site_access.jsonl 2>/dev/null || true
"""
_WILDAWM_TOML = """\
version = "1.0"

[environment.env]
FAKETIME = "@2026-06-13 10:00:00"

[environment.healthcheck]
command = "bash /opt/wildawm-harbor/healthcheck.sh"
"""


def _task(root, name, toml=_WEBHARBOR_TOML, test_sh=_WEBHARBOR_TEST_SH):
    task = root / name
    (task / "tests").mkdir(parents=True)
    (task / "task.toml").write_text(toml)
    (task / "instruction.md").write_text("Find the track.\n")
    (task / "tests" / "test.sh").write_text(test_sh)
    return task


def _run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["prepare_web_tasks.py", *map(str, argv)])
    prep.main()


def test_webharbor_tasks_keep_the_question_out_of_the_sandbox_env_and_the_site_db_out_of_the_logs(
    tmp_path, monkeypatch
):
    src = _task(tmp_path / "src", "4shared--0")
    out, rows = tmp_path / "tasks", tmp_path / "rows.jsonl"

    _run(monkeypatch, "--kind", "webharbor", "--agent-name", "openwebrl", "--out", out, "--rows", rows, src)

    written = tomllib.loads((out / "4shared--0" / "task.toml").read_text())
    expected = tomllib.loads(_WEBHARBOR_TOML)
    del expected["environment"]["env"]["WH_TASK_QUES"]
    expected["verifier"]["env"] = {"WH_TASK_QUES": _QUESTION}
    assert written == expected
    test_sh = (out / "4shared--0" / "tests" / "test.sh").read_text()
    assert "after.db /logs/verifier" not in test_sh
    assert "site_access.jsonl /logs/verifier" in test_sh
    assert [json.loads(line) for line in rows.read_text().splitlines()] == [
        {"prompt": "Find the track.\n", "metadata": {"instance_id": "4shared--0", "agent_name": "openwebrl"}}
    ]


def _wildawm_task(root, name, restore=b"upstream restore\n"):
    task = _task(root, name, toml=_WILDAWM_TOML)
    (task / "environment" / "runtime").mkdir(parents=True)
    (task / prep.WILDAWM_RESTORE).write_bytes(restore)
    return task


def test_wildawm_tasks_carry_the_contract_and_the_settling_restore(tmp_path, monkeypatch):
    monkeypatch.setattr(prep, "_WILDAWM_RESTORE_UPSTREAM_SHA256", hashlib.sha256(b"upstream restore\n").hexdigest())
    srcs = [_wildawm_task(tmp_path / "src", name) for name in ("08951d-d11-h1", "f0e4c7-d6-h2")]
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
        *srcs,
    )

    task = out / "08951d-d11-h1"
    assert (task / "task.toml").read_text() == _WILDAWM_TOML
    instruction = (task / "instruction.md").read_text()
    assert instruction == "Find the track.\n\nCompletion protocol:\n- write /workspace/.wildawm-completion.md\n"
    assert [json.loads(line)["metadata"]["instance_id"] for line in rows.read_text().splitlines()] == [
        "08951d-d11-h1",
        "f0e4c7-d6-h2",
    ]
    assert (out / "f0e4c7-d6-h2" / prep.WILDAWM_RESTORE).read_text() == prep._WILDAWM_RESTORE_FIXED.read_text()


def test_a_wildawm_task_with_an_unknown_restore_script_is_refused(tmp_path, monkeypatch):
    src = _wildawm_task(tmp_path / "src", "08951d-d11-h1", restore=b"someone else's restore\n")

    with pytest.raises(ValueError, match="restore script"):
        _run(
            monkeypatch,
            "--kind",
            "wildawm",
            "--agent-name",
            "opencode",
            "--out",
            tmp_path / "out",
            "--rows",
            tmp_path / "r.jsonl",
            src,
        )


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


def test_a_task_whose_verifier_layout_changed_is_refused(tmp_path):
    with pytest.raises(ValueError, match="after.db"):
        prep.without_site_db_in_logs("cp /tmp/after.db /logs/verifier/\n")
    with pytest.raises(ValueError, match="verifier.env"):
        prep.move_question_to_verifier_env(_WEBHARBOR_TOML + '\n[verifier.env]\nX = "1"\n')


def test_a_question_outside_the_basic_plane_moves_intact():
    toml = _WEBHARBOR_TOML.replace(json.dumps(_QUESTION), '"Rank the 🎲 games by <weight>."')

    moved = tomllib.loads(prep.move_question_to_verifier_env(toml))

    assert moved["verifier"]["env"]["WH_TASK_QUES"] == "Rank the 🎲 games by <weight>."


def test_a_question_with_an_escaped_control_character_moves_intact():
    toml = _WEBHARBOR_TOML.replace(json.dumps(_QUESTION), '"tab\\there, del\\u007Fhere"')

    moved = tomllib.loads(prep.move_question_to_verifier_env(toml))

    assert moved["verifier"]["env"]["WH_TASK_QUES"] == "tab\there, del\x7fhere"


def test_a_refused_task_leaves_nothing_behind_to_block_a_retry(tmp_path, monkeypatch):
    src = _task(tmp_path / "src", "4shared--0", test_sh="#!/bin/bash\n")
    argv = (
        "--kind",
        "webharbor",
        "--agent-name",
        "openwebrl",
        "--out",
        tmp_path / "out",
        "--rows",
        tmp_path / "r.jsonl",
    )

    with pytest.raises(ValueError, match="after.db"):
        _run(monkeypatch, *argv, src)
    (src / "tests" / "test.sh").write_text(_WEBHARBOR_TEST_SH)
    _run(monkeypatch, *argv, src)

    assert (tmp_path / "out" / "4shared--0" / "task.toml").exists()


def test_the_written_task_is_one_harbor_loads_with_the_question_for_the_verifier_only(tmp_path, monkeypatch):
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

    assert "WH_TASK_QUES" not in config.environment.env
    assert config.verifier.env == {"WH_TASK_QUES": _QUESTION}
