"""Offline tests for the CUA-Gym / HybridCUA → OSWorld task bridge."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from examples.experimental.cua_eval.osworld import rl_pools  # noqa: E402


def write_bundle(root: Path, task_id: str, *, spec_name="task.json", **overrides) -> Path:
    bundle = root / task_id
    bundle.mkdir(parents=True)
    (bundle / "initial_setup.py").write_text("print('setup')\n")
    (bundle / "reward.py").write_text("print('REWARD: 0.5')\n")
    spec = {
        "id": task_id,
        "instruction": "do the thing",
        "app_type": "libreoffice_calc",
        "evaluator": {"type": "python", "url": "./reward.py"},
        "config": [
            {
                "type": "download",
                "parameters": {
                    "files": [{"url": "./initial_setup.py", "path": "/home/user/initial_setup.py"}]
                },
            },
            {"type": "execute", "parameters": {"command": "python3 /home/user/initial_setup.py"}},
        ],
    }
    spec.update(overrides)
    (bundle / spec_name).write_text(json.dumps(spec))
    return bundle


@pytest.mark.parametrize(
    "output,expected",
    [
        ("PASS: a\nScore: 0.7/1.0\nREWARD: 0.7\n", 0.7),
        ("REWARD: 0.3\nREWARD: 1.0\n", 1.0),  # the last line wins
        ("REWARD: 1.5\n", 1.0),
        ("REWARD: -2\n", 0.0),
        ("Traceback: ModuleNotFoundError: No module named 'odf'\n", -1.0),
        ("", -1.0),
        (None, -1.0),
        ("REWARD: not-a-number\n", -1.0),
    ],
)
def test_reward_parsing(output, expected):
    assert rl_pools.cua_rl_reward(output) == expected


def test_a_crashed_grader_is_not_a_zero():
    """A reward script that dies must be told apart from an attempt that scored nothing,
    or every broken grader becomes a hard task."""
    assert rl_pools.cua_rl_reward("ModuleNotFoundError: openpyxl") == -1.0
    assert rl_pools.cua_rl_reward("REWARD: 0.0") == 0.0


def test_relative_download_becomes_an_upload(tmp_path):
    bundle = write_bundle(tmp_path, "t1")
    task = rl_pools.to_osworld(bundle, "cuagym")
    step = task["config"][0]
    assert step["type"] == "upload_file"
    assert step["parameters"]["files"][0]["local_path"] == str(bundle / "initial_setup.py")
    assert step["parameters"]["files"][0]["path"] == "/home/user/initial_setup.py"


def test_http_download_is_left_alone(tmp_path):
    bundle = write_bundle(
        tmp_path,
        "t2",
        config=[
            {
                "type": "download",
                "parameters": {
                    "files": [
                        {"url": "./initial_setup.py", "path": "/home/user/s.py"},
                        {"url": "https://example.com/a.xlsx", "path": "/home/user/a.xlsx"},
                    ]
                },
            }
        ],
    )
    task = rl_pools.to_osworld(bundle, "cuagym")
    kinds = [s["type"] for s in task["config"]]
    assert kinds == ["upload_file", "download"]
    assert task["config"][1]["parameters"]["files"][0]["url"] == "https://example.com/a.xlsx"


def test_string_execute_gets_shell(tmp_path):
    task = rl_pools.to_osworld(write_bundle(tmp_path, "t3"), "cuagym")
    execute = next(s for s in task["config"] if s["type"] == "execute")
    assert execute["parameters"]["shell"] is True
    assert execute["parameters"]["command"] == "python3 /home/user/initial_setup.py"


def test_list_execute_is_left_alone(tmp_path):
    bundle = write_bundle(
        tmp_path,
        "t4",
        config=[{"type": "execute", "parameters": {"command": ["bash", "-c", "true"]}}],
    )
    execute = rl_pools.to_osworld(bundle, "cuagym")["config"][0]
    assert "shell" not in execute["parameters"]


def test_evaluator_uploads_and_runs_the_reward_script(tmp_path):
    bundle = write_bundle(tmp_path, "t5")
    ev = rl_pools.to_osworld(bundle, "cuagym")["evaluator"]
    assert ev["func"] == "cua_rl_reward"
    upload = ev["postconfig"][0]["parameters"]["files"][0]
    assert upload["local_path"] == str(bundle / "reward.py")
    assert upload["path"] == rl_pools.GUEST_REWARD_PATH
    assert ev["result"]["type"] == "vm_command_line"
    assert ev["result"]["shell"] is True
    # stderr must reach the parser: a missing guest dependency only ever prints there.
    assert "2>&1" in ev["result"]["command"]


def test_hybridcua_config_json_is_read(tmp_path):
    bundle = write_bundle(tmp_path, "t6", spec_name="config.json")
    assert rl_pools.to_osworld(bundle, "hybridcua")["instruction"] == "do the thing"


def test_a_missing_bundle_file_fails_loudly(tmp_path):
    bundle = write_bundle(tmp_path, "t7")
    (bundle / "initial_setup.py").unlink()
    with pytest.raises(FileNotFoundError):
        rl_pools.to_osworld(bundle, "cuagym")


def test_a_non_python_evaluator_is_refused(tmp_path):
    bundle = write_bundle(tmp_path, "t8", evaluator={"type": "osworld", "func": "check_x"})
    with pytest.raises(ValueError):
        rl_pools.to_osworld(bundle, "cuagym")


def test_materialize_writes_specs_and_meta(tmp_path):
    bundles = tmp_path / "bundles"
    rows = [{"id": f"id{i}", "dir": str(write_bundle(bundles, f"id{i}"))} for i in range(3)]
    out = tmp_path / "out"
    meta = rl_pools.materialize(rows, "cuagym", out)
    assert json.loads(meta.read_text()) == {"cuagym": ["id0", "id1", "id2"]}
    assert sorted(p.name for p in (out / "examples" / "cuagym").iterdir()) == [
        "id0.json",
        "id1.json",
        "id2.json",
    ]


def test_materialize_records_a_bad_bundle_instead_of_dying(tmp_path):
    bundles = tmp_path / "bundles"
    good = {"id": "ok", "dir": str(write_bundle(bundles, "ok"))}
    bad_dir = write_bundle(bundles, "bad")
    (bad_dir / "reward.py").unlink()
    out = tmp_path / "out"
    meta = rl_pools.materialize([good, {"id": "bad", "dir": str(bad_dir)}], "cuagym", out)
    assert json.loads(meta.read_text()) == {"cuagym": ["ok"]}
    failed = json.loads((out / "failed_cuagym.json").read_text())
    assert [f["id"] for f in failed] == ["bad"]


def test_bundles_root_remaps_paths(tmp_path):
    """The rows are built on one machine and materialized on the machine that runs them."""
    here = tmp_path / "here"
    write_bundle(here, "id0")
    rows = [{"id": "id0", "dir": "/somewhere/else/id0"}]
    out = tmp_path / "out"
    rl_pools.materialize(rows, "cuagym", out, bundles_root=here)
    task = json.loads((out / "examples" / "cuagym" / "id0.json").read_text())
    assert task["config"][0]["parameters"]["files"][0]["local_path"].startswith(str(here))


def test_install_registers_the_metric(monkeypatch):
    module = type(sys)("desktop_env.evaluators.metrics")
    pkg = type(sys)("desktop_env.evaluators")
    pkg.metrics = module
    monkeypatch.setitem(sys.modules, "desktop_env", type(sys)("desktop_env"))
    monkeypatch.setitem(sys.modules, "desktop_env.evaluators", pkg)
    monkeypatch.setitem(sys.modules, "desktop_env.evaluators.metrics", module)
    rl_pools.install()
    assert module.cua_rl_reward is rl_pools.cua_rl_reward


def test_rl_template_alias_is_stable_and_covers_its_layer():
    """The alias is what a run quotes as its desktop; it must change when the packages do."""
    from examples.experimental.cua_eval.osworld import rl_template

    first = rl_template.rl_template_alias()
    assert first == rl_template.rl_template_alias()
    assert first.startswith("osworld-rl-")

    original = rl_template.REQUIREMENTS
    try:
        rl_template.REQUIREMENTS = (*original, "requests==2.32.3")
        assert rl_template.rl_template_alias() != first
    finally:
        rl_template.REQUIREMENTS = original


def test_rl_layer_installs_and_then_verifies():
    from examples.experimental.cua_eval.osworld import rl_template

    install, verify = rl_template.rl_layer()
    for pkg in ("openpyxl", "python-docx", "python-pptx", "odfpy", "pymupdf"):
        assert pkg in install
    assert "--no-cache-dir" in install
    # Every module the census saw missing must be checked, or the build can ship broken again.
    for mod in ("openpyxl", "docx", "pptx", "odf", "fitz", "pandas", "cv2", "skimage", "gimpformats"):
        assert mod in verify


def test_an_executed_setup_script_is_removed_before_the_agent_starts(tmp_path):
    """An agent read `cat ~/initial_setup.py` to get the task's data out of the setup script
    instead of the desktop; upstream OSWorld leaves no such file, so it must not survive setup."""
    task = rl_pools.to_osworld(write_bundle(tmp_path, "t9"), "cuagym")
    last = task["config"][-1]
    assert last["type"] == "execute"
    assert last["parameters"]["command"] == "rm -f /home/user/initial_setup.py"
    # It runs after the script it deletes, never before.
    ran = next(i for i, s in enumerate(task["config"]) if "initial_setup.py" in str(s.get("parameters", {}).get("command", "")))
    assert ran < len(task["config"]) - 1


def test_a_staged_document_the_task_works_on_is_kept(tmp_path):
    """A spreadsheet staged and opened, never executed, is the task itself — deleting it
    would break every such task."""
    bundle = tmp_path / "t10"
    bundle.mkdir()
    (bundle / "initial_setup.xlsx").write_bytes(b"PK\x03\x04")
    (bundle / "reward.py").write_text("print('REWARD: 0.0')\n")
    (bundle / "task.json").write_text(json.dumps({
        "id": "t10", "instruction": "edit it", "app_type": "libreoffice_calc",
        "evaluator": {"type": "python", "url": "./reward.py"},
        "config": [
            {"type": "download", "parameters": {"files": [
                {"url": "./initial_setup.xlsx", "path": "/home/user/book.xlsx"}]}},
            {"type": "open", "parameters": {"path": "/home/user/book.xlsx"}},
        ],
    }))
    task = rl_pools.to_osworld(bundle, "cuagym")
    assert not any(
        "rm -f" in str(s.get("parameters", {}).get("command", "")) for s in task["config"]
    )


def test_only_the_executed_file_is_removed_when_both_are_staged(tmp_path):
    bundle = tmp_path / "t11"
    bundle.mkdir()
    (bundle / "initial_setup.py").write_text("x=1\n")
    (bundle / "data.xlsx").write_bytes(b"PK\x03\x04")
    (bundle / "reward.py").write_text("print('REWARD: 0.0')\n")
    (bundle / "task.json").write_text(json.dumps({
        "id": "t11", "instruction": "go", "app_type": "libreoffice_calc",
        "evaluator": {"type": "python", "url": "./reward.py"},
        "config": [
            {"type": "download", "parameters": {"files": [
                {"url": "./initial_setup.py", "path": "/home/user/initial_setup.py"},
                {"url": "./data.xlsx", "path": "/home/user/data.xlsx"}]}},
            {"type": "execute", "parameters": {"command": "python3 /home/user/initial_setup.py"}},
        ],
    }))
    cmd = rl_pools.to_osworld(bundle, "cuagym")["config"][-1]["parameters"]["command"]
    assert cmd == "rm -f /home/user/initial_setup.py"
    assert "data.xlsx" not in cmd


def test_the_reward_script_reaches_the_guest_only_after_the_agent_stops(tmp_path):
    """OSWorld runs `postconfig` inside `evaluate()`, after the step loop; the grader source
    must be there and nowhere in the episode's own setup."""
    task = rl_pools.to_osworld(write_bundle(tmp_path, "t12"), "cuagym")
    assert all(rl_pools.GUEST_REWARD_PATH not in json.dumps(s) for s in task["config"])
    assert rl_pools.GUEST_REWARD_PATH in json.dumps(task["evaluator"]["postconfig"])
