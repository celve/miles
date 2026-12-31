"""Offline tests for the cua-synth verified-package -> OSWorld RL bridge."""

from __future__ import annotations

import asyncio
import json
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))


def _write_package(root: Path, task_id: str, *, setup_code: str = "def setup(env): pass\n", verifier_code: str | None = None) -> Path:
    pkg = root / task_id
    pkg.mkdir(parents=True)
    (pkg / "task.json").write_text(json.dumps({"instruction": f"solve {task_id}"}))
    (pkg / "initial_setup.py").write_text(setup_code)
    (pkg / "verifier.py").write_text(
        verifier_code
        or (
            "from types import SimpleNamespace\n"
            "def capture(env, archive_dir): return {'ok': True, 'dir': str(archive_dir)}\n"
            "def grade(facts): return SimpleNamespace(status='pass', reasons=())\n"
        )
    )
    return pkg


@pytest.mark.parametrize(
    "result,expected",
    [
        ({"status": "pass", "reasons": []}, 1.0),
        ({"status": "fail", "reasons": ["mismatch"]}, 0.0),
        ({"status": "invalid", "reasons": ["reader error"]}, -1.0),
        ({"status": "other"}, -1.0),
        ({}, -1.0),
        (None, -1.0),
    ],
)
def test_cua_synth_reward_maps_pass_fail_and_invalid(result, expected):
    from examples.experimental.cua_eval.osworld import cua_synth_pools

    assert cua_synth_pools.cua_synth_reward(result) == expected


def test_to_osworld_builds_cua_synth_package_spec(tmp_path):
    from examples.experimental.cua_eval.osworld import cua_synth_pools

    pkg = _write_package(tmp_path, "calc-pivot-abc-101")
    task = cua_synth_pools.to_osworld(pkg, category="calc")
    assert task["id"] == "calc-pivot-abc-101"
    assert task["instruction"] == "solve calc-pivot-abc-101"
    assert task["source"] == "cua_synth"
    assert task["related_apps"] == ["calc"]
    assert task["config"] == [
        {
            "type": "cua_synth_package",
            "parameters": {
                "package_dir": str(pkg.resolve()),
                "template": cua_synth_pools.DEFAULT_TEMPLATE,
            },
        }
    ]
    assert task["evaluator"] == {
        "func": "cua_synth_reward",
        "result": {
            "type": "cua_synth_package",
            "package_dir": str(pkg.resolve()),
            "template": cua_synth_pools.DEFAULT_TEMPLATE,
        },
    }


@pytest.mark.parametrize("missing", ("task.json", "initial_setup.py", "verifier.py"))
def test_to_osworld_fails_loudly_on_missing_required_file(tmp_path, missing):
    from examples.experimental.cua_eval.osworld import cua_synth_pools

    pkg = _write_package(tmp_path, "t1")
    (pkg / missing).unlink()
    with pytest.raises(FileNotFoundError):
        cua_synth_pools.to_osworld(pkg)


def test_to_osworld_allows_missing_task_json_with_explicit_instruction_and_cua_synth_root(tmp_path):
    from examples.experimental.cua_eval.osworld import cua_synth_pools

    pkg = _write_package(tmp_path, "chrome-legacy-1")
    (pkg / "task.json").unlink()
    cs_root = tmp_path / "cs_pinned"
    (cs_root / "cua_synth").mkdir(parents=True)
    task = cua_synth_pools.to_osworld(
        pkg,
        instruction="explicit instruction from envelope",
        category="chrome",
        cua_synth_root=cs_root,
    )
    assert task["instruction"] == "explicit instruction from envelope"
    assert task["config"][0]["parameters"]["cua_synth_root"] == str(cs_root.resolve())
    assert task["evaluator"]["result"]["cua_synth_root"] == str(cs_root.resolve())


def test_to_osworld_rejects_blank_instruction_when_task_json_missing(tmp_path):
    from examples.experimental.cua_eval.osworld import cua_synth_pools

    pkg = _write_package(tmp_path, "writer-legacy-1")
    (pkg / "task.json").unlink()
    with pytest.raises(ValueError, match="instruction"):
        cua_synth_pools.to_osworld(pkg, instruction="   ")


def test_materialize_honors_per_row_package_dir_and_cua_synth_root(tmp_path):
    from examples.experimental.cua_eval.osworld import cua_synth_pools

    pkg = _write_package(tmp_path / "src_a", "t_a")
    (pkg / "task.json").unlink()
    cs_root = tmp_path / "cs_a"
    (cs_root / "cua_synth").mkdir(parents=True)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "task_id": "t_a",
                "category": "writer",
                "instruction": "from manifest",
                "package_dir": str(pkg),
                "cua_synth_root": str(cs_root),
            }
        )
        + "\n"
    )
    out = tmp_path / "out"
    meta = cua_synth_pools.materialize(manifest, out)
    assert json.loads(meta.read_text()) == {"cua_synth": ["t_a"]}
    spec = json.loads((out / "examples" / "cua_synth" / "t_a.json").read_text())
    assert spec["config"][0]["parameters"]["cua_synth_root"] == str(cs_root.resolve())
    assert spec["evaluator"]["result"]["cua_synth_root"] == str(cs_root.resolve())


def test_cua_synth_root_routes_import_and_rejects_conflicting_loaded_root(tmp_path, monkeypatch):
    from examples.experimental.cua_eval.osworld import cua_synth_pools

    def _make_tree(name: str, marker: str) -> Path:
        root = tmp_path / name
        (root / "cua_synth" / "shared").mkdir(parents=True)
        (root / "cua_synth" / "__init__.py").write_text("")
        (root / "cua_synth" / "shared" / "__init__.py").write_text("")
        (root / "cua_synth" / "shared" / "sandbox.py").write_text(
            "import importlib.util\n"
            "from pathlib import Path\n"
            f"MARKER = {marker!r}\n"
            "class Desktop:\n"
            "    def __init__(self, sandbox, template):\n"
            "        self.sandbox = sandbox\n"
            "        self.template = template\n"
            "        self.marker = MARKER\n"
            "def load_script(package_dir, name):\n"
            "    spec = importlib.util.spec_from_file_location(f't_{Path(package_dir).name}_{name}', Path(package_dir) / f'{name}.py')\n"
            "    mod = importlib.util.module_from_spec(spec)\n"
            "    spec.loader.exec_module(mod)\n"
            "    return mod\n"
        )
        return root

    root_a = _make_tree("tree_a", "A")
    root_b = _make_tree("tree_b", "B")
    pkg = _write_package(
        tmp_path,
        "pkg-root",
        setup_code="def setup(env): env.sandbox.seen = env.marker\n",
        verifier_code=(
            "from types import SimpleNamespace\n"
            "def capture(env, archive_dir): return {'marker': env.marker}\n"
            "def grade(facts): return SimpleNamespace(status='pass' if facts['marker'] == 'A' else 'fail', reasons=())\n"
        ),
    )

    for k in [m for m in list(sys.modules) if m == "cua_synth" or m.startswith("cua_synth.")]:
        monkeypatch.delitem(sys.modules, k, raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))

    env = types.SimpleNamespace(provider=types.SimpleNamespace(sandbox=types.SimpleNamespace()), path_to_vm="tpl")
    ctrl = types.SimpleNamespace(_cua_synth_env=env)
    cua_synth_pools._cua_synth_package_setup(ctrl, str(pkg), "tpl", str(root_a))
    assert env.provider.sandbox.seen == "A"
    got = cua_synth_pools.get_cua_synth_package(env, {"package_dir": str(pkg), "template": "tpl", "cua_synth_root": str(root_a)})
    assert got == {"status": "pass", "reasons": []}

    conflict = cua_synth_pools.get_cua_synth_package(env, {"package_dir": str(pkg), "template": "tpl", "cua_synth_root": str(root_b)})
    assert conflict["status"] == "invalid"
    assert "cua_synth" in conflict["reasons"][0]
    with pytest.raises(RuntimeError, match="cua_synth"):
        cua_synth_pools._cua_synth_package_setup(ctrl, str(pkg), "tpl", str(root_b))


def test_materialize_reads_envelopes_and_remaps_packages_root(tmp_path):
    from examples.experimental.cua_eval.osworld import cua_synth_pools

    pkg_root = tmp_path / "remote_packages"
    _write_package(pkg_root, "t1")
    _write_package(pkg_root, "t2")
    envelopes = tmp_path / "envelopes.jsonl"
    envelopes.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "task_id": "t1",
                        "category": "calc",
                        "instruction": "inst 1",
                        "package_ref": "packages/t1@sha256:aaa",
                    }
                ),
                json.dumps(
                    {
                        "task_id": "t2",
                        "category": "gimp",
                        "instruction": "inst 2",
                        "package_ref": "packages/t2@sha256:bbb",
                    }
                ),
            ]
        )
        + "\n"
    )
    out = tmp_path / "materialized"
    meta = cua_synth_pools.materialize(envelopes, out, packages_root=pkg_root)
    assert json.loads(meta.read_text()) == {"cua_synth": ["t1", "t2"]}
    t1 = json.loads((out / "examples" / "cua_synth" / "t1.json").read_text())
    assert t1["instruction"] == "inst 1"
    assert t1["config"][0]["parameters"]["package_dir"] == str((pkg_root / "t1").resolve())


def test_install_hooks_setup_capture_and_grade_without_closing_sandbox(tmp_path, monkeypatch):
    from examples.experimental.cua_eval.osworld import cua_synth_pools

    events: list[str] = []

    class FakeSandbox:
        sandbox_id = "sbx-1"

        def kill(self):
            events.append("sandbox.kill")

    class FakeDesktop:
        def __init__(self, sandbox, template):
            self.sandbox = sandbox
            self.template = template

        def close(self):
            events.append("desktop.close")

    def fake_load_script(package_dir: Path, name: str):
        import importlib.util

        path = Path(package_dir) / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"test_pkg_{Path(package_dir).name}_{name}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    cua_pkg = types.ModuleType("cua_synth")
    cua_shared = types.ModuleType("cua_synth.shared")
    cua_sandbox = types.ModuleType("cua_synth.shared.sandbox")
    cua_sandbox.Desktop = FakeDesktop
    cua_sandbox.load_script = fake_load_script
    monkeypatch.setitem(sys.modules, "cua_synth", cua_pkg)
    monkeypatch.setitem(sys.modules, "cua_synth.shared", cua_shared)
    monkeypatch.setitem(sys.modules, "cua_synth.shared.sandbox", cua_sandbox)

    class FakeSetupController:
        pass

    class FakeDesktopEnv:
        def __init__(self):
            self.provider = types.SimpleNamespace(sandbox=FakeSandbox())
            self.path_to_vm = "osworld-verified-0df8233265"
            self.setup_controller = None

        def _start_emulator(self):
            events.append("start_emulator")
            self.setup_controller = FakeSetupController()

    de_pkg = types.ModuleType("desktop_env")
    de_mod = types.ModuleType("desktop_env.desktop_env")
    de_mod.DesktopEnv = FakeDesktopEnv
    ctrl_pkg = types.ModuleType("desktop_env.controllers")
    setup_mod = types.ModuleType("desktop_env.controllers.setup")
    setup_mod.SetupController = FakeSetupController
    eval_pkg = types.ModuleType("desktop_env.evaluators")
    getters_mod = types.ModuleType("desktop_env.evaluators.getters")
    metrics_mod = types.ModuleType("desktop_env.evaluators.metrics")
    eval_pkg.getters = getters_mod
    eval_pkg.metrics = metrics_mod

    for name, mod in (
        ("desktop_env", de_pkg),
        ("desktop_env.desktop_env", de_mod),
        ("desktop_env.controllers", ctrl_pkg),
        ("desktop_env.controllers.setup", setup_mod),
        ("desktop_env.evaluators", eval_pkg),
        ("desktop_env.evaluators.getters", getters_mod),
        ("desktop_env.evaluators.metrics", metrics_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    cua_synth_pools.install()
    cua_synth_pools.install()

    pkg = _write_package(
        tmp_path,
        "pkg-ok",
        setup_code="def setup(env): env.sandbox.ran_setup = env.template\n",
        verifier_code=(
            "from types import SimpleNamespace\n"
            "def capture(env, archive_dir): return {'tpl': env.template, 'sbx': env.sandbox.sandbox_id}\n"
            "def grade(facts): return SimpleNamespace(status='pass', reasons=())\n"
        ),
    )

    env = FakeDesktopEnv()
    env._start_emulator()
    assert events == ["start_emulator"]
    assert env.setup_controller._cua_synth_env is env

    env.setup_controller._cua_synth_package_setup(package_dir=str(pkg), template="tpl-x")
    assert env.provider.sandbox.ran_setup == "tpl-x"

    got = getters_mod.get_cua_synth_package(env, {"package_dir": str(pkg), "template": "tpl-x"})
    assert got == {"status": "pass", "reasons": []}
    assert metrics_mod.cua_synth_reward(got) == 1.0
    assert "desktop.close" not in events and "sandbox.kill" not in events

    broken_pkg = _write_package(
        tmp_path,
        "pkg-err",
        verifier_code="def capture(env, archive_dir): raise RuntimeError('reader exploded')\n",
    )
    bad = getters_mod.get_cua_synth_package(env, {"package_dir": str(broken_pkg)})
    assert bad["status"] == "invalid"
    assert "reader exploded" in bad["reasons"][0]
    assert metrics_mod.cua_synth_reward(bad) == -1.0


def test_setup_without_agentenv_sandbox_raises():
    from examples.experimental.cua_eval.osworld import cua_synth_pools

    with pytest.raises(RuntimeError, match="sandbox"):
        cua_synth_pools._cua_synth_package_setup(object(), package_dir="/nonexistent")


def test_invalid_verdict_raises_infra_abort_in_rl_agent(monkeypatch):
    from examples.experimental.cua_eval.osworld import cua_synth_pools, rl_agent
    from miles.rollout.agentic.agent_function import InfraAbort

    monkeypatch.setattr(rl_agent, "_prepare_process", lambda: Path("/nonexistent"))
    monkeypatch.setattr(rl_agent, "_upstream_run_args", lambda _osworld: types.SimpleNamespace())
    monkeypatch.setattr(
        rl_agent,
        "_run_episode",
        lambda *a, **k: {"scores": [cua_synth_pools.cua_synth_reward({"status": "invalid"})], "steps": 5},
    )
    with pytest.raises(InfraAbort) as exc_info:
        asyncio.run(rl_agent.run("http://session", metadata={"example": {"id": "t", "instruction": "i"}}))
    assert exc_info.value.exit_status == "ungraded"


def test_rl_agent_prepare_process_installs_cua_synth_pools(tmp_path, monkeypatch):
    from examples.experimental.cua_eval.osworld import (
        cua_synth_pools,
        provider,
        rl_agent,
        rl_pools,
        run_qwen,
    )

    fake_osworld = tmp_path / "OSWorld"
    (fake_osworld / "scripts" / "python").mkdir(parents=True)
    (fake_osworld / "scripts" / "python" / "run_multienv_qwen.py").write_text("")
    monkeypatch.setenv("OSWORLD_DIR", str(fake_osworld))
    monkeypatch.chdir(tmp_path)

    called: list[str] = []
    monkeypatch.setattr(provider, "install", lambda: called.append("provider"))
    monkeypatch.setattr(rl_pools, "install", lambda: called.append("rl_pools"))
    monkeypatch.setattr(cua_synth_pools, "install", lambda: called.append("cua_synth_pools"))
    monkeypatch.setattr(run_qwen, "allow_agentenv_choice", lambda: called.append("allow"))
    monkeypatch.setattr(run_qwen, "pin_thinking", lambda: called.append("pin"))
    monkeypatch.setattr(run_qwen, "replay_reasoning_separately", lambda: called.append("replay"))

    rl_agent._prepare_process()
    assert "cua_synth_pools" in called


_INFEASIBLE = {"feasible": False, "evaluator": {"func": "infeasible"}}


@pytest.mark.parametrize("prefixed", [True, False])
def test_materialize_preview_batch(tmp_path, prefixed):
    from examples.experimental.cua_eval.osworld import cua_synth_pools

    batch = tmp_path / "batch"
    prefix = "cua_synth:" if prefixed else ""
    rows = []
    for tid in ("blocked", "solvable"):
        pkg = _write_package(batch / "packages", tid)
        verify = {"batch": str(batch), "package_ref": f"{prefix}packages/{tid}@sha256:abc"}
        if tid == "blocked":
            (pkg / "task.json").write_text(json.dumps({"instruction": tid, **_INFEASIBLE}))
            verify.update(func="infeasible", evaluator={"func": "infeasible"}, call="verifier.grade_action(action)")
        else:
            verify["call"] = "verifier.grade(verifier.capture(env, dir))"
        rows.append({"id": prefix + tid, "instruction": tid, "verify": verify})

    preview = tmp_path / "preview.jsonl"
    preview.write_text("\n".join(map(json.dumps, rows)))
    meta = cua_synth_pools.materialize(preview, tmp_path)
    assert json.loads(meta.read_text()) == {"cua_synth": ["blocked", "solvable"]}
    examples = tmp_path / "examples/cua_synth"
    assert json.loads((examples / "blocked.json").read_text())["evaluator"] == {"func": "infeasible"}
    assert json.loads((examples / "solvable.json").read_text())["evaluator"]["func"] == "cua_synth_reward"


@pytest.mark.parametrize(
    "task, row",
    [
        (_INFEASIBLE, {"feasible": True}),
        (_INFEASIBLE, {"evaluator": {"func": "cua_synth_reward"}}),
        (_INFEASIBLE, {"verify": {"func": "cua_synth_reward"}}),
        (_INFEASIBLE, {"verify": {"call": "verifier.grade(verifier.capture(env, dir))"}}),
        ({}, {"verify": {"func": "infeasible"}}),
        ({}, {"verify": {"call": "verifier.grade_action(action)"}}),
        (_INFEASIBLE, {"verify": {"func": "infeasible", "evaluator": {"func": "other"}}}),
        (_INFEASIBLE, {"feasible": 0}),
        ({"feasible": False, "evaluator": {"func": "infeasible", "result": {}}}, {}),
        ({}, {"verify": {"evaluator": {"func": "infeasible"}}}),
        ({}, {"feasible": False}),
        ({}, {"evaluator": {"func": "infeasible"}}),
        ({"feasible": False}, {}),
        ({"evaluator": {"func": "infeasible"}}, {}),
        ({"feasible": True, "evaluator": {"func": "infeasible"}}, {}),
        ({"feasible": False, "evaluator": {"func": "other"}}, {}),
    ],
)
def test_materialize_rejects_conflicting_grading_metadata(tmp_path, task, row):
    from examples.experimental.cua_eval.osworld import cua_synth_pools

    pkg = _write_package(tmp_path, "conflict")
    (pkg / "task.json").write_text(json.dumps(task))
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps({"task_id": pkg.name, "package_dir": str(pkg), "instruction": "override", **row}))
    with pytest.raises(ValueError, match="conflict"):
        cua_synth_pools.materialize(manifest, tmp_path)


def test_to_osworld_native_infeasible_keeps_setup(tmp_path):
    from examples.experimental.cua_eval.osworld import cua_synth_pools

    pkg = _write_package(tmp_path, "blocked")
    (pkg / "task.json").write_text(json.dumps({"instruction": "blocked", **_INFEASIBLE}))
    task = cua_synth_pools.to_osworld(pkg)
    assert task["evaluator"] == {"func": "infeasible"}
    assert task["config"][0]["type"] == "cua_synth_package"
