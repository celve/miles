"""The desktop adapter against a scripted stand-in sandbox, its guest replayer run locally, and its Harbor emit."""

import base64
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from examples.experimental.cua_synth.adapters import desktop_upstream
from examples.experimental.cua_synth.adapters.desktop import (
    APPS,
    GUEST_DIR,
    REPLAY,
    DesktopSubstrate,
    guest_files,
    parse_reward,
)
from examples.experimental.cua_synth.adapters.desktop_harbor import _PARSE, harbor_task, write_task_dir
from examples.experimental.cua_synth.adapters.desktop_osworld import _runs_host_code
from examples.experimental.cua_synth.gate import run_gate
from examples.experimental.cua_synth.record import Probe, Provenance, Script, TaskRecord
from examples.experimental.cua_synth.substrate import InfraError


class _Result:
    def __init__(self, exit_code=0, stdout="", stderr=""):
        self.exit_code, self.stdout, self.stderr = exit_code, stdout, stderr


class CommandExitException(Exception):
    def __init__(self, result):
        super().__init__("exit")
        self.exit_code, self.stdout, self.stderr = result.exit_code, result.stdout, result.stderr


class FakeSandbox:
    """Scripts are `key=value` lines applied to a dict; a reward script is a Python expression over `state`."""

    def __init__(self, template, log):
        self.template, self.written, self.state, self.log = template, {}, None, log
        self.files = self.commands = self
        log.append(("create", template))

    def write(self, path, data):
        self.written[path] = data if isinstance(data, bytes) else data.encode()

    def run(self, command, timeout=None):
        self.log.append(("run", command))
        if f"{GUEST_DIR}/reset.sh" in command:
            config = json.loads(self.written[f"{GUEST_DIR}/reset.json"])["config"]
            if any(s["type"] == "fail" for s in config):
                raise CommandExitException(_Result(1, "", "step failed"))
            self.state = {}
            return _Result()
        if f"{GUEST_DIR}/run/script" in command:
            source = self.written[f"{GUEST_DIR}/run/script"].decode()
            if source == "exit 3":
                raise CommandExitException(_Result(3, "", "boom"))
            for line in source.splitlines():
                key, _, value = line.partition("=")
                self.state[key] = value
            return _Result()
        if f"{GUEST_DIR}/verify/reward.py" in command:
            expr = self.written[f"{GUEST_DIR}/verify/reward.py"].decode()
            if expr == "crash":
                raise CommandExitException(_Result(1, "", "Traceback"))
            return _Result(0, f"checking\nREWARD: {float(eval(expr, {'state': self.state}))}\n")
        raise AssertionError(f"unexpected command {command}")

    def kill(self):
        self.log.append(("kill", self.template))


def _substrate(log, **kwargs):
    return DesktopSubstrate(sandbox_factory=lambda t: FakeSandbox(t, log), after_script_s=0, **kwargs)


def _record(world="hybridcua-os", verifier="1.0 if state.get('x') == '1' else 0.0", probes=None, reset=None, **kw):
    probes = (
        probes
        if probes is not None
        else [Probe(name="two", kind="wrong_value", script=Script(lang="bash", source="x=2"))]
    )
    return TaskRecord(
        id="r1",
        substrate="desktop",
        world_id=world,
        world_family="os",
        split="train",
        instruction="Set x to 1.",
        reset=reset if reset is not None else {"config": [], "files": {}},
        verifier=Script(lang=kw.pop("lang", "python-reward"), source=verifier),
        oracle=Script(lang="bash", source=kw.pop("oracle", "x=1")),
        probes=probes,
        provenance=Provenance(strategy=kw.pop("strategy", "zero_shot")),
    )


def test_worlds_share_app_families_across_templates():
    worlds = DesktopSubstrate().list_worlds()
    by_id = {w.id: w.family for w in worlds}
    assert by_id["scalecua-libreoffice_calc"] == by_id["hybridcua-libreoffice_calc"] == "calc"
    assert by_id["scalecua-vs_code"] == "vscode" and "scalecua-pdf" not in by_id
    assert len(worlds) == 21


def test_world_context_lists_apps_records_and_vocabulary():
    class Judge:
        vocabulary = {"getters": ["vm_file"], "metrics": ["exact_match"]}

    upstream = {"scalecua-os": [{"task_id": "t1", "instruction": "Do it.", "files": ["/home/user/a.txt"]}]}
    ctx = DesktopSubstrate(judge=Judge(), upstream=upstream).world_context("scalecua-os")
    assert ctx.apps == list(APPS) and len(ctx.apps) >= 12 and "libreoffice:Calc" in ctx.apps
    assert "  libreoffice:Calc: LibreOffice Calc" in ctx.script_api
    assert ctx.state_schema["upstream_tasks"][0]["task_id"] == "t1" and ctx.files == ["/home/user/a.txt"]
    assert ctx.example_tasks == ["Do it."]
    assert "Getters (type = name without get_): vm_file" in ctx.script_api and "Metrics: exact_match" in ctx.script_api
    assert "python-reward verifiers only" in DesktopSubstrate().world_context("hybridcua-os").script_api


def test_gate_admits_a_sound_task_and_rejects_corrupted_copies():
    log = []
    sub = _substrate(log)
    record = _record()
    assert run_gate(sub, record).status == "admitted"
    assert [entry[1] for entry in log if entry[0] == "create"] == ["cuagym-desktop"] * 3
    for kind, cause in (("always_one", "untouched_not_zero"), ("always_zero", "oracle_not_one")):
        bad = desktop_upstream.corrupted(record, kind)
        assert bad.verifier.source == desktop_upstream.CORRUPTIONS[kind]["python-reward"]
        bad.verifier = Script(lang="python-reward", source="1.0" if kind == "always_one" else "0.0")
        assert run_gate(sub, bad).reason == cause


def test_gate_causes_from_the_guest():
    sub = _substrate([])
    assert run_gate(sub, _record(oracle="exit 3")).reason == "oracle_error"
    assert run_gate(sub, _record(verifier="crash")).reason == "verifier_error:untouched"
    blind = _record(verifier="1.0 if state.get('x') else 0.0")
    assert run_gate(sub, blind).reason == "probe_not_zero:two"
    broken = run_gate(sub, _record(reset={"config": [{"type": "fail"}]}), attempts=2)
    assert broken.status == "aborted" and broken.reason.startswith("infra:untouched:InfraError: reset failed")


def test_sandbox_create_failure_is_infra():
    def refuse(template):
        raise InfraError("no capacity")

    gate = run_gate(DesktopSubstrate(sandbox_factory=refuse), _record(), attempts=2)
    assert gate.status == "aborted" and "no capacity" in gate.reason


def test_osworld_evaluator_needs_a_scalecua_world_and_the_vocabulary():
    class Judge:
        vocabulary = {"getters": [], "metrics": []}

        def refused(self, evaluator):
            return ["get_custom"]

    sub = _substrate([], judge=Judge())
    session = sub.open("hybridcua-os")
    sub.reset(session, _record())
    verdict = sub.verify(session, _record(lang="osworld-evaluator", verifier="{}"))
    assert "needs a ScaleCUA world" in verdict.error
    session = sub.open("scalecua-os")
    sub.reset(session, _record(world="scalecua-os"))
    verdict = sub.verify(session, _record(world="scalecua-os", lang="osworld-evaluator", verifier='{"func": "x"}'))
    assert verdict.error == "getters or metrics outside the vocabulary: ['get_custom']"


def test_parse_reward_takes_the_last_line_and_errors_without_one():
    assert parse_reward("REWARD: 0.5\nREWARD: 1.0\n", "", 0).success
    assert parse_reward("REWARD: 0.25", "", 0).score == 0.25 and not parse_reward("REWARD: 0.25", "", 0).success
    assert parse_reward("nothing", "Traceback", 1).error.startswith("no REWARD line (exit 1)")


def test_reset_files_must_be_bare_names():
    record = _record(reset={"config": [], "files": {"../x": base64.b64encode(b"a").decode()}})
    with pytest.raises(ValueError, match="bare file name"):
        guest_files(record, "hybridcua")


def test_replay_runs_steps_in_direct_mode(tmp_path):
    home, bundle = tmp_path / "home", tmp_path / "bundle"
    home.mkdir(), bundle.mkdir()
    (bundle / "seed.txt").write_text("seed")
    steps = [
        {"type": "download", "parameters": {"files": [{"url": "./seed.txt", "path": "~/in/seed.txt"}]}},
        {"type": "execute", "parameters": {"command": "cp ~/in/seed.txt ~/out-{SCREEN_WIDTH}.txt", "shell": True}},
        {"type": "sleep", "parameters": {"seconds": 0}},
        {"type": "teleport", "parameters": {}},
        {"type": "sleep", "parameters": {"seconds": 0}},
    ]
    (tmp_path / "reset.json").write_text(json.dumps({"config": steps}))
    env = {**os.environ, "HOME": str(home)}
    out = subprocess.run(
        [sys.executable, str(REPLAY), str(tmp_path / "reset.json"), str(bundle), "direct"],
        capture_output=True,
        text=True,
        env=env,
    )
    lines = [json.loads(line) for line in out.stdout.splitlines()]
    assert out.returncode == 1 and [line["ok"] for line in lines] == [True, True, True, False]
    assert (home / "out-1920.txt").read_text() == "seed"


def test_harbor_task_dir_carries_reset_oracle_and_hidden_verifier(tmp_path):
    files = {"seed.txt": base64.b64encode(b"seed").decode()}
    record = _record(reset={"config": [{"type": "sleep", "parameters": {"seconds": 1}}], "files": files})
    native = harbor_task(record, "hybridcua")
    assert (
        native["env_kwargs"] == {"prebuilt_template_id": "cuagym-desktop"} and native["verifier_import_path"] is None
    )
    assert native["row"] == {"prompt": "Set x to 1.", "metadata": {"instance_id": "r1", "agent_name": "computer-1"}}
    root = write_task_dir(native, tmp_path)
    assert sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()) == [
        "environment/cua_synth/bundle/seed.txt",
        "environment/cua_synth/replay.py",
        "environment/cua_synth/reset.json",
        "environment/cua_synth/reset.sh",
        "instruction.md",
        "solution/oracle",
        "solution/solve.sh",
        "task.toml",
        "tests/reward.py",
        "tests/test.sh",
    ]
    toml = (root / "task.toml").read_text()
    assert 'workdir = "/tmp"' in toml and f'command = "sh {GUEST_DIR}/reset.sh"' in toml
    for script in ("environment/cua_synth/reset.sh", "solution/solve.sh", "tests/test.sh"):
        assert subprocess.run(["sh", "-n", str(root / script)]).returncode == 0
    osworld = harbor_task(_record(world="scalecua-os", lang="osworld-evaluator", verifier="{}"), "scalecua")
    assert osworld["verifier_import_path"].endswith("desktop_harbor:DesktopVerifier")
    assert "tests/evaluator.json" in osworld["files"] and "tests/reward.py" not in osworld["files"]


def test_harbor_reward_parse_matches_the_gate():
    out = subprocess.run(
        [sys.executable, "-c", _PARSE], input="REWARD: 0.5\nREWARD: 1.0\n", capture_output=True, text=True
    )
    assert out.stdout.strip() == "1.0"
    assert subprocess.run([sys.executable, "-c", _PARSE], input="none", capture_output=True, text=True).returncode != 0


def test_catalog_and_records_from_upstream_files(tmp_path):
    task_dir = tmp_path / "scalecua/osworld/rl_tasks/os"
    task_dir.mkdir(parents=True)
    evaluator = {"func": "exact_match", "result": {"type": "vm_file", "path": "/home/user/a"}}
    config = [{"type": "download", "parameters": {"files": [{"url": "https://x/a", "path": "/home/user/a"}]}}, "junk"]
    (task_dir / "t1_traj_verify_0.json").write_text(
        json.dumps({"instruction": "Fix a.", "config": config, "evaluator": evaluator})
    )
    bundle = tmp_path / "hybrid/b1"
    bundle.mkdir(parents=True)
    (bundle / "config.json").write_text(json.dumps({"instruction": "Fix b.", "app_type": "vlc", "config": []}))
    (bundle / "reward.py").write_text("print('REWARD: 0.0')")
    (bundle / "initial_setup.py").write_text("pass")
    rows = desktop_upstream.catalog(scalecua_data=tmp_path / "scalecua", hybridcua_bundles=tmp_path / "hybrid")
    assert [(r["task_id"], r["world_id"], r["app"], r["files"]) for r in rows] == [
        ("t1_traj_verify_0", "scalecua-os", "os", ["/home/user/a"]),
        ("b1", "hybridcua-vlc", "vlc", []),
    ]
    solution = {"oracle": {"lang": "bash", "source": "true"}, "probes": []}
    s = desktop_upstream.scalecua_record(task_dir / "t1_traj_verify_0.json", solution)
    h = desktop_upstream.hybridcua_record(bundle, solution)
    assert s.verifier.lang == "osworld-evaluator" and json.loads(s.verifier.source) == evaluator
    assert s.provenance.parent_task == "t1_traj_verify_0" and s.world_family == "os"
    assert h.verifier.lang == "python-reward" and list(h.reset["files"]) == ["initial_setup.py"]


def test_every_hand_oracle_has_a_probe():
    from examples.experimental.cua_synth.adapters import desktop_oracles

    entries = {**desktop_oracles.SCALECUA, **desktop_oracles.HYBRIDCUA}
    assert len(desktop_oracles.SCALECUA) >= 10 and len(desktop_oracles.HYBRIDCUA) >= 10
    for key, entry in entries.items():
        assert entry["probes"] and Script(**entry["oracle"]).lang == "bash", key
        assert all(re.fullmatch(r"[a-z0-9-]+", p["name"]) for p in entry["probes"])


def _spawns(cmd):
    import subprocess as sp

    return sp.run(cmd)


def _reads(path):
    return Path(path).read_text()


def _loads(path):
    import importlib.util

    return importlib.util.spec_from_file_location("m", path)


def test_host_code_check_refuses_processes_and_dynamic_loads():
    assert _runs_host_code(_spawns) and _runs_host_code(_loads) and not _runs_host_code(_reads)
