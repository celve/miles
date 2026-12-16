import json
from pathlib import Path

import pytest

from examples.experimental.row2_synth.shared import envelope, qualify
from examples.experimental.row2_synth.shared.readers import stable


def test_envelope_pins_package_and_lineage(tmp_path):
    pkg = tmp_path / "packages" / "t1"
    pkg.mkdir(parents=True)
    (pkg / "task.json").write_text("{}")
    (pkg / "__pycache__").mkdir()
    (pkg / "__pycache__" / "x.pyc").write_bytes(b"cache")
    fields = {"task_id": "t1", "category": "calc", "group": "lookup", "instruction": "do it"}
    env = envelope.write_batch_entry(tmp_path, fields, pkg, {"seed": 1})
    assert envelope.read_batch(tmp_path) == [env]
    assert list(json.loads((tmp_path / "envelopes.jsonl").read_text())) == [
        "task_id",
        "category",
        "group",
        "instruction",
        "package_ref",
        "lineage_ref",
    ]
    assert envelope.resolve(tmp_path, env.package_ref) == pkg
    (pkg / "__pycache__" / "x.pyc").write_bytes(b"other cache")
    assert envelope.resolve(tmp_path, env.package_ref) == pkg
    (pkg / "task.json").write_text('{"changed": 1}')
    with pytest.raises(ValueError):
        envelope.resolve(tmp_path, env.package_ref)
    assert envelope.resolve(tmp_path, env.lineage_ref).name == "t1.json"


def test_stable_drops_only_capture_fields():
    a = {"capture": {"at": 1}, "sheets": [{"capture": 2, "cells": [[1]]}]}
    b = {"capture": {"at": 9}, "sheets": [{"capture": 3, "cells": [[1]]}]}
    assert stable(a) == stable(b) and stable(a) != stable({"sheets": [{"cells": [[2]]}]})


class FakeDesktop:
    """A desktop whose whole state is one dict; ``close`` records that the sandbox was released."""

    closed = []

    def __init__(self, template):
        self.state = {}

    def close(self):
        FakeDesktop.closed.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


PROBES = """
def _set(**kw):
    return lambda env: env.state.update(kw)
def noop(env):
    pass
demonstrate = _set(answer=1)
ALTERNATES = {"other_route": _set(answer=1, route="b")}
MISTAKES = {MISTAKES}
"""


def _fake_package(tmp_path, mistakes='{"collateral": _set(answer=1, extra=1), "wrong": _set(answer=2)}', setup="pass"):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "initial_setup.py").write_text(f"def setup(env):\n    {setup}\n    env.state['seed'] = 7\n")
    (pkg / "golden_patch.py").write_text("def apply(env):\n    env.state['answer'] = 1\n")
    (pkg / "verifier.py").write_text(
        "from examples.experimental.row2_synth.shared.qualify import Verdict\n"
        "def capture(env, archive_dir):\n    return {'state': dict(env.state), 'capture': {'at': id(env)}}\n"
        "def grade(facts):\n"
        "    s = facts['state']\n"
        "    ok = s.get('answer') == 1 and 'extra' not in s\n"
        "    return Verdict('pass' if ok else 'fail', () if ok else ('wrong',))\n"
    )
    (pkg / "probes.py").write_text(PROBES.replace("{MISTAKES}", mistakes))
    return pkg


def test_gate_admits_a_sound_package(tmp_path):
    FakeDesktop.closed.clear()
    result = qualify.qualify(_fake_package(tmp_path), tmp_path / "q", workers=3, desktop_factory=FakeDesktop)
    checks = {c["check"]: (c["verdict"], c["ok"]) for c in result["checks"]}
    assert result["admitted"] and result["resets_agree"]
    assert checks == {
        "reset": ("fail", True),
        "reset_repeat": ("fail", True),
        "noop": ("fail", True),
        "golden": ("pass", True),
        "alternate.other_route": ("pass", True),
        "mistake.collateral": ("fail", True),
        "mistake.wrong": ("fail", True),
        "reachability": ("pass", True),
    }
    assert len(FakeDesktop.closed) == len(checks)
    assert json.loads((tmp_path / "q" / "qualification.json").read_text())["admitted"]


def test_gate_holds_a_mistake_the_verifier_accepts(tmp_path):
    pkg = _fake_package(tmp_path, mistakes='{"collateral": _set(answer=1, extra=1), "lenient": _set(answer=1)}')
    result = qualify.qualify(pkg, tmp_path / "q", desktop_factory=FakeDesktop)
    assert not result["admitted"]
    assert [c["check"] for c in result["checks"] if not c["ok"]] == ["mistake.lenient"]


def test_gate_requires_a_collateral_mistake(tmp_path):
    with pytest.raises(ValueError, match="collateral"):
        qualify.qualify(
            _fake_package(tmp_path, mistakes='{"wrong": _set(answer=2)}'), tmp_path / "q", desktop_factory=FakeDesktop
        )


def test_setup_failure_is_invalid_not_failed(tmp_path):
    FakeDesktop.closed.clear()
    pkg = _fake_package(tmp_path, setup="raise RuntimeError('no window')")
    result = qualify.qualify(pkg, tmp_path / "q", desktop_factory=FakeDesktop)
    assert not result["admitted"] and not result["resets_agree"]
    assert {c["verdict"] for c in result["checks"]} == {"invalid"}
    assert len(FakeDesktop.closed) == len(result["checks"])


def test_resets_that_disagree_hold_the_package(tmp_path):
    pkg = _fake_package(tmp_path, setup="import random; env.state['noise'] = random.random()")
    result = qualify.qualify(pkg, tmp_path / "q", desktop_factory=FakeDesktop)
    assert not result["resets_agree"] and not result["admitted"]
    assert all(c["ok"] for c in result["checks"])


def test_package_scripts_are_loaded_from_the_package(tmp_path):
    pkg = _fake_package(tmp_path)
    assert Path(qualify.load_script(pkg, "golden_patch").__file__) == pkg / "golden_patch.py"
