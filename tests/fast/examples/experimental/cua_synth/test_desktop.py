"""The desktop adapter against a scripted stand-in sandbox, its guest replayer run locally, and its Harbor emit."""

import base64
import contextlib
import hashlib
import io
import json
import os
import re
import subprocess
import sys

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
from examples.experimental.cua_synth.adapters.desktop_guest import replay
from examples.experimental.cua_synth.adapters.desktop_guest import settings as guest_settings
from examples.experimental.cua_synth.adapters.desktop_harbor import _PARSE, harbor_task, write_task_dir
from examples.experimental.cua_synth.adapters.desktop_osworld import (
    GUARD,
    GUEST_GUARD,
    OSWorldJudge,
    guarded,
    in_cache,
    lost_requests,
    refused,
)
from examples.experimental.cua_synth.gate import run_gate
from examples.experimental.cua_synth.record import Probe, Provenance, Script, TaskRecord, Verdict
from examples.experimental.cua_synth.runner import SUBSTRATES, load
from examples.experimental.cua_synth.substrate import CandidateError, InfraError


class _Result:
    def __init__(self, exit_code=0, stdout="", stderr=""):
        self.exit_code, self.stdout, self.stderr = exit_code, stdout, stderr


class CommandExitException(Exception):
    def __init__(self, result):
        super().__init__("exit")
        self.exit_code, self.stdout, self.stderr = result.exit_code, result.stdout, result.stderr


class FakeSandbox:
    """Scripts are `key=value` lines applied to a dict; a reward script is Python run with that dict as `state`."""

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
            if any(s.get("parameters", {}).get("command") == "fail" for s in config):
                raise CommandExitException(_Result(1, "", "step failed"))
            self.state = {}
            return _Result()
        if command == "cat /tmp/cua_synth-reset.log":
            return _Result(0, '{"ok": true, "index": 0, "type": "download", "sha256": {"./a": "00"}}\nnoise\n')
        if f"{GUEST_DIR}/run/script" in command:
            source = self.written[f"{GUEST_DIR}/run/script"].decode()
            if source == "exit 3":
                raise CommandExitException(_Result(3, "", "boom"))
            for line in source.splitlines():
                key, _, value = line.partition("=")
                self.state[key] = value
            return _Result()
        if f"{GUEST_DIR}/run/settings.py snapshot" in command:
            return _Result()
        if f"{GUEST_DIR}/run/settings.py check" in command:
            problems = [f"vlcrc: {k} is not a setting the app defines" for k in self.state if k.startswith("vlc.")]
            return _Result(0, json.dumps({"problems": problems, "checked": ["vlcrc"] if problems else []}))
        if f"{GUEST_DIR}/verify/reward.py" in command:
            out, code = io.StringIO(), 0
            with contextlib.redirect_stdout(out):
                try:
                    exec(self.written[f"{GUEST_DIR}/verify/reward.py"].decode(), {"state": self.state})
                except SystemExit as e:
                    code = e.code if isinstance(e.code, int) else 1
                except Exception:  # noqa: BLE001
                    code = 1
            if code:
                raise CommandExitException(_Result(code, out.getvalue(), "Traceback"))
            return _Result(0, out.getvalue())
        raise AssertionError(f"unexpected command {command}")

    def kill(self):
        self.log.append(("kill", self.template))


def _substrate(log, **kwargs):
    return DesktopSubstrate(sandbox_factory=lambda t: FakeSandbox(t, log), after_script_s=0, **kwargs)


_SOUND = "print('checking'); print('REWARD:', 1.0 if state.get('x') == '1' else 0.0)"


def _record(world="hybridcua-os", verifier=_SOUND, probes=None, reset=None, **kw):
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
    upstream = {"scalecua-os": [{"task_id": "t1", "instruction": "Do it.", "files": ["/home/user/a.txt"]}]}
    ctx = DesktopSubstrate(upstream=upstream).world_context("scalecua-os")
    assert ctx.apps == list(APPS) and {"libreoffice:Calc", "libreoffice:Draw", "xterm:XTerm"} <= set(ctx.apps)
    assert "  libreoffice:Calc: LibreOffice Calc" in ctx.script_api
    assert ctx.state_schema["upstream_tasks"][0]["task_id"] == "t1" and ctx.files == ["/home/user/a.txt"]
    assert ctx.example_tasks == ["Do it."]
    assert "Getters (type = name without get_): bookmarks, default_search_engine" in ctx.script_api
    assert "python-reward verifiers only" in DesktopSubstrate(upstream={}).world_context("hybridcua-os").script_api


def test_runner_builds_a_populated_substrate_from_data_paths(tmp_path):
    bundle = tmp_path / "b1"
    bundle.mkdir()
    config = {"type": "execute", "parameters": {"command": "python3 /home/user/initial_setup.py"}}
    (bundle / "config.json").write_text(json.dumps({"instruction": "Fix it.", "app_type": "os", "config": [config]}))
    (bundle / "initial_setup.py").write_text(
        "open('/home/user/notes/todo.txt', 'w'); open('/home/user/.cache/x', 'w')"
    )
    substrate = load("desktop", SUBSTRATES)(hybridcua_bundles=str(tmp_path))
    ctx = substrate.world_context("hybridcua-os")
    assert ctx.example_tasks == ["Fix it."] and ctx.files == ["/home/user/notes/todo.txt"]


def test_gate_admits_a_sound_task_and_rejects_corrupted_copies():
    log = []
    sub = _substrate(log)
    record = _record()
    assert run_gate(sub, record).status == "admitted"
    assert [entry[1] for entry in log if entry[0] == "create"] == ["cuagym-desktop"] * 3
    for kind, cause in (("always_one", "untouched_not_zero"), ("always_zero", "oracle_not_one")):
        assert run_gate(sub, desktop_upstream.corrupted(record, kind)).reason == cause


def test_gates_running_at_once_keep_their_sessions_apart():
    import threading
    from concurrent.futures import ThreadPoolExecutor

    records = [
        _record(),
        _record(verifier="print('REWARD:', 1.0 if state.get('x') else 0.0)"),
        _record(oracle="exit 3"),
        desktop_upstream.corrupted(_record(), "always_one"),
    ]
    expected = [run_gate(_substrate([]), r).reason for r in records]
    started, first = threading.Barrier(len(records)), threading.local()

    def sandbox(template):
        if not getattr(first, "done", False):
            first.done = True
            started.wait(timeout=10)
        return FakeSandbox(template, [])

    sub = DesktopSubstrate(upstream={}, sandbox_factory=sandbox, after_script_s=0)
    with ThreadPoolExecutor(len(records)) as pool:
        assert [g.reason for g in pool.map(lambda r: run_gate(sub, r), records)] == expected
    assert expected == [None, "probe_not_zero:two", "oracle_error", "untouched_not_zero"]


def test_gate_causes_from_the_guest():
    sub = _substrate([])
    assert run_gate(sub, _record(oracle="exit 3")).reason == "oracle_error"
    assert run_gate(sub, _record(verifier="raise RuntimeError('boom')")).reason == "verifier_error:untouched"
    blind = _record(verifier="print('REWARD:', 1.0 if state.get('x') else 0.0)")
    assert run_gate(sub, blind).reason == "probe_not_zero:two"
    broken = run_gate(
        sub, _record(reset={"config": [{"type": "execute", "parameters": {"command": "fail"}}]}), attempts=2
    )
    assert broken.status == "aborted" and broken.reason.startswith("infra:untouched:InfraError: reset failed")


def test_a_reward_script_that_fails_is_a_broken_verifier_whatever_it_printed():
    failing = _record(verifier=_SOUND + "\nraise SystemExit(2)")
    assert run_gate(_substrate([]), failing).reason == "verifier_error:untouched"


@pytest.mark.parametrize("strategy, guarded_run", [("zero_shot", True), ("upstream", False)])
def test_a_generated_reward_script_runs_only_under_the_guard(strategy, guarded_run):
    """The guard keeps a generated verifier from acting on the guest (pressing Ctrl+S for the agent) or reading its
    own identity as the agent's; upstream reward scripts run as CUA-Gym ran them."""
    log, sandboxes = [], []
    sub = DesktopSubstrate(
        upstream={}, sandbox_factory=lambda t: sandboxes.append(FakeSandbox(t, log)) or sandboxes[-1], after_script_s=0
    )
    assert run_gate(sub, _record(strategy=strategy)).status == "admitted"
    runs = [c for kind, c in log if kind == "run" and "verify/reward.py" in c]
    assert len(runs) == 3
    assert all(c.startswith(f"sh {GUEST_GUARD} timeout 120 python3 ") == guarded_run for c in runs)
    assert all((sb.written.get(GUEST_GUARD) == GUARD.read_bytes()) == guarded_run for sb in sandboxes)
    assert subprocess.run(["sh", "-n", str(GUARD)]).returncode == 0


def test_an_oracle_that_sets_a_key_the_app_does_not_define_is_rejected():
    sub = _substrate([])
    rejected = run_gate(sub, _record(oracle="x=1\nvlc.audio-volume-max=200"))
    assert rejected.reason == "oracle_error"
    assert "audio-volume-max" in rejected.checks[-1].details["error"]
    assert (
        run_gate(
            sub, _record(probes=[Probe(name="v", kind="wrong_value", script=Script(lang="bash", source="vlc.k=1"))])
        ).status
        == "admitted"
    )


_VLC_HELP = """ Qt interface (qt)
      --qt-max-volume <integer [60 .. 300]>
      --qt-minimal-view, --no-qt-minimal-view
  -I, --intf <string>
"""
_GIMP_DUMP = """# GIMP gimprc
(theme "Dark")
(icon-theme "Symbolic")
(default-image
    (gimp-template "Default" (width 1920) (height 1080)))
"""


@pytest.mark.parametrize(
    "name, before, after, problem",
    [
        ("vlcrc", "#qt-max-volume=125\n", "audio-volume-max=200\n", "audio-volume-max is not a setting"),
        ("vlcrc", "#qt-max-volume=125\n", "qt-max-volume=200\nqt-minimal-view=1\n", None),
        ("vlcrc", "[core]\nintf=dummy\n", "[core]\nintf=dummy\n", None),
        ("vlcrc", "", ":qt-max-volume=200\nqt-minimal-view=1\n", ":qt-max-volume is a colon-prefixed pseudo-key"),
        ("gimprc", '(icon-theme "Symbolic")\n', '(icon-theme "hicolor")\n', 'icon-theme "hicolor" is not one of'),
        ("gimprc", '(icon-theme "Symbolic")\n', '# (x)\n(icon-theme "Legacy")\n', None),
        ("gimprc", "", "(default-width 1440)\n", "default-width is not a setting"),
        ("gimprc", "", '(default-image (gimp-template "a(b" (width 1440)))\n', None),
    ],
)
def test_settings_are_grounded_in_the_app_itself(name, before, after, problem):
    if name == "vlcrc":
        parse, keys, values = guest_settings.vlcrc_settings, guest_settings.vlc_keys(_VLC_HELP), {}
    else:
        parse, keys = guest_settings.gimprc_settings, set(guest_settings.gimprc_settings(_GIMP_DUMP))
        values = {"icon-theme": {"Symbolic", "Legacy", "Color"}, "theme": {"Dark"}}
    found = guest_settings.problems(name, parse(before), parse(after), keys, values)
    assert found == [] if problem is None else len(found) == 1 and problem in found[0]


@pytest.mark.parametrize(
    "params",
    [
        {"command": ["/usr/bin/printf", "%s", ""]},
        {"command": '/usr/bin/printf %s ""'},
        {"command": "echo 'a b' > out.txt", "shell": True},
        {"command": "ls", "until": {"returncode": 0, "stdout": "ready"}},
    ],
)
def test_a_runnable_command_passes_the_reset_check(params):
    assert replay.step_problem({"type": "execute", "parameters": params}) is None


def test_a_colon_prefixed_vlc_line_is_parsed_apart_from_the_real_key():
    parsed = guest_settings.vlcrc_settings(":sub-language=fr\nsub-language=en\n")
    assert parsed == {":sub-language": "fr", "sub-language": "en"}


def test_verdicts_carry_the_reset_log():
    gate = run_gate(_substrate([]), _record())
    assert gate.checks[0].details["reset"] == [{"ok": True, "index": 0, "type": "download", "sha256": {"./a": "00"}}]


def test_sandbox_create_failure_is_infra():
    def refuse(template):
        raise InfraError("no capacity")

    gate = run_gate(DesktopSubstrate(sandbox_factory=refuse), _record(), attempts=2)
    assert gate.status == "aborted" and "no capacity" in gate.reason


@pytest.mark.parametrize(
    "reset, error",
    [
        ({"config": [], "files": {"../a": "AA=="}}, "bare file name"),
        ({"config": [], "files": {"a": "not base64!"}}, "not base64"),
        ({"files": ["a"]}, "object of base64 strings"),
        ({"config": "launch vlc"}, "list of setup step objects"),
        ({"config": ["launch vlc"]}, "step 0: type None"),
        ({"config": [{"type": "googledrive"}]}, "type 'googledrive' is not one of"),
        ({"config": [{"type": []}]}, "type [] is not one of"),
        ({"config": [{"type": "launch", "parameters": ["vlc"]}]}, "parameters are not an object"),
        ({"config": [{"type": "execute", "parameters": {}}]}, "execute needs a command with an executable"),
        (
            {"config": [{"type": "execute", "parameters": {"command": []}}]},
            "execute needs a command with an executable",
        ),
        (
            {"config": [{"type": "execute", "parameters": {"command": "echo 'x"}}]},
            "execute needs a command with an executable",
        ),
        (
            {"config": [{"type": "launch", "parameters": {"command": ["vlc", 1]}}]},
            "launch needs a command with an executable",
        ),
        ({"config": [{"type": "execute", "parameters": {"command": "ls", "until": "ok"}}]}, "until, an object"),
        ({"config": [{"type": "execute", "parameters": {"command": "ls", "until": {"stdout": 1}}}]}, "are strings"),
        ({"config": [{"type": "execute", "parameters": {"command": '""'}}]}, "with an executable"),
        ({"config": [{"type": "launch", "parameters": {"command": ["", "x"]}}]}, "with an executable"),
        ({"config": [{"type": "download", "parameters": {"files": [{"path": "a"}]}}]}, "with a path and a url"),
        ({"config": [{"type": "download", "parameters": {"files": [{"path": "a", "url": "./b"}]}}]}, "shipped"),
        ({"config": [{"type": "sleep", "parameters": {"seconds": "soon"}}]}, "finite non-negative"),
        ({"config": [{"type": "sleep", "parameters": {"seconds": -1}}]}, "finite non-negative"),
        ({"config": [{"type": "sleep", "parameters": {"seconds": "nan"}}]}, "finite non-negative"),
        ({"config": [{"type": "open", "parameters": {"path": 3}}]}, "open needs a non-empty path"),
        ({"config": [{"type": "close_window", "parameters": {"window_name": ""}}]}, "non-empty window_name"),
        ({"setup": []}, "only config and files"),
    ],
)
def test_a_broken_reset_is_rejected_before_any_sandbox_not_retried_as_infra(reset, error):
    log = []
    gate = run_gate(_substrate(log), _record(reset=reset), attempts=3)
    assert gate.status == "rejected" and gate.reason.startswith("candidate_error:untouched") and error in gate.reason
    assert gate.checks[0].attempts == 1 and log == []


def test_osworld_evaluator_needs_a_scalecua_world_and_trusts_only_upstream():
    class Judge:
        def __init__(self):
            self.trusted = []

        def verdict(self, vm_ip, evaluator, task_id, cache_dir, *, trusted):
            self.trusted.append(trusted)
            return Verdict(score=1.0, success=True)

    class Bridge:
        vm_ip = "127.0.0.1:1:2:3:4"

    judge = Judge()
    sub = _substrate([], judge=judge)
    session = sub.open("hybridcua-os")
    sub.reset(session, _record())
    assert "needs a ScaleCUA world" in sub.verify(session, _record(lang="osworld-evaluator", verifier="{}")).error
    session = sub.open("scalecua-os")
    sub.reset(session, _record(world="scalecua-os"))
    session["bridge"] = Bridge()
    for strategy in ("upstream", "zero_shot"):
        record = _record(world="scalecua-os", lang="osworld-evaluator", verifier="{}", strategy=strategy)
        assert sub.verify(session, record).success
    assert judge.trusted == [True, False]


_OK = {
    "func": "check_include_exclude",
    "result": {"type": "vm_command_line", "command": ["cat", "/home/user/a"], "shell": False},
    "expected": {"type": "rule", "rules": {"include": ["x"], "exclude": []}},
}


@pytest.mark.parametrize(
    "change, why",
    [
        ({"result": {"type": "host_file", "path": "/etc/passwd"}}, "getter:host_file"),
        ({"result": {"type": "cache_file", "path": "https://example.com"}}, "getter:cache_file"),
        ({"result": {"type": "vm_file", "path": "/home/user/a", "dest": "../../x"}}, "not-bare:dest"),
        ({"result": {"type": "vm_command_line", "command": "ls", "url": "x"}}, "getter-arg:vm_command_line.url"),
        ({"func": "compare_python_pure_text"}, "metric:compare_python_pure_text"),
        ({"expected": {"type": "cloud_file", "path": "x"}}, "expected: only {type: rule, rules}"),
        ({"options": {"file": "/etc/passwd"}}, "options"),
        ({"postconfig": [{"type": "execute", "parameters": {}}]}, "postconfig:execute"),
        (
            {"func": "check_csv", "result": {"type": "vm_command_line", "command": "echo /etc/passwd"}},
            "pairing:check_csv",
        ),
        ({"func": "check_json", "result": {"type": "bookmarks"}}, "pairing:check_json"),
        ({"postconfig": None, "result": {"type": ["vm_file"]}}, "getter:list"),
        ({"postconfig": [3]}, "postconfig:int"),
        ({"postconfig": "sleep"}, "postconfig: a list"),
        ({"result": {"type": "vm_file", "path": ["/a"], "dest": "a"}}, "not-text:path"),
    ],
)
def test_generated_evaluators_are_held_to_the_vocabulary(change, why):
    assert (
        refused(_OK) == []
        and refused({**_OK, "func": "check_csv", "result": {"type": "vm_file", "path": "/a", "dest": "a.csv"}}) == []
    )
    assert any(line.startswith(why) for line in refused({**_OK, **change}))


class _Env:
    def __init__(self, evaluate):
        self.evaluate = evaluate


def _judge(evaluate, reachable=None, seen=None):
    judge = object.__new__(OSWorldJudge)
    judge._env = lambda vm_ip, evaluator, *args: (seen if seen is not None else []).append(evaluator) or _Env(evaluate)
    judge._reachable = reachable or (lambda server: None)
    judge._install_guard = lambda server: (seen if seen is not None else []).append(("install", server))
    judge._guest_machine = lambda server: "x86_64"
    return judge


def _raises(error):
    def evaluate(*args):
        raise error

    return evaluate


def test_judge_tells_a_broken_evaluator_from_a_lost_guest():
    import requests

    assert _judge(lambda *a: 1.0).verdict("h:1:2:3:4", _OK, "t", "/c", trusted=False).success
    refused_one = _judge(_raises(AssertionError("must not run")))
    assert "outside the vocabulary" in refused_one.verdict("h:1:2:3:4", {"func": "x"}, "t", "/c", trusted=False).error
    assert "KeyError" in _judge(_raises(KeyError("rules"))).verdict("h:1:2:3:4", _OK, "t", "/c", trusted=True).error
    with pytest.raises(InfraError, match="unreachable while judging"):
        _judge(_raises(requests.exceptions.ConnectionError("reset"))).verdict(
            "h:1:2:3:4", _OK, "t", "/c", trusted=True
        )
    calls = []

    def dies_during_judging(server):
        calls.append(server)
        if len(calls) == 2:
            raise InfraError("guest server unreachable")

    with pytest.raises(InfraError):
        _judge(lambda *a: 0.0, dies_during_judging).verdict("h:1:2:3:4", _OK, "t", "/c", trusted=True)
    assert calls == ["http://h:1", "http://h:1"]


@pytest.mark.parametrize("trusted", [False, True])
def test_a_malformed_evaluator_is_a_verdict_error_not_infra(trusted):
    malformed = {**_OK, "postconfig": None, "result": {"type": ["vm_file"]}}
    verdict = _judge(_raises(TypeError("unhashable type: 'list'"))).verdict(
        "h:1:2:3:4", malformed, "t", "/c", trusted=trusted
    )
    assert verdict.error


def test_a_generated_evaluator_runs_its_commands_under_the_guard():
    shell = {"func": "exact_match", "result": {"type": "vm_command_line", "command": "whoami", "shell": True}}
    listed = {**_OK, "result": [_OK["result"], {"type": "vm_file", "path": "/home/user/a", "dest": "a"}]}
    assert guarded(shell)["result"] == {
        "type": "vm_command_line",
        "command": ["sh", GUEST_GUARD, "sh", "-c", "whoami"],
        "shell": False,
    }
    assert guarded(listed)["result"] == [
        {**_OK["result"], "command": ["sh", GUEST_GUARD, "cat", "/home/user/a"]},
        listed["result"][1],
    ]
    seen = []
    assert _judge(lambda *a: 1.0, seen=seen).verdict("h:1:2:3:4", shell, "t", "/c", trusted=False).success
    assert seen == [("install", "http://h:1"), guarded(shell)]
    seen.clear()
    _judge(lambda *a: 1.0, seen=seen).verdict("h:1:2:3:4", shell, "t", "/c", trusted=True)
    assert seen == [shell]


def _server_argv(payload: dict) -> list[str]:
    """What SCALE-CUA's guest server (`server/main.py` /execute) hands subprocess.run, as argv."""
    import shlex

    command, shell = payload["command"], payload.get("shell", False)
    if isinstance(command, str) and not shell:
        command = shlex.split(command)
    return ["sh", "-c", *([command] if isinstance(command, str) else command)] if shell else command


@pytest.mark.parametrize(
    "command, shell",
    [
        ("printf '%s|' 'a b' c", False),
        (["printf", "%s|", "a b", "c"], False),
        ("printf '%s|' 'a b' c", True),
        (["printf '%s|' \"$0\" c", "a b"], True),
    ],
)
def test_the_guard_keeps_each_command_form_the_server_takes(tmp_path, command, shell):
    passthrough = tmp_path / "guard.sh"
    passthrough.write_text('exec "$@"\n')
    spec = {"type": "vm_command_line", "command": command, "shell": shell}
    wrapped = guarded({"func": "exact_match", "result": spec})["result"]
    argv = _server_argv(wrapped)
    assert argv[:2] == ["sh", GUEST_GUARD] and wrapped["shell"] is False
    run = lambda a: subprocess.run(a, capture_output=True, text=True).stdout  # noqa: E731
    assert run(["sh", str(passthrough), *argv[2:]]) == run(_server_argv(spec)) == "a b|c|"


@pytest.mark.parametrize(
    "spec, why",
    [
        ({"command": 3}, "command: a nonempty string or list of strings"),
        ({"command": []}, "command: a nonempty string or list of strings"),
        ({"command": ["ls", 1]}, "command: a nonempty string or list of strings"),
        ({"command": "echo 'open"}, "command: No closing quotation"),
        ({"command": "ls", "shell": "yes"}, "shell: true or false"),
    ],
)
def test_a_malformed_command_is_refused(spec, why):
    evaluator = {"func": "exact_match", "result": {"type": "vm_command_line", **spec}}
    assert why in refused(evaluator)


def test_chrome_getters_see_the_guests_machine_while_judging():
    import platform

    host = platform.machine()
    seen = []
    judge = _judge(lambda: seen.append(platform.machine()) or 1.0)
    judge._guest_machine = lambda server: "guest-arch"
    assert judge.verdict("h:1:2:3:4", _OK, "t", "/c", trusted=True).success
    assert seen == ["guest-arch"] and platform.machine() == host


_TREE_NS = "https://accessibility.ubuntu.example.org/ns/state"
_STANDARD_ACTIVE_URL = """
import xml.etree.ElementTree as ET

def get_active_url_from_accessTree(env, config):
    root = ET.fromstring(env.controller.get_accessibility_tree())
    entry = root.find(".//application[@name='Google Chrome']//entry[@name='Address and search bar']")
    return None if entry is None else config.get("goto_prefix", "https://") + entry.text
"""
# ScaleCUA's verigen_getters/chrome.py:366, on ElementTree instead of lxml.
_VERIGEN_ACTIVE_URL = """
import xml.etree.ElementTree as ET

def get_active_url_from_accessTree(env, config):
    root = ET.fromstring(env.controller.get_accessibility_tree())
    for frame in root.iter("frame"):
        name = frame.get("name")
        if frame.get("{uri:deskat:state.at-spi.gnome.org}focused") == "true" and name.startswith(config.get("goto_prefix", "https://www.")):
            return name

def get_title__0(env, config):
    return "verigen"

__all__ = ["get_active_url_from_accessTree", "get_title__0"]
"""


@pytest.fixture
def scalecua_judge(tmp_path, monkeypatch):
    """`OSWorldJudge` loaded from a stand-in SCALE-CUA checkout and judge pack, with its module state restored after."""
    from examples.experimental.cua_synth.adapters import desktop_osworld

    pkg = tmp_path / "scale" / "osworld_eval" / "desktop_env"
    getters = "\n".join(f"def get_{n}(env, config): pass" for n in [*desktop_osworld.GETTERS, "rule"])
    files = {
        pkg / "__init__.py": "",
        pkg / "desktop_env.py": "",
        pkg / "controllers" / "__init__.py": "",
        pkg / "controllers" / "python.py": "class PythonController: pass",
        pkg / "controllers" / "setup.py": "class SetupController: pass",
        pkg / "evaluators" / "__init__.py": "",
        pkg / "evaluators" / "getters.py": getters + _STANDARD_ACTIVE_URL,
        pkg / "evaluators" / "metrics.py": "\n".join(f"def {n}(*a): pass" for n in desktop_osworld.METRICS),
        tmp_path / "judges" / "verigen_getters.py": _VERIGEN_ACTIVE_URL,
        tmp_path / "judges" / "verigen_metrics.py": "__all__ = []",
    }
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(desktop_osworld, "_STANDARD", {})
    before = set(sys.modules)
    yield OSWorldJudge(tmp_path / "scale", tmp_path / "judges")
    for name in set(sys.modules) - before:
        del sys.modules[name]


def test_scalecua_active_url_checks_read_this_images_tree_with_desktop_envs_getter(scalecua_judge):
    from desktop_env.evaluators import getters

    tree = (
        f'<desktop-frame xmlns:st="{_TREE_NS}"><application name="Google Chrome">'
        '<frame st:focused="true" name="Wikipedia - Google Chrome">'
        '<entry name="Address and search bar">wikipedia.org</entry></frame></application></desktop-frame>'
    )
    env = type("Env", (), {"controller": type("C", (), {"get_accessibility_tree": lambda self: tree})()})()
    assert getters.get_active_url_from_accessTree(env, {}) == "https://wikipedia.org"
    assert getters.get_active_url_from_accessTree(env, {"goto_prefix": ""}) == "wikipedia.org"
    assert getters.get_title__0(env, {}) == "verigen"


def test_the_guests_machine_is_read_from_the_guest(guest):
    guest["/execute"] = {"status": "success", "output": "x86_64\n", "error": "", "returncode": 0}
    assert OSWorldJudge._guest_machine(object.__new__(OSWorldJudge), "http://h:1") == "x86_64"
    guest["/execute"] = {"status": "error", "output": "", "error": "boom", "returncode": 1}
    with pytest.raises(InfraError, match="reading the guest's machine failed"):
        OSWorldJudge._guest_machine(object.__new__(OSWorldJudge), "http://h:1")


@pytest.fixture
def guest(monkeypatch):
    """`requests` answered per path: an int is a status, a (status, body) pair both, an exception is raised, a list is
    consumed per call; "truncated" sends 200 headers and breaks off the body."""
    import requests
    from urllib3.exceptions import ProtocolError

    class Truncated:
        def stream(self, *args, **kwargs):
            raise ProtocolError("Connection broken: IncompleteRead(10 bytes read, 990 more expected)")

    answers = {}

    def send(adapter, request, **kwargs):
        path = request.path_url
        answer = answers[path].pop(0) if isinstance(answers[path], list) else answers[path]
        if isinstance(answer, Exception):
            raise answer
        response = requests.Response()
        response.url = request.url
        if answer == "truncated":
            response.status_code, response._content, response.raw = 200, False, Truncated()
        elif isinstance(answer, dict):
            response.status_code, response._content = 200, json.dumps(answer).encode()
        elif isinstance(answer, tuple):
            response.status_code, response._content = answer
        else:
            response.status_code, response._content = answer, b"{}"
        return response

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)
    return answers


def _swallowing_getter(path):
    """What desktop_env's controller does: three tries, exceptions logged, `None` scored as missing state."""
    import requests

    def evaluate():
        for _ in range(3):
            try:
                if requests.get(f"http://h:1{path}", timeout=1).status_code == 200:
                    return 1.0
            except Exception:  # noqa: BLE001
                pass
        return 0.0

    return evaluate


def test_a_guest_read_that_never_arrived_is_infra_even_when_upstream_swallowed_it(guest):
    import requests

    guest["/accessibility"] = requests.exceptions.ConnectionError("reset")
    with pytest.raises(InfraError, match="GET /accessibility: ConnectionError"):
        _judge(_swallowing_getter("/accessibility")).verdict("h:1:2:3:4", _OK, "t", "/c", trusted=True)
    guest["/file"] = [requests.exceptions.ConnectionError("reset"), 200]
    assert _judge(_swallowing_getter("/file")).verdict("h:1:2:3:4", _OK, "t", "/c", trusted=True).score == 1.0
    guest["/missing"] = 404
    assert _judge(_swallowing_getter("/missing")).verdict("h:1:2:3:4", _OK, "t", "/c", trusted=True).score == 0.0
    guest["/image"] = "truncated"
    with pytest.raises(InfraError, match="GET /image: ChunkedEncodingError"):
        _judge(_swallowing_getter("/image")).verdict("h:1:2:3:4", _OK, "t", "/c", trusted=True)


def test_an_error_status_the_getter_raises_on_is_the_evaluator_failing(guest):
    import requests

    def raising_getter():
        requests.get("http://h:1/missing", timeout=1).raise_for_status()

    guest["/missing"] = 404
    verdict = _judge(raising_getter).verdict("h:1:2:3:4", _OK, "t", "/c", trusted=True)
    assert verdict.error.startswith("HTTPError")


def test_lost_requests_are_noted_only_on_the_judging_thread(guest):
    import threading

    import requests

    guest["/x"] = requests.exceptions.ConnectionError("reset")
    with lost_requests() as lost:
        other = threading.Thread(target=_swallowing_getter("/x"))
        other.start(), other.join()
        assert lost == {}
        _swallowing_getter("/x")()
        assert list(lost.values()) == ["GET /x: ConnectionError: reset"]


def test_file_metrics_take_only_judge_cache_paths(tmp_path):
    seen = []

    def check_csv(result, rules):
        seen.append(result)
        return 1.0

    checked = in_cache(check_csv, str(tmp_path))
    assert checked(str(tmp_path / "out.csv"), {}) == 1.0 and checked(None, {}) == 1.0
    for outside in ("/etc/passwd", str(tmp_path / ".." / "x.csv"), ["/etc/passwd"]):
        with pytest.raises(ValueError, match="not a file in the judge's cache"):
            checked(outside, {})
    assert seen == [str(tmp_path / "out.csv"), None]


def test_parse_reward_takes_the_last_line_and_errors_without_one():
    assert parse_reward("REWARD: 0.5\nREWARD: 1.0\n", "", 0).success
    assert parse_reward("REWARD: 0.25", "", 0).score == 0.25 and not parse_reward("REWARD: 0.25", "", 0).success
    assert parse_reward("nothing", "", 0).error.startswith("no REWARD line")
    assert parse_reward("REWARD: 1.0", "Traceback", 1).error.startswith("reward script exited 1")


def test_reset_files_must_be_bare_names():
    record = _record(reset={"config": [], "files": {"../x": base64.b64encode(b"a").decode()}})
    with pytest.raises(CandidateError, match="bare file name"):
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
    assert "type 'teleport' is not one of" in lines[3]["error"]
    assert lines[0]["sha256"] == {"./seed.txt": hashlib.sha256(b"seed").hexdigest()}
    assert (home / "out-1920.txt").read_text() == "seed"


def test_harbor_task_dir_carries_reset_oracle_and_hidden_verifier(tmp_path):
    files = {"seed.txt": base64.b64encode(b"seed").decode()}
    record = _record(reset={"config": [{"type": "sleep", "parameters": {"seconds": 1}}], "files": files})
    native = harbor_task(record, "hybridcua")
    assert (
        native["env_kwargs"] == {"prebuilt_template_id": "cuagym-desktop"} and native["verifier_import_path"] is None
    )
    assert native["row"] == {"prompt": "Set x to 1.", "metadata": {"instance_id": "r1", "agent_name": "computer-1"}}
    assert json.loads(native["agent_env"]["HARBOR_AGENT_KWARGS"]) == {"desktop_width": 1920, "desktop_height": 1080}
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
        "tests/guard.sh",
        "tests/reward.py",
        "tests/test.sh",
    ]
    assert f"sh {GUEST_GUARD} timeout 120" in (root / "tests/test.sh").read_text()
    upstream = write_task_dir(harbor_task(_record(strategy="upstream"), "hybridcua"), tmp_path / "up")
    assert GUEST_GUARD not in (upstream / "tests/test.sh").read_text()
    toml = (root / "task.toml").read_text()
    assert 'workdir = "/tmp"' in toml and f'command = "sh {GUEST_DIR}/reset.sh"' in toml
    for script in ("environment/cua_synth/reset.sh", "solution/solve.sh", "tests/test.sh"):
        assert subprocess.run(["sh", "-n", str(root / script)]).returncode == 0
    osworld = harbor_task(_record(world="scalecua-os", lang="osworld-evaluator", verifier="{}"), "scalecua")
    assert (
        osworld["verifier_import_path"].endswith("desktop_harbor:DesktopVerifier")
        and "tests/reward.py" not in osworld["files"]
    )
    assert json.loads(base64.b64decode(osworld["files"]["tests/evaluator.json"])) == {
        "trusted": False,
        "evaluator": {},
    }


@pytest.mark.parametrize("tail, reward", [("", "1.0"), ("\nraise SystemExit(1)", None)])
def test_harbor_test_sh_scores_only_a_reward_script_that_exits_0(tmp_path, tail, reward):
    native = harbor_task(_record(verifier="print('REWARD: 1.0')" + tail), "hybridcua")
    root = write_task_dir(native, tmp_path / "tasks")
    script = (root / "tests/test.sh").read_text().replace(f"sh {GUEST_GUARD} ", "")  # the guard needs a Linux guest
    for old, new in (("/logs/verifier", "logs"), ("/tmp/cua_synth-", "x-"), ("/home/user", "")):
        script = script.replace(old, str(tmp_path / new))
    (root / "tests/local.sh").write_text(script.replace("python3 ", f"{sys.executable} "))
    done = subprocess.run(["sh", str(root / "tests/local.sh")], capture_output=True, text=True)
    out = tmp_path / "logs/reward.txt"
    assert (done.returncode == 0) == (reward is not None)
    assert (out.read_text().strip() if out.exists() else None) == reward


def test_a_task_dir_emitted_before_the_guard_is_re_emitted_never_loaded(tmp_path):
    record = _record()
    stale = harbor_task(record, "hybridcua")
    unguarded = base64.b64decode(stale["files"]["tests/test.sh"]).decode().replace(f"sh {GUEST_GUARD} ", "")
    stale = {**stale, "format": "harbor-task-dir/1"}
    stale["files"] = {**stale["files"], "tests/test.sh": base64.b64encode(unguarded.encode()).decode()}
    with pytest.raises(ValueError, match="re-emit it from its record"):
        write_task_dir(stale, tmp_path / "loaded")
    record.native = stale
    desktop_upstream.materialize([record], tmp_path / "tasks")
    assert f"sh {GUEST_GUARD} timeout 120" in (tmp_path / "tasks/r1/tests/test.sh").read_text()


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
    config = [{"type": "download", "parameters": {"files": [{"url": "https://x/a", "path": "/home/user/a"}]}}]
    (task_dir / "t1_traj_verify_0.json").write_text(
        json.dumps({"instruction": "Fix a.", "config": config, "evaluator": evaluator})
    )
    bundle = tmp_path / "hybrid/b1"
    bundle.mkdir(parents=True)
    (bundle / "config.json").write_text(json.dumps({"instruction": "Fix b.", "app_type": "vlc", "config": []}))
    (bundle / "reward.py").write_text("print('REWARD: 0.0')")
    (bundle / "initial_setup.py").write_text("open('~/Videos/clip.mp4.'); open('/home/user/Videos')")
    unsupported = {"instruction": "Close it.", "config": [{"type": "chrome_close_tabs", "parameters": {}}, "junk"]}
    (task_dir / "t2_traj_verify_0.json").write_text(json.dumps({**unsupported, "evaluator": evaluator}))
    rows = desktop_upstream.catalog(scalecua_data=tmp_path / "scalecua", hybridcua_bundles=tmp_path / "hybrid")
    assert [(r["task_id"], r["world_id"], r["app"], r["files"]) for r in rows] == [
        ("t1_traj_verify_0", "scalecua-os", "os", ["/home/user/a"]),
        ("b1", "hybridcua-vlc", "vlc", ["/home/user/Videos/clip.mp4"]),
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
