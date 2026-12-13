"""Host-side judge for `osworld-evaluator` verifiers: SCALE-CUA's desktop_env evaluators, reached through the bridge.

It loads a SCALE-CUA checkout's `osworld_eval/desktop_env` and registers ScaleCUA's released VeriGen getters and
metrics as ScaleCUA's RL worker does, so upstream evaluators judge here as they did in LIN-3736's parity census.
Only upstream (trusted) evaluators run that way. A generated evaluator is held to `VOCABULARY`: desktop_env's own
getters that read the guest through its server, each argument checked, and metrics over their values, with a metric
that opens a file taking only a judge-cache path, so model output never makes the host read its own files, fetch URLs
or run code, and its vm_command_line commands run in the guest under `desktop_guest/guard.sh`, as python-reward
verifiers do, so they read the guest without acting on it.
"""

import base64
import contextlib
import importlib
import os
import platform
import re
import shlex
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

from examples.experimental.cua_synth.record import Verdict
from examples.experimental.cua_synth.substrate import InfraError

_LOAD_LOCK = threading.Lock()
_STANDARD: dict[str, dict[str, Any]] = {}
_BARE = re.compile(r"^[\w][\w.-]*$")
GUARD = Path(__file__).with_name("desktop_guest") / "guard.sh"
GUEST_GUARD = "/tmp/cua_synth-guard.sh"

# getter type -> the config keys it may take; every `dest` and `file_name` must be a bare file name.
GETTERS = {
    "vm_command_line": {"command", "shell"},
    "vm_file": {"path", "dest"},
    "vlc_config": {"dest"},
    "gimp_config_file": {"file_name", "dest"},
    "enable_do_not_track": set(),
    "default_search_engine": set(),
    "bookmarks": set(),
}
# These return a path in the judge's cache (or None); the rest return a value read from the guest.
FILE_GETTERS = frozenset({"vm_file", "vlc_config", "gimp_config_file"})
# Metrics that compare the getter's value, whatever it is.
VALUE_METRICS = (
    "check_include_exclude",
    "exact_match",
    "match_in_list",
    "is_in_list",
    "check_direct_json_object",
    "is_expected_bookmarks",
)
# Metrics that open their input as a host path, so they take only a FILE_GETTERS result.
FILE_METRICS = (
    "check_list",
    "check_csv",
    "check_json",
    "check_config_status",
    "check_qt_minimal_view",
    "check_image_size",
    "check_auto_saving_time",
    "check_thunderbird_prefs",
)
METRICS = VALUE_METRICS + FILE_METRICS
VOCABULARY = {"getters": sorted(GETTERS), "metrics": sorted(METRICS)}
# VeriGen names left as desktop_env defines them, because VeriGen's version is wrong for this guest image.
KEEP_STANDARD = {
    "get_active_url_from_accessTree": "VeriGen's reads the old uri:deskat accessibility namespaces and wants an "
    "https://www. frame name, so it returns None on this image's tree and every URL check scores 0",
}
VOCABULARY_RULES = (
    'A generated evaluator: "result" names one of the getters (args: vm_command_line command/shell, vm_file path/dest, '
    "vlc_config dest, gimp_config_file file_name/dest; dest and file_name are bare file names). "
    f"File metrics ({', '.join(FILE_METRICS)}) read a file and take only a file getter "
    f"({', '.join(sorted(FILE_GETTERS))}); the others compare values. "
    '"expected", if any, is {"type": "rule", "rules": <data>}; no "options"; "postconfig" only sleep steps.'
)


def _listed(value) -> list:
    return value if isinstance(value, list) else [value]


def _getter_problems(spec) -> list[str]:
    kind = spec.get("type") if isinstance(spec, dict) else None
    if not isinstance(kind, str) or kind not in GETTERS:
        return [f"getter:{kind if isinstance(kind, str) else type(kind if isinstance(spec, dict) else spec).__name__}"]
    bad = [f"getter-arg:{kind}.{k}" for k in sorted(set(spec) - {"type"} - GETTERS[kind])]
    bad += [f"not-bare:{k}" for k in ("dest", "file_name") if k in spec and not _BARE.match(str(spec[k]))]
    bad += [f"not-text:{k}" for k in ("path", "dest", "file_name") if k in spec and not isinstance(spec[k], str)]
    if kind == "vm_command_line":
        command = spec.get("command")
        if not (
            (isinstance(command, str) and command.strip())
            or (isinstance(command, list) and command and all(isinstance(a, str) for a in command))
        ):
            bad.append("command: a nonempty string or list of strings")
        elif not spec.get("shell") and isinstance(command, str):
            try:
                shlex.split(command)
            except ValueError as e:
                bad.append(f"command: {e}")
        if not isinstance(spec.get("shell", False), bool):
            bad.append("shell: true or false")
    return bad


def guarded(evaluator: dict) -> dict:
    """The evaluator with every vm_command_line command run through `GUEST_GUARD`, keeping its shell semantics."""

    def wrap(spec):
        if not (isinstance(spec, dict) and spec.get("type") == "vm_command_line"):
            return spec
        command, shell = spec.get("command"), spec.get("shell", False)
        if shell:
            argv = ["sh", "-c", *_listed(command)]
        else:  # the guest server splits a string command itself when shell is false
            argv = shlex.split(command) if isinstance(command, str) else command
        return {**spec, "command": ["sh", GUEST_GUARD, *argv], "shell": False}

    results = evaluator["result"]
    return {**evaluator, "result": [wrap(r) for r in results] if isinstance(results, list) else wrap(results)}


def refused(evaluator: Any) -> list[str]:
    """What a generated evaluator names or passes outside `VOCABULARY`; empty when it may run."""
    if not isinstance(evaluator, dict) or "func" not in evaluator or "result" not in evaluator:
        return ["shape: an object with func and result"]
    funcs, results = _listed(evaluator["func"]), _listed(evaluator["result"])
    expected = _listed(evaluator["expected"]) if "expected" in evaluator else [None] * len(funcs)
    if not (len(funcs) == len(results) == len(expected)):
        return ["shape: func, result and expected lists differ in length"]
    bad = []
    for func, spec, exp in zip(funcs, results, expected, strict=True):
        if not isinstance(func, str) or func not in METRICS:
            bad.append(f"metric:{func if isinstance(func, str) else type(func).__name__}")
        problems = _getter_problems(spec)
        bad += problems
        if not problems and func in FILE_METRICS and spec["type"] not in FILE_GETTERS:
            bad.append(f"pairing:{func} reads a file but {spec['type']} returns a value")
        if exp is not None and (not isinstance(exp, dict) or set(exp) != {"type", "rules"} or exp["type"] != "rule"):
            bad.append("expected: only {type: rule, rules}")
    if evaluator.get("options"):
        bad.append("options")
    if evaluator.get("conj", "and") not in ("and", "or"):
        bad.append("conj")
    postconfig = evaluator.get("postconfig") or []
    if not isinstance(postconfig, list):
        return bad + ["postconfig: a list"]
    bad += [
        f"postconfig:{s.get('type') if isinstance(s, dict) else type(s).__name__}"
        for s in postconfig
        if not isinstance(s, dict) or s.get("type") != "sleep"
    ]
    return bad


class OSWorldJudge:
    vocabulary = VOCABULARY

    def __init__(self, scalecua_dir: str | Path, judges_dir: str | Path):
        with _LOAD_LOCK:
            for path in (str(Path(scalecua_dir) / "osworld_eval"), str(judges_dir)):
                if path not in sys.path:
                    sys.path.insert(0, path)
            self._desktop_env = importlib.import_module("desktop_env.desktop_env")
            from desktop_env.controllers.python import PythonController
            from desktop_env.controllers.setup import SetupController
            from desktop_env.evaluators import getters, metrics

            self._controllers = PythonController, SetupController
            if not _STANDARD:
                # Captured before VeriGen's registration, which overrides some standard names with its own.
                _STANDARD["getters"] = {n: vars(getters)[f"get_{n}"] for n in GETTERS}
                _STANDARD["getters"]["rule"] = vars(getters)["get_rule"]
                _STANDARD["metrics"] = {n: vars(metrics)[n] for n in METRICS}
                for module_name, target in (("verigen_getters", getters), ("verigen_metrics", metrics)):
                    module = vars(importlib.import_module(module_name))
                    for name in set(module["__all__"]) - KEEP_STANDARD.keys():
                        setattr(
                            target, name, module[name]
                        )  # config-access-exempt: ScaleCUA's worker registers VeriGen judges by name

    def verdict(self, vm_ip: str, evaluator: Any, task_id: str, cache_dir: str, *, trusted: bool) -> Verdict:
        """Score the guest's state; a broken evaluator is `Verdict.error`, a guest the judge lost is `InfraError`."""
        import requests

        try:
            bad = [] if trusted else refused(evaluator)
        except Exception as e:  # an upstream shape `refused` never saw
            return Verdict(error=f"malformed evaluator: {type(e).__name__}: {e}"[:1000])
        if bad:
            return Verdict(error=f"evaluator outside the vocabulary: {bad}")
        server = "http://{}:{}".format(*vm_ip.split(":")[:2])
        self._reachable(server)
        machine = self._guest_machine(server)
        if not trusted and evaluator != (evaluator := guarded(evaluator)):
            self._install_guard(server)
        with lost_requests() as lost, guest_machine(machine), judge_tempdir(cache_dir):
            try:
                score = float(self._env(vm_ip, evaluator, task_id, cache_dir, trusted).evaluate())
            except (requests.exceptions.RequestException, ConnectionError, TimeoutError) as e:
                # An HTTPError carries the guest's own answer; everything else lost the exchange, body reads included.
                if not isinstance(e, requests.exceptions.HTTPError):
                    raise InfraError(f"guest unreachable while judging: {type(e).__name__}: {e}") from e
                _raise_lost(lost)
                return Verdict(error=f"{type(e).__name__}: {e}"[:1000])
            except Exception as e:
                _raise_lost(lost)
                return Verdict(error=f"{type(e).__name__}: {e}"[:1000])
        _raise_lost(lost)
        # vm_command_line's own request propagates; this catches a guest that died after the last one.
        self._reachable(server)
        return Verdict(score=score, success=abs(score - 1) < 1e-6)

    @staticmethod
    def _guest_run(server: str, argv: list[str], what: str) -> str:
        import requests

        try:
            r = requests.post(f"{server}/execute", json={"command": argv, "shell": False}, timeout=60)
            r.raise_for_status()
            answer = r.json()
        except (requests.exceptions.RequestException, ValueError) as e:
            raise InfraError(f"{what} failed: {type(e).__name__}: {e}") from e
        if answer.get("returncode") != 0:
            raise InfraError(f"{what} failed: {str(answer)[-500:]}")
        return answer.get("output") or ""

    def _guest_machine(self, server: str) -> str:
        return self._guest_run(server, ["uname", "-m"], "reading the guest's machine").strip()

    def _install_guard(self, server: str) -> None:
        data = base64.b64encode(GUARD.read_bytes()).decode()
        code = f"import base64; open({GUEST_GUARD!r}, 'wb').write(base64.b64decode({data!r}))"
        self._guest_run(server, ["python3", "-c", code], "installing the guard")

    @staticmethod
    def _reachable(server: str) -> None:
        import requests

        try:
            requests.get(f"{server}/platform", timeout=30).raise_for_status()
        except requests.exceptions.RequestException as e:
            raise InfraError(f"guest server unreachable: {type(e).__name__}: {e}") from e

    def _env(self, vm_ip: str, evaluator: dict, task_id: str, cache_dir: str, trusted: bool):
        PythonController, SetupController = self._controllers
        ip, server, chromium, vnc, vlc = vm_ip.split(":")
        env = object.__new__(self._desktop_env.DesktopEnv)
        env.os_type, env.vm_ip, env.enable_proxy, env.current_use_proxy = "Ubuntu", ip, False, False
        env.server_port, env.chromium_port, env.vnc_port, env.vlc_port = int(server), int(chromium), int(vnc), int(vlc)
        env.client_password, env.screen_width, env.screen_height = "password", 1920, 1080
        env.cache_dir_base, env.action_history, env.is_environment_used = cache_dir, [], False
        env.controller = PythonController(os_type="Ubuntu", vm_ip=ip, server_port=int(server))
        env.setup_controller = SetupController(
            os_type="Ubuntu",
            vm_ip=ip,
            server_port=int(server),
            chromium_port=int(chromium),
            vlc_port=int(vlc),
            cache_dir=cache_dir,
            client_password="password",
        )
        env._set_task_info({"id": task_id, "instruction": "", "config": [], "evaluator": evaluator})
        # As DesktopEnv does once a task is bound: postconfig writes where get_cache_file reads.
        env.setup_controller.reset_cache_dir(env.cache_dir)
        if not trusted:
            self._bind_standard(env, evaluator)
        env.metric = cache_only(env.metric, cache_dir)
        return env

    @staticmethod
    def _bind_standard(env, evaluator: dict) -> None:
        """Point the env at desktop_env's own functions, not whatever registered under the same names."""
        getters, metrics = _STANDARD["getters"], _STANDARD["metrics"]
        many = isinstance(evaluator["func"], list)
        funcs, results = _listed(evaluator["func"]), _listed(evaluator["result"])
        expected = _listed(evaluator["expected"]) if "expected" in evaluator else [None] * len(funcs)
        bound = [in_cache(metrics[f], env.cache_dir) if f in FILE_METRICS else metrics[f] for f in funcs]
        env.metric = bound if many else bound[0]
        env.result_getter = [getters[r["type"]] for r in results] if many else getters[results[0]["type"]]
        exp = [getters["rule"] if e else None for e in expected]
        env.expected_getter = exp if many else exp[0]
        env.metric_options = [{} for _ in funcs] if many else {}


def in_cache(metric, cache_dir: str):
    """`metric`, refusing any input but a path inside the judge's cache (or None, a file the guest lacked)."""
    root = os.path.realpath(cache_dir)

    def checked(result, *args, **kwargs):
        if result is not None and not (isinstance(result, str) and os.path.realpath(result).startswith(root + os.sep)):
            raise ValueError(f"{metric.__name__} got {result!r}, not a file in the judge's cache")
        return metric(result, *args, **kwargs)

    return checked


def cache_only(metric, cache_dir: str):
    """`metric` (or a list of them), refused any open of a host path named anywhere in its inputs outside the judge's
    cache; then a ValueError, raised even when the metric swallowed the refusal, since desktop_env scores those as 0.
    """
    if isinstance(metric, list):
        return [cache_only(m, cache_dir) for m in metric]
    _install_open_audit()
    root = os.path.realpath(cache_dir)

    def checked(*args, **kwargs):
        named = {os.path.realpath(t) for t in _strings([args, kwargs]) if _maybe_path(t)}
        _THREAD.watch, _THREAD.opened = {p for p in named if not p.startswith(root + os.sep)}, []
        try:
            score = metric(*args, **kwargs)
        except Exception as e:
            if _THREAD.opened:
                raise ValueError(f"{metric.__name__} opened {_THREAD.opened[0]!r}, outside the judge's cache") from e
            raise
        finally:
            opened, _THREAD.watch = _THREAD.opened, None
        if opened:
            raise ValueError(f"{metric.__name__} opened {opened[0]!r}, outside the judge's cache")
        return score

    return checked


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


def _maybe_path(text: str) -> bool:
    return 0 < len(text) < 4096 and not any(c in text for c in "\0\n")


_OPEN_AUDITED = False


def _install_open_audit() -> None:
    """Refuse, on a thread inside a metric, each open of a file whose path its inputs named, and note it."""
    global _OPEN_AUDITED

    def audit(event, args):
        watch = vars(_THREAD).get("watch")
        if watch and event in ("open", "sqlite3.connect") and isinstance(args[0], (str, bytes, os.PathLike)):
            path = os.path.realpath(os.fsdecode(args[0]))
            if path in watch:
                _THREAD.opened.append(path)
                raise PermissionError(f"the judge opens no host path outside its cache: {path}")

    with _LOAD_LOCK:
        if not _OPEN_AUDITED:
            sys.addaudithook(audit)  # hooks cannot be removed; it does nothing outside a metric's call
            _OPEN_AUDITED = True


_THREAD = threading.local()
_SEND_WRAPPED = False
_HOST_MACHINE = platform.machine
_HOST_TEMPDIR = tempfile.gettempdir


@contextlib.contextmanager
def judge_tempdir(path: str):
    """While judging on this thread, `tempfile` puts files in `path`, the call's cache.

    Some shipped getters write a fixed name under the host's temp dir and their metric opens it, so concurrent
    judgings of one task would share the file.
    """
    with _LOAD_LOCK:
        if tempfile.gettempdir is _HOST_TEMPDIR:
            tempfile.gettempdir = lambda: vars(_THREAD).get("tempdir") or _HOST_TEMPDIR()
    _THREAD.tempdir = path
    try:
        yield
    finally:
        del _THREAD.tempdir


@contextlib.contextmanager
def guest_machine(machine: str):
    """While judging on this thread, `platform.machine()` answers the guest's machine.

    desktop_env's and VeriGen's Chrome getters pick the guest's Chrome profile by `platform.machine()`, the judge
    host's, so on an arm host they read a path the x86_64 guest lacks.
    """
    with _LOAD_LOCK:
        if platform.machine is _HOST_MACHINE:
            platform.machine = lambda: vars(_THREAD).get("machine") or _HOST_MACHINE()
    _THREAD.machine = machine
    try:
        yield
    finally:
        del _THREAD.machine


def _raise_lost(lost: dict) -> None:
    if lost:
        raise InfraError(f"guest requests failed while judging: {list(lost.values())[:3]}")


# werkzeug's page for a route the guest server lacks, unlike its own 404 for a file, window or path.
_NO_ROUTE = b"The requested URL was not found on the server."


def _guest_404(response, stream: bool) -> bool:
    return response.status_code == 404 and not (stream or _NO_ROUTE in response.content)


@contextlib.contextmanager
def lost_requests():
    """Collect, for this thread, every `requests` call that got no complete response and was not retried to one.

    desktop_env's controller and getters log and swallow those, then score the `None` as missing state. A body cut
    off mid-read counts, since `send` reads the body, and so does any error status but the guest server's own 404 for a
    file, window or path it lacks: only that or a success describes the task's state, and scores as upstream scores it.
    """
    global _SEND_WRAPPED
    import requests

    with _LOAD_LOCK:
        if not _SEND_WRAPPED:
            send = requests.sessions.Session.send

            def recording_send(session, request, **kwargs):
                lost = vars(_THREAD).get("lost")
                body = request.body if isinstance(request.body, (bytes, str)) else None
                key = (request.method, request.url, body)
                try:
                    response = send(session, request, **kwargs)
                except requests.exceptions.RequestException as e:
                    if lost is not None:
                        lost[key] = f"{request.method} {request.path_url}: {type(e).__name__}: {e}"[:300]
                    raise
                if lost is not None:
                    if response.status_code >= 400 and not _guest_404(response, kwargs.get("stream")):
                        lost[key] = f"{request.method} {request.path_url}: refused with {response.status_code}"
                    else:
                        lost.pop(key, None)
                return response

            # Every requests call in the process passes here; it only notes failures on a thread inside a judge.
            requests.sessions.Session.send = recording_send
            _SEND_WRAPPED = True
    _THREAD.lost = {}
    try:
        yield _THREAD.lost
    finally:
        del _THREAD.lost
