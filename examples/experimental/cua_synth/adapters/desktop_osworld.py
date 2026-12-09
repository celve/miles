"""Host-side judge for `osworld-evaluator` verifiers: SCALE-CUA's desktop_env evaluators, reached through the bridge.

It loads a SCALE-CUA checkout's `osworld_eval/desktop_env` and registers ScaleCUA's released VeriGen getters and
metrics as ScaleCUA's RL worker does, so upstream evaluators judge here as they did in LIN-3736's parity census.
Only upstream (trusted) evaluators run that way. A generated evaluator is held to `VOCABULARY`: desktop_env's own
getters that read the guest through its server and metrics over their results, each argument checked, so model
output never makes the host read its own files, fetch URLs or run code.
"""

import importlib
import re
import sys
import threading
from pathlib import Path
from typing import Any

from examples.experimental.cua_synth.record import Verdict
from examples.experimental.cua_synth.substrate import InfraError

_LOAD_LOCK = threading.Lock()
_STANDARD: dict[str, dict[str, Any]] = {}
_BARE = re.compile(r"^[\w][\w.-]*$")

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
# Metrics take the getter's result (a value, or a path into the judge's cache) and a `rule` getter's data.
METRICS = (
    "check_include_exclude",
    "exact_match",
    "match_in_list",
    "is_in_list",
    "check_list",
    "check_csv",
    "check_json",
    "check_direct_json_object",
    "check_config_status",
    "check_qt_minimal_view",
    "check_image_size",
    "check_auto_saving_time",
    "check_thunderbird_prefs",
    "is_expected_bookmarks",
)
VOCABULARY = {"getters": sorted(GETTERS), "metrics": sorted(METRICS)}
VOCABULARY_RULES = (
    'A generated evaluator: "result" names one of the getters (args: vm_command_line command/shell, vm_file path/dest, '
    'vlc_config dest, gimp_config_file file_name/dest; dest and file_name are bare file names); "expected", if any, '
    'is {"type": "rule", "rules": <data>}; no "options"; "postconfig" only sleep steps.'
)


def _listed(value) -> list:
    return value if isinstance(value, list) else [value]


def refused(evaluator: Any) -> list[str]:
    """What a generated evaluator names or passes outside `VOCABULARY`; empty when it may run."""
    if not isinstance(evaluator, dict) or "func" not in evaluator or "result" not in evaluator:
        return ["shape: an object with func and result"]
    funcs, results = _listed(evaluator["func"]), _listed(evaluator["result"])
    expected = _listed(evaluator["expected"]) if "expected" in evaluator else [None] * len(funcs)
    bad = [f"metric:{f}" for f in funcs if f not in METRICS]
    if not (len(funcs) == len(results) == len(expected)):
        bad.append("shape: func, result and expected lists differ in length")
    for spec in results:
        kind = spec.get("type") if isinstance(spec, dict) else repr(spec)
        if kind not in GETTERS:
            bad.append(f"getter:{kind}")
            continue
        extra = set(spec) - {"type"} - GETTERS[spec["type"]]
        bad += [f"getter-arg:{spec['type']}.{k}" for k in sorted(extra)]
        bad += [f"not-bare:{k}" for k in ("dest", "file_name") if k in spec and not _BARE.match(str(spec[k]))]
    for spec in expected:
        if spec is not None and (
            not isinstance(spec, dict) or set(spec) != {"type", "rules"} or spec["type"] != "rule"
        ):
            bad.append("expected: only {type: rule, rules}")
    if evaluator.get("options"):
        bad.append("options")
    if evaluator.get("conj", "and") not in ("and", "or"):
        bad.append("conj")
    bad += [f"postconfig:{s.get('type')}" for s in evaluator.get("postconfig", []) if s.get("type") != "sleep"]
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
                    for name in module["__all__"]:
                        setattr(
                            target, name, module[name]
                        )  # config-access-exempt: ScaleCUA's worker registers VeriGen judges by name

    def verdict(self, vm_ip: str, evaluator: Any, task_id: str, cache_dir: str, *, trusted: bool) -> Verdict:
        """Score the guest's state; a broken evaluator is `Verdict.error`, an unreachable guest `InfraError`."""
        import requests

        bad = [] if trusted else refused(evaluator)
        if bad:
            return Verdict(error=f"evaluator outside the vocabulary: {bad}")
        server = "http://{}:{}".format(*vm_ip.split(":")[:2])
        self._reachable(server)
        try:
            score = float(self._evaluate(vm_ip, evaluator, task_id, cache_dir, trusted))
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout, ConnectionError, TimeoutError) as e:
            raise InfraError(f"guest unreachable while judging: {type(e).__name__}: {e}") from e
        except Exception as e:
            return Verdict(error=f"{type(e).__name__}: {e}"[:1000])
        # Getters log and swallow a dropped connection, so a judge that ran against a dead guest is not a verdict.
        self._reachable(server)
        return Verdict(score=score, success=abs(score - 1) < 1e-6)

    @staticmethod
    def _reachable(server: str) -> None:
        import requests

        try:
            requests.get(f"{server}/platform", timeout=30).raise_for_status()
        except requests.exceptions.RequestException as e:
            raise InfraError(f"guest server unreachable: {type(e).__name__}: {e}") from e

    def _evaluate(self, vm_ip: str, evaluator: dict, task_id: str, cache_dir: str, trusted: bool) -> float:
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
        if not trusted:
            self._bind_standard(env, evaluator)
        return env.evaluate()

    @staticmethod
    def _bind_standard(env, evaluator: dict) -> None:
        """Point the env at desktop_env's own functions, not whatever registered under the same names."""
        getters, metrics = _STANDARD["getters"], _STANDARD["metrics"]
        many = isinstance(evaluator["func"], list)
        funcs, results = _listed(evaluator["func"]), _listed(evaluator["result"])
        expected = _listed(evaluator["expected"]) if "expected" in evaluator else [None] * len(funcs)
        env.metric = [metrics[f] for f in funcs] if many else metrics[funcs[0]]
        env.result_getter = [getters[r["type"]] for r in results] if many else getters[results[0]["type"]]
        exp = [getters["rule"] if e else None for e in expected]
        env.expected_getter = exp if many else exp[0]
        env.metric_options = [{} for _ in funcs] if many else {}
