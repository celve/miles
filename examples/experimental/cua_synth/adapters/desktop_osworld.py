"""Host-side judge for `osworld-evaluator` verifiers: SCALE-CUA's desktop_env evaluators, reached through the bridge.

It loads a SCALE-CUA checkout's `osworld_eval/desktop_env` and registers ScaleCUA's released VeriGen getters and
metrics as ScaleCUA's RL worker does, so upstream evaluators judge here as they did in LIN-3736's parity census.
A generated evaluator may only name getters and metrics from `vocabulary`: desktop_env's own, minus any whose
code starts a host process or loads code, so model output never runs on the host.
"""

import ast
import importlib
import inspect
import sys
import textwrap
import threading
from pathlib import Path

from examples.experimental.cua_synth.record import Verdict

_LOAD_LOCK = threading.Lock()
_VOCABULARY: dict[str, list[str]] = {}
_HOST_CODE = {"exec", "eval", "compile", "__import__", "system", "popen", "Popen", "run", "call", "check_output"}
_HOST_MODULES = {"subprocess", "importlib", "runpy"}


def _runs_host_code(fn) -> bool:
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    except (OSError, TypeError, SyntaxError):
        return True
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
            root = f.value if isinstance(f, ast.Attribute) else None
            while isinstance(root, ast.Attribute):
                root = root.value
            base = root.id if isinstance(root, ast.Name) else ""
            if name in _HOST_CODE and base in ("", "os", "subprocess", "builtins"):
                return True
            if base in _HOST_MODULES:
                return True
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] + ([node.module] if isinstance(node, ast.ImportFrom) else [])
            if any(n and n.split(".")[0] in _HOST_MODULES for n in names):
                return True
    return False


class OSWorldJudge:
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
            if not _VOCABULARY:
                _VOCABULARY.update(self._standard(getters, metrics))
                for module_name, target in (("verigen_getters", getters), ("verigen_metrics", metrics)):
                    module = vars(importlib.import_module(module_name))
                    for name in module["__all__"]:
                        setattr(
                            target, name, module[name]
                        )  # config-access-exempt: ScaleCUA's worker registers VeriGen judges by name
            self.vocabulary = _VOCABULARY

    @staticmethod
    def _standard(getters, metrics) -> dict[str, list[str]]:
        return {
            "getters": sorted(
                n[4:] for n, fn in vars(getters).items() if n.startswith("get_") and not _runs_host_code(fn)
            ),
            "metrics": sorted(
                n
                for n, fn in vars(metrics).items()
                if not n.startswith("_") and inspect.isfunction(fn) and not _runs_host_code(fn)
            ),
        }

    def refused(self, evaluator: dict) -> list[str]:
        """Getter types and metric names outside the vocabulary."""

        def listed(value):
            return value if isinstance(value, list) else [value]

        bad = [f for f in listed(evaluator.get("func")) if f not in self.vocabulary["metrics"]]
        for key in ("result", "expected"):
            for spec in listed(evaluator.get(key) or []):
                if spec and spec.get("type") not in self.vocabulary["getters"]:
                    bad.append(f"get_{spec.get('type')}")
        bad += [f"postconfig:{s.get('type')}" for s in evaluator.get("postconfig", []) if s.get("type") != "sleep"]
        return bad

    def verdict(self, vm_ip: str, evaluator: dict, task_id: str, cache_dir: str) -> Verdict:
        """Score the guest's state; an evaluator that raises is a broken verifier, as ScaleCUA's worker treats it."""
        try:
            score = float(self.evaluate(vm_ip, evaluator, task_id, cache_dir))
        except Exception as e:
            return Verdict(error=f"{type(e).__name__}: {e}"[:1000])
        return Verdict(score=score, success=abs(score - 1) < 1e-6)

    def evaluate(self, vm_ip: str, evaluator: dict, task_id: str, cache_dir: str) -> float:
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
        return env.evaluate()
