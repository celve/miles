"""Run ``celve/cua-synth`` verified packages through upstream OSWorld's own harness.

Each package supplies ``initial_setup.py`` (``setup(env)``) and ``verifier.py``
(``capture(env, archive_dir)`` / ``grade(facts)``) targeting ``cua_synth.shared.sandbox.Desktop``.
``install()`` registers in-process hooks on OSWorld's ``DesktopEnv``, ``SetupController``,
``getters``, and ``metrics`` so training runs the exact verified setup and grader on the live
AgentENV sandbox without modifying OSWorld.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path
from typing import Any

logger = logging.getLogger("desktopenv.cua_synth")

DEFAULT_SOURCE = "cua_synth"
DEFAULT_TEMPLATE = "osworld-verified-0df8233265"
_INFEASIBLE = {"func": "infeasible"}


def cua_synth_reward(result: dict[str, Any] | None) -> float:
    """Map a ``cua_synth`` verdict dict to ``1.0`` (pass), ``0.0`` (fail), or ``-1.0`` (ungraded)."""
    if not isinstance(result, dict):
        return -1.0
    status = result.get("status")
    if status == "pass":
        return 1.0
    if status == "fail":
        return 0.0
    return -1.0


def _ensure_cua_synth_root(cua_synth_root: str | Path | None) -> None:
    """Pin ``cua_synth`` imports in this episode subprocess to the package's qualifying tree."""
    if not cua_synth_root:
        return
    target = Path(cua_synth_root).resolve()
    if not (target / "cua_synth").is_dir():
        raise FileNotFoundError(f"cua_synth_root missing cua_synth package: {target}")
    existing = sys.modules.get("cua_synth")
    if existing is not None:
        existing_file = getattr(existing, "__file__", None)
        loaded_root = Path(existing_file).resolve().parent.parent if existing_file else None
        if loaded_root != target:
            raise RuntimeError(
                f"cua_synth already loaded from {loaded_root}; cannot switch to {target} in one process"
            )
        return
    target_str = str(target)
    if target_str in sys.path:
        sys.path.remove(target_str)
    sys.path.insert(0, target_str)


def _desktop_for(env: Any, template: str = "", cua_synth_root: str = "") -> Any:
    sandbox = getattr(getattr(env, "provider", None), "sandbox", None)
    if sandbox is None:
        raise RuntimeError("cua_synth_package requires an active AgentEnvProvider sandbox")
    _ensure_cua_synth_root(cua_synth_root)
    from cua_synth.shared.sandbox import Desktop

    return Desktop(sandbox, template or getattr(env, "path_to_vm", "") or DEFAULT_TEMPLATE)


def _cua_synth_package_setup(
    self: Any,
    package_dir: str,
    template: str = DEFAULT_TEMPLATE,
    cua_synth_root: str = "",
) -> bool:
    env = getattr(self, "_cua_synth_env", None)
    desktop = _desktop_for(env, template, cua_synth_root)
    from cua_synth.shared.sandbox import load_script

    load_script(Path(package_dir), "initial_setup").setup(desktop)
    return True


def get_cua_synth_package(env: Any, config: dict[str, Any]) -> dict[str, Any]:
    """Capture guest state and run the package verifier without closing ``DesktopEnv``'s sandbox."""
    package_dir = Path(config["package_dir"])
    try:
        desktop = _desktop_for(
            env,
            str(config.get("template", "")),
            str(config.get("cua_synth_root", "")),
        )
        from cua_synth.shared.sandbox import load_script

        verifier = load_script(package_dir, "verifier")
        with tempfile.TemporaryDirectory(prefix="cua_synth_cap_") as archive_dir:
            facts = verifier.capture(desktop, Path(archive_dir))
            verdict = verifier.grade(facts)
        return {"status": str(verdict.status), "reasons": list(verdict.reasons)}
    except Exception as exc:
        logger.warning("cua_synth capture/grade failed for %s: %s", package_dir.name, exc, exc_info=True)
        return {"status": "invalid", "reasons": [f"{type(exc).__name__}: {exc}"]}


def install() -> None:
    """Register ``cua_synth_package`` setup, getter, and reward metric in this process only."""
    from desktop_env.controllers.setup import SetupController
    from desktop_env.desktop_env import DesktopEnv
    from desktop_env.evaluators import getters, metrics

    if getattr(metrics, "cua_synth_reward", None) is not cua_synth_reward:
        metrics.cua_synth_reward = cua_synth_reward
    if getattr(getters, "get_cua_synth_package", None) is not get_cua_synth_package:
        getters.get_cua_synth_package = get_cua_synth_package
    if getattr(SetupController, "_cua_synth_package_setup", None) is not _cua_synth_package_setup:
        SetupController._cua_synth_package_setup = _cua_synth_package_setup

    # SetupController has no back-reference to DesktopEnv, so bind it whenever an emulator starts.
    if not getattr(DesktopEnv._start_emulator, "_cua_synth_wrapped", False):
        original_start = DesktopEnv._start_emulator

        def _start_emulator(self: Any, *args: Any, **kwargs: Any) -> Any:
            out = original_start(self, *args, **kwargs)
            if getattr(self, "setup_controller", None) is not None:
                self.setup_controller._cua_synth_env = self
            return out

        _start_emulator._cua_synth_wrapped = True
        DesktopEnv._start_emulator = _start_emulator


def _check_grading(metadata: dict[str, Any], *, infeasible: bool, origin: str) -> None:
    """Reject any supplied grading signal that disagrees with the package."""
    expected_feasible = not infeasible
    if metadata.get("feasible", expected_feasible) is not expected_feasible:
        raise ValueError(f"{origin}: conflicting feasible flag")
    if "evaluator" in metadata:
        evaluator = metadata["evaluator"]
        if not isinstance(evaluator, dict) or not evaluator.get("func"):
            raise ValueError(f"{origin}: invalid evaluator")
        matches = evaluator == _INFEASIBLE if infeasible else evaluator["func"] != "infeasible"
        if not matches:
            raise ValueError(f"{origin}: conflicting evaluator")


def to_osworld(
    package_dir: Path,
    *,
    task_id: str | None = None,
    instruction: str | None = None,
    category: str = "",
    source: str = DEFAULT_SOURCE,
    template: str = DEFAULT_TEMPLATE,
    cua_synth_root: str | Path | None = None,
) -> dict[str, Any]:
    """Build an OSWorld example spec for one verified ``cua-synth`` package directory."""
    pkg = Path(package_dir).resolve()
    for required in ("initial_setup.py", "verifier.py"):
        if not (pkg / required).exists():
            raise FileNotFoundError(f"{pkg.name}: missing {required}")
    task_json = pkg / "task.json"
    # Legacy solvable packages sometimes supply the instruction only in the manifest.
    metadata = json.loads(task_json.read_text()) if task_json.exists() or instruction is None else {}
    infeasible = metadata.get("feasible") is False
    _check_grading(metadata, infeasible=infeasible, origin=str(task_json))
    if infeasible and "evaluator" not in metadata:
        raise ValueError(f"{task_json}: missing infeasible evaluator")
    inst = metadata["instruction"] if instruction is None else instruction
    if not isinstance(inst, str) or not inst.strip():
        raise ValueError(f"{pkg.name}: empty instruction")

    tid = task_id or pkg.name
    params: dict[str, Any] = {"package_dir": str(pkg), "template": template}
    if cua_synth_root:
        params["cua_synth_root"] = str(Path(cua_synth_root).resolve())
    if infeasible:
        evaluator = dict(_INFEASIBLE)
    else:
        evaluator = {"func": "cua_synth_reward", "result": {"type": "cua_synth_package", **params}}
    return {
        "id": tid,
        "snapshot": source,
        "instruction": inst,
        "source": source,
        "related_apps": [category] if category else [],
        "config": [{"type": "cua_synth_package", "parameters": params}],
        "trajectory": "trajectories/",
        "evaluator": evaluator,
    }


def materialize(
    envelopes_path: Path,
    out: Path,
    *,
    packages_root: Path | None = None,
    source: str = DEFAULT_SOURCE,
    template: str = DEFAULT_TEMPLATE,
    cua_synth_root: Path | None = None,
) -> Path:
    """Write ``<out>/examples/<source>/<id>.json`` and ``<out>/test_<source>.json`` from envelopes, previews or a manifest."""
    envelopes_path = Path(envelopes_path)
    out = Path(out)
    (out / "examples" / source).mkdir(parents=True, exist_ok=True)
    ids: list[str] = []
    for line in envelopes_path.open():
        if not line.strip():
            continue
        row = json.loads(line)
        tid = (row.get("task_id") or row["id"]).removeprefix("cua_synth:")
        verify = row.get("verify", {})
        if not isinstance(verify, dict):
            raise ValueError(f"{tid}: invalid verify metadata")
        if row.get("package_dir"):
            pkg_dir = Path(row["package_dir"])
        else:
            ref = row.get("package_ref") or verify["package_ref"]
            rel_ref = ref.removeprefix("cua_synth:").split("@", 1)[0]
            batch = Path(verify.get("batch", envelopes_path.parent))
            pkg_dir = Path(packages_root) / Path(rel_ref).name if packages_root else batch / rel_ref
        row_cs_root = row.get("cua_synth_root") or cua_synth_root
        task = to_osworld(
            pkg_dir,
            task_id=tid,
            instruction=row.get("instruction"),
            category=str(row.get("category", "")),
            source=source,
            template=template,
            cua_synth_root=row_cs_root,
        )
        infeasible = task["evaluator"] == _INFEASIBLE
        _check_grading(row, infeasible=infeasible, origin=tid)
        _check_grading(verify, infeasible=infeasible, origin=f"{tid}.verify")
        if "func" in verify and (verify["func"] == "infeasible") != infeasible:
            raise ValueError(f"{tid}: conflicting verify.func")
        if "call" in verify and (verify["call"] == "verifier.grade_action(action)") != infeasible:
            raise ValueError(f"{tid}: conflicting verify.call")
        (out / "examples" / source / f"{tid}.json").write_text(json.dumps(task, indent=2) + "\n")
        ids.append(tid)
    meta = out / f"test_{source}.json"
    meta.write_text(json.dumps({source: ids}, indent=1) + "\n")
    logger.info("materialized %d %s tasks into %s", len(ids), source, out)
    print(f"{source}: {len(ids)} written -> {meta}")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--envelopes", required=True, type=Path, help="cua-synth envelopes.jsonl, preview.jsonl or merged manifest jsonl")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--packages-root", type=Path, help="directory holding <task_id>/ packages on THIS machine")
    ap.add_argument("--cua-synth-root", type=Path, help="default cua-synth repo root when rows omit cua_synth_root")
    ap.add_argument("--source", default=DEFAULT_SOURCE)
    ap.add_argument("--template", default=DEFAULT_TEMPLATE)
    args = ap.parse_args(argv)
    materialize(
        args.envelopes,
        args.out,
        packages_root=args.packages_root,
        source=args.source,
        template=args.template,
        cua_synth_root=args.cua_synth_root,
    )
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sys.exit(main())
