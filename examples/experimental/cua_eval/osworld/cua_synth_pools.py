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


def _desktop_for(env: Any, template: str = "") -> Any:
    sandbox = getattr(getattr(env, "provider", None), "sandbox", None)
    if sandbox is None:
        raise RuntimeError("cua_synth_package requires an active AgentEnvProvider sandbox")
    from cua_synth.shared.sandbox import Desktop

    return Desktop(sandbox, template or getattr(env, "path_to_vm", "") or DEFAULT_TEMPLATE)


def _cua_synth_package_setup(self: Any, package_dir: str, template: str = DEFAULT_TEMPLATE) -> bool:
    env = getattr(self, "_cua_synth_env", None)
    desktop = _desktop_for(env, template)
    from cua_synth.shared.sandbox import load_script

    load_script(Path(package_dir), "initial_setup").setup(desktop)
    return True


def get_cua_synth_package(env: Any, config: dict[str, Any]) -> dict[str, Any]:
    """Capture guest state and run the package verifier without closing ``DesktopEnv``'s sandbox."""
    package_dir = Path(config["package_dir"])
    try:
        desktop = _desktop_for(env, str(config.get("template", "")))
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


def to_osworld(
    package_dir: Path,
    *,
    task_id: str | None = None,
    instruction: str | None = None,
    category: str = "",
    source: str = DEFAULT_SOURCE,
    template: str = DEFAULT_TEMPLATE,
) -> dict[str, Any]:
    """Build an OSWorld example spec for one verified ``cua-synth`` package directory."""
    pkg = Path(package_dir).resolve()
    for required in ("task.json", "initial_setup.py", "verifier.py"):
        if not (pkg / required).exists():
            raise FileNotFoundError(f"{pkg.name}: missing {required}")
    spec = json.loads((pkg / "task.json").read_text())
    tid = task_id or pkg.name
    inst = instruction if instruction is not None else spec["instruction"]
    return {
        "id": tid,
        "snapshot": source,
        "instruction": inst,
        "source": source,
        "related_apps": [category] if category else [],
        "config": [
            {
                "type": "cua_synth_package",
                "parameters": {"package_dir": str(pkg), "template": template},
            }
        ],
        "trajectory": "trajectories/",
        "evaluator": {
            "func": "cua_synth_reward",
            "result": {
                "type": "cua_synth_package",
                "package_dir": str(pkg),
                "template": template,
            },
        },
    }


def materialize(
    envelopes_path: Path,
    out: Path,
    *,
    packages_root: Path | None = None,
    source: str = DEFAULT_SOURCE,
    template: str = DEFAULT_TEMPLATE,
) -> Path:
    """Write ``<out>/examples/<source>/<id>.json`` and ``<out>/test_<source>.json`` from envelopes."""
    envelopes_path = Path(envelopes_path)
    out = Path(out)
    (out / "examples" / source).mkdir(parents=True, exist_ok=True)
    ids: list[str] = []
    for line in envelopes_path.open():
        if not line.strip():
            continue
        row = json.loads(line)
        tid = row["task_id"]
        rel_ref = str(row["package_ref"]).split("@", 1)[0]
        pkg_dir = Path(packages_root) / Path(rel_ref).name if packages_root else envelopes_path.parent / rel_ref
        task = to_osworld(
            pkg_dir,
            task_id=tid,
            instruction=row.get("instruction"),
            category=str(row.get("category", "")),
            source=source,
            template=template,
        )
        (out / "examples" / source / f"{tid}.json").write_text(json.dumps(task, indent=2) + "\n")
        ids.append(tid)
    meta = out / f"test_{source}.json"
    meta.write_text(json.dumps({source: ids}, indent=1) + "\n")
    logger.info("materialized %d %s tasks into %s", len(ids), source, out)
    print(f"{source}: {len(ids)} written -> {meta}")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--envelopes", required=True, type=Path, help="cua-synth envelopes.jsonl")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--packages-root", type=Path, help="directory holding <task_id>/ packages on THIS machine")
    ap.add_argument("--source", default=DEFAULT_SOURCE)
    ap.add_argument("--template", default=DEFAULT_TEMPLATE)
    args = ap.parse_args(argv)
    materialize(args.envelopes, args.out, packages_root=args.packages_root, source=args.source, template=args.template)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sys.exit(main())
