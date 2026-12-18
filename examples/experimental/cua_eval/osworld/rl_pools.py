"""Run CUA-Gym and HybridCUA RL tasks through upstream OSWorld's own harness.

Both pools ship each task as a bundle of ``task.json`` (or ``config.json``), one or more
``initial_setup.*`` artifacts and a ``reward.py`` that prints ``REWARD: <float>``. The bundle's
``config`` is already in OSWorld's setup-controller schema, with one difference that matters:
its ``download`` steps name the bundle's own files by relative path (``./initial_setup.py``),
which OSWorld's ``_download_setup`` would try to fetch over HTTP. ``to_osworld`` rewrites those
into ``upload_file`` steps, and turns ``{"type": "python", "url": "./reward.py"}`` into an
OSWorld evaluator that uploads the script and runs it in the guest.

``install()`` registers the one new metric on ``desktop_env.evaluators.metrics`` in this process
only, the way :mod:`provider` registers its provider; no OSWorld file changes. Materialize a
pool, then point upstream's runner at it::

    python -m examples.experimental.cua_eval.osworld.rl_pools \\
        --rows plans/sample/screen.cuagym.jsonl --source cuagym --out /scratch/lin4047/tasks
    python -m examples.experimental.cua_eval.osworld.run_qwen --provider_name agentenv \\
        --test_config_base_dir /scratch/lin4047/tasks \\
        --test_all_meta_path /scratch/lin4047/tasks/test_cuagym.json ...

Environment: CUA_RL_REWARD_TIMEOUT (seconds the guest may spend scoring, default 180).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger("desktopenv.cua_rl")

GUEST_REWARD_PATH = "/home/user/_cua_rl_reward.py"
REWARD_LINE = re.compile(r"^REWARD:\s*([-+]?\d*\.?\d+)\s*$", re.M)

# Imports the two pools' reward and setup scripts need beyond what the OSWorld guest ships.
# Baked into a derived template rather than installed per episode; see README.
GUEST_REQUIREMENTS = (
    "openpyxl",
    "python-docx",
    "python-pptx",
    "odfpy",
    "pymupdf",
    "lxml",
    "numpy",
    "pandas",
    "pillow",
    "opencv-python-headless",
    "scikit-image",
    "gimpformats",
)


def cua_rl_reward(result: str | None) -> float:
    """Score a CUA-Gym / HybridCUA episode from its reward script's output.

    The scripts print progress lines and finish with ``REWARD: <float>``. A missing or
    unparseable line is an ungraded episode, not a zero: it returns -1.0 so the caller can
    separate a broken grader from a failed attempt.
    """
    if not result:
        return -1.0
    hits = REWARD_LINE.findall(result)
    if not hits:
        return -1.0
    try:
        return max(0.0, min(1.0, float(hits[-1])))
    except ValueError:
        return -1.0


def install() -> None:
    """Register the metric on OSWorld's metrics module, in this process only."""
    from desktop_env.evaluators import metrics

    if getattr(metrics, "cua_rl_reward", None) is not cua_rl_reward:
        metrics.cua_rl_reward = cua_rl_reward
        logger.info("registered metric cua_rl_reward")


def _normalize_execute(step: dict[str, Any]) -> dict[str, Any]:
    """Both pools write ``execute`` commands as one string; OSWorld's guest runs a bare
    string only under ``shell``, and would fail on it otherwise."""
    params = dict(step.get("parameters", {}) or {})
    if isinstance(params.get("command"), str) and not params.get("shell"):
        params["shell"] = True
    return {**step, "parameters": params}


def _command_text(step: dict[str, Any]) -> str:
    command = (step.get("parameters", {}) or {}).get("command")
    return command if isinstance(command, str) else " ".join(map(str, command or ()))


def _cleanup_step(config: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Remove the setup *scripts* from the guest once they have run, before the agent starts.

    Both pools stage their setup as a file in ``/home/user`` and then run it, and it stays there
    for the whole episode. An agent on LIN-4047's first screening pass opened a terminal and ran
    ``cat ~/initial_setup.py`` to read the task's data out of the script instead of the desktop.
    Upstream OSWorld has no such file — its setup runs from the host — so leaving it in place
    trains a shortcut that does not exist at evaluation. A staged file the config never executes
    is the task's own document and is left alone.
    """
    uploaded = {
        f["path"]
        for step in config
        if step.get("type") == "upload_file"
        for f in (step.get("parameters", {}) or {}).get("files", []) or []
    }
    commands = " ".join(_command_text(s) for s in config if s.get("type") == "execute")
    scripts = sorted(p for p in uploaded if p in commands)
    if not scripts:
        return None
    return {
        "type": "execute",
        "parameters": {"command": "rm -f " + " ".join(scripts), "shell": True},
    }


def _rewrite_config(config: list[dict[str, Any]], bundle: Path) -> list[dict[str, Any]]:
    """Turn the bundle's relative ``download`` steps into ``upload_file`` steps."""
    out: list[dict[str, Any]] = []
    for step in config:
        if step.get("type") == "execute":
            out.append(_normalize_execute(step))
            continue
        if step.get("type") != "download":
            out.append(step)
            continue
        params = step.get("parameters", {}) or {}
        local, remote = [], []
        for f in params.get("files", []) or []:
            url = str(f.get("url", ""))
            if url.startswith(("http://", "https://")):
                remote.append(f)
                continue
            src = (bundle / url).resolve()
            if not src.exists():
                raise FileNotFoundError(f"{bundle.name}: setup file {url} is not in the bundle")
            local.append({"local_path": str(src), "path": f["path"]})
        if local:
            out.append({"type": "upload_file", "parameters": {"files": local}})
        if remote:
            out.append({"type": "download", "parameters": {"files": remote}})
    cleanup = _cleanup_step(out)
    if cleanup:
        out.append(cleanup)
    return out


def to_osworld(bundle: Path, source: str) -> dict[str, Any]:
    """Build an OSWorld example spec from one CUA-Gym / HybridCUA bundle directory."""
    spec_path = bundle / "task.json"
    if not spec_path.exists():
        spec_path = bundle / "config.json"
    spec = json.loads(spec_path.read_text())

    evaluator = spec.get("evaluator", {}) or {}
    if evaluator.get("type") != "python":
        raise ValueError(f"{bundle.name}: evaluator type {evaluator.get('type')!r} is not supported")
    reward = (bundle / str(evaluator.get("url", "./reward.py"))).resolve()
    if not reward.exists():
        raise FileNotFoundError(f"{bundle.name}: {reward} is missing")

    timeout = int(os.environ.get("CUA_RL_REWARD_TIMEOUT", "180"))
    return {
        "id": spec["id"],
        "snapshot": source,
        "instruction": spec["instruction"],
        "source": source,
        "related_apps": [p.strip() for p in str(spec.get("app_type", "")).split(",") if p.strip()],
        "config": _rewrite_config(spec.get("config", []) or [], bundle),
        "trajectory": "trajectories/",
        "evaluator": {
            "postconfig": [
                {
                    "type": "upload_file",
                    "parameters": {
                        "files": [{"local_path": str(reward), "path": GUEST_REWARD_PATH}]
                    },
                }
            ],
            "func": "cua_rl_reward",
            "result": {
                "type": "vm_command_line",
                # 2>&1 because get_vm_command_line returns stdout only, and a reward script
                # that dies on a missing dependency says so on stderr.
                "command": f"cd /home/user && timeout {timeout} python3 {GUEST_REWARD_PATH} 2>&1",
                "shell": True,
            },
        },
    }


def materialize(
    rows: list[dict[str, Any]], source: str, out: Path, bundles_root: Path | None = None
) -> Path:
    """Write ``<out>/examples/<source>/<id>.json`` for each row, plus the runner's meta file.

    ``bundles_root`` replaces the row's recorded bundle directory with ``<root>/<id>``, since
    the rows are built on one machine and the runner materializes on another.
    """
    (out / "examples" / source).mkdir(parents=True, exist_ok=True)
    ids, failed = [], []
    for row in rows:
        bundle = Path(bundles_root) / row["id"] if bundles_root else Path(row["dir"])
        try:
            task = to_osworld(bundle, source)
        except (FileNotFoundError, ValueError, KeyError) as exc:
            failed.append({"id": row.get("id"), "error": str(exc)})
            continue
        (out / "examples" / source / f"{task['id']}.json").write_text(
            json.dumps(task, indent=2) + "\n"
        )
        ids.append(task["id"])
    meta = out / f"test_{source}.json"
    meta.write_text(json.dumps({source: ids}, indent=1) + "\n")
    if failed:
        (out / f"failed_{source}.json").write_text(json.dumps(failed, indent=2) + "\n")
    logger.info("materialized %d/%d %s tasks into %s", len(ids), len(rows), source, out)
    print(f"{source}: {len(ids)} written, {len(failed)} skipped -> {meta}")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", required=True, help="JSONL from scripts/build_pool.py or sample_screening.py")
    ap.add_argument("--source", required=True, choices=("cuagym", "hybridcua"))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument(
        "--bundles-root",
        type=Path,
        help="directory holding <id>/ bundles on THIS machine, replacing the rows' recorded paths",
    )
    ap.add_argument("--print-requirements", action="store_true")
    args = ap.parse_args(argv)

    if args.print_requirements:
        print(" ".join(GUEST_REQUIREMENTS))
        return 0

    rows = [json.loads(line) for line in Path(args.rows).open()]
    materialize(rows, args.source, args.out, args.bundles_root)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sys.exit(main())
