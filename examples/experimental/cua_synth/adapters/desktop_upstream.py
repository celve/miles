"""Upstream ScaleCUA and HybridCUA tasks as desktop records: the catalog, the live re-admission gate, and the Harbor replay.

    # the catalog JSONL failure-driven generation maps learner failures through (train families only)
    python -m examples.experimental.cua_synth.adapters.desktop_upstream catalog --split-file splits.json \\
        --scalecua-data <HF extreme1228/ScaleCUA snapshot> --hybridcua-bundles <HybridCUA-8K rlvr/ dir> --out catalog.jsonl

    # D2: gate every task that has a hand oracle, plus an always-1 and an always-0 copy of each
    python -m examples.experimental.cua_synth.adapters.desktop_upstream gate --scalecua-dir <SCALE-CUA checkout> \\
        --scalecua-data ... --hybridcua-bundles ... --split-file splits.json --out gate-run --concurrency 8

    # D4: admitted records as Harbor task dirs, the oracle replayed through harbor_agent_function.run
    python -m examples.experimental.cua_synth.adapters.desktop_upstream replay --admitted gate-run/admitted.jsonl \\
        --tasks-dir harbor-tasks --scalecua-dir ... --scalecua-data ... --out replay.jsonl

Live commands need AgentENV: E2B_API_URL, E2B_SANDBOX_URL and E2B_API_KEY as `scalecua_desktop/README.md` says.
"""

import argparse
import asyncio
import base64
import json
import logging
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from examples.experimental.cua_synth.adapters import desktop_oracles
from examples.experimental.cua_synth.adapters.desktop import (
    FAMILY,
    SOURCES,
    SUPPORTED_STEPS,
    DesktopSubstrate,
    world_id,
)
from examples.experimental.cua_synth.gate import run_gate
from examples.experimental.cua_synth.record import Candidate, Provenance, Script, TaskRecord
from examples.experimental.cua_synth.splits import SplitFile, load_or_create

logger = logging.getLogger(__name__)

# Data, not code: an always-true and an always-false check on the guest's own echo.
_ECHO = {"type": "vm_command_line", "command": ["echo", "cua-synth"], "shell": False}
CORRUPTIONS = {
    "always_one": {
        "python-reward": "print('REWARD: 1.0')",
        "osworld-evaluator": {
            "func": "check_include_exclude",
            "result": _ECHO,
            "expected": {"type": "rule", "rules": {"include": ["cua-synth"], "exclude": []}},
        },
    },
    "always_zero": {
        "python-reward": "print('REWARD: 0.0')",
        "osworld-evaluator": {
            "func": "check_include_exclude",
            "result": _ECHO,
            "expected": {"type": "rule", "rules": {"include": ["never-printed"], "exclude": []}},
        },
    },
}


def _scalecua_tasks(scalecua_data: str | Path | None) -> dict[str, tuple[str, Path]]:
    if not scalecua_data:
        return {}
    root = Path(scalecua_data) / "osworld/rl_tasks"
    return {p.stem: (p.parent.name, p) for p in sorted(root.glob("*/*.json"))}


def _hybridcua_bundles(bundles: str | Path | None) -> dict[str, Path]:
    if not bundles:
        return {}
    return {d.name: d for d in sorted(Path(bundles).iterdir()) if (d / "config.json").exists()}


_HOME_PATH = re.compile(r"(?:/home/user|~)(/[\w.-]+)+")


def _home_files(*texts: str) -> list[str]:
    """Agent-visible paths under the home dir that a bundle's config or setup script names."""
    found = set()
    for text in texts:
        for m in _HOME_PATH.finditer(text):
            path = "/home/user" + m.group(0).removeprefix("~").removeprefix("/home/user").rstrip(".")
            if not any(part.startswith(".") for part in path.split("/")) and path != "/home/user/initial_setup.py":
                found.add(path)
    return sorted(p for p in found if not any(q.startswith(p + "/") for q in found))


def _replayable(config: list) -> bool:
    return all(isinstance(s, dict) and s.get("type") in SUPPORTED_STEPS for s in config)


def catalog(*, scalecua_data=None, hybridcua_bundles=None) -> list[dict]:
    """One row per upstream task the replayer can reset: `{task_id, world_id, instruction, app, files}`."""
    rows = []
    for stem, (domain, path) in _scalecua_tasks(scalecua_data).items():
        if domain not in SOURCES["scalecua"].domains:
            continue
        task = json.loads(path.read_text())
        if not _replayable(task.get("config") or []):
            continue
        steps = [s for s in task.get("config") or [] if isinstance(s, dict) and s.get("type") == "download"]
        files = [f["path"] for s in steps for f in s["parameters"]["files"]]
        rows.append(
            {
                "task_id": stem,
                "world_id": world_id("scalecua", domain),
                "instruction": task["instruction"],
                "app": FAMILY[domain],
                "files": files,
            }
        )
    for name, d in _hybridcua_bundles(hybridcua_bundles).items():
        cfg = json.loads((d / "config.json").read_text())
        if cfg.get("app_type") not in SOURCES["hybridcua"].domains or not _replayable(cfg.get("config") or []):
            continue
        setup = [p.read_text(errors="replace") for p in sorted(d.glob("*.py")) if p.name != "reward.py"]
        rows.append(
            {
                "task_id": name,
                "world_id": world_id("hybridcua", cfg["app_type"]),
                "instruction": cfg["instruction"],
                "app": FAMILY[cfg["app_type"]],
                "files": _home_files(json.dumps(cfg), *setup),
            }
        )
    return rows


def summaries(rows: list[dict], per_world: int = 20) -> dict[str, list[dict]]:
    by_world: dict[str, list[dict]] = {}
    for row in rows:
        if len(by_world.setdefault(row["world_id"], [])) < per_world:
            by_world[row["world_id"]].append({k: row[k] for k in ("task_id", "instruction", "files")})
    return by_world


def _record(candidate: Candidate, world: str, parent: str, split_file) -> TaskRecord:
    world_family = FAMILY[world.partition("-")[2]]
    record = TaskRecord.from_candidate(
        candidate,
        substrate=DesktopSubstrate.name,
        world_id=world,
        world_family=world_family,
        split=split_file.families[world_family] if split_file else "train",
        provenance=Provenance(strategy="upstream", parent_task=parent),
    )
    return record


def scalecua_record(path: Path, solution: dict, split_file=None) -> TaskRecord:
    task = json.loads(Path(path).read_text())
    candidate = Candidate(
        instruction=task["instruction"],
        verifier=Script(lang="osworld-evaluator", source=json.dumps(task["evaluator"])),
        oracle=Script(**solution["oracle"]),
        probes=solution["probes"],
        reset={"config": task.get("config", [])},
    )
    return _record(candidate, world_id("scalecua", Path(path).parent.name), Path(path).stem, split_file)


def hybridcua_record(bundle: Path, solution: dict, split_file=None) -> TaskRecord:
    bundle = Path(bundle)
    cfg = json.loads((bundle / "config.json").read_text())
    files = {
        f.name: base64.b64encode(f.read_bytes()).decode()
        for f in sorted(bundle.iterdir())
        if f.name not in ("config.json", "reward.py", "task.json")
    }
    candidate = Candidate(
        instruction=cfg["instruction"],
        verifier=Script(lang="python-reward", source=(bundle / "reward.py").read_text()),
        oracle=Script(**solution["oracle"]),
        probes=solution["probes"],
        reset={"config": cfg["config"], "files": files},
    )
    return _record(candidate, world_id("hybridcua", cfg["app_type"]), bundle.name, split_file)


def corrupted(record: TaskRecord, kind: str) -> TaskRecord:
    """The same task with its verifier replaced by an always-1 or always-0 one; the gate must reject it."""
    replacement = CORRUPTIONS[kind][record.verifier.lang]
    source = replacement if isinstance(replacement, str) else json.dumps(replacement)
    return record.model_copy(
        update={
            "id": f"{record.id}-{kind}",
            "verifier": Script(lang=record.verifier.lang, source=source),
            "provenance": record.provenance.model_copy(update={"strategy": f"corrupted:{kind}"}),
        }
    )


def upstream_records(*, scalecua_data=None, hybridcua_bundles=None, split_file=None) -> list[TaskRecord]:
    """Every upstream task with a hand oracle in `desktop_oracles`, from whichever datasets are given."""
    records = []
    scalecua = _scalecua_tasks(scalecua_data)
    for stem, solution in desktop_oracles.SCALECUA.items():
        if stem in scalecua:
            records.append(scalecua_record(scalecua[stem][1], solution, split_file))
        elif scalecua:
            raise FileNotFoundError(f"ScaleCUA task {stem} is not in {scalecua_data}")
    bundles = _hybridcua_bundles(hybridcua_bundles)
    for name, solution in desktop_oracles.HYBRIDCUA.items():
        if name in bundles:
            records.append(hybridcua_record(bundles[name], solution, split_file))
        elif bundles:
            raise FileNotFoundError(f"HybridCUA bundle {name} is not in {hybridcua_bundles}")
    return records


def _gate_one(substrate: DesktopSubstrate, record: TaskRecord, attempts: int) -> dict:
    started = time.monotonic()
    record.gate = run_gate(substrate, record, attempts=attempts)
    return {"record": record, "seconds": round(time.monotonic() - started, 1)}


def gate_main(args) -> dict:
    substrate = DesktopSubstrate(
        scalecua_dir=args.scalecua_dir, scalecua_data=args.scalecua_data, hybridcua_bundles=args.hybridcua_bundles
    )
    split_file = load_or_create(args.split_file, substrate.list_worlds())
    originals = upstream_records(
        scalecua_data=args.scalecua_data, hybridcua_bundles=args.hybridcua_bundles, split_file=split_file
    )
    if args.only:
        originals = [r for r in originals if r.provenance.parent_task in args.only]
    jobs = list(originals) + ([] if args.no_corrupted else [corrupted(r, k) for r in originals for k in CORRUPTIONS])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.concurrency) as pool:
        results = list(pool.map(lambda r: _gate_one(substrate, r, args.attempts), jobs))
    summary = {"originals": {}, "corrupted": {}}
    with (out / "gated.jsonl").open("w") as gated, (out / "admitted.jsonl").open("w") as admitted:
        for res in results:
            record = res["record"]
            kind = "originals" if record.provenance.strategy == "upstream" else "corrupted"
            source = record.world_id.partition("-")[0]
            bucket = summary[kind].setdefault(source, Counter())
            bucket[record.gate.status] += 1
            if record.gate.status != "admitted":
                bucket[f"cause:{record.gate.reason.split(':')[0]}"] += 1
            row = {
                "parent": record.provenance.parent_task,
                "kind": record.provenance.strategy,
                "seconds": res["seconds"],
            }
            gated.write(json.dumps({**row, "id": record.id, "gate": record.gate.model_dump()}) + "\n")
            if kind == "originals" and record.gate.status == "admitted":
                record.native = substrate.to_native(record)
                admitted.write(record.to_jsonl() + "\n")
    summary = {k: {s: dict(c) for s, c in v.items()} for k, v in summary.items()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


def materialize(records: list[TaskRecord], tasks_dir: Path) -> None:
    """Write each record's Harbor task dir, emitted afresh: a stored native may predate the verifier guard."""
    from examples.experimental.cua_synth.adapters.desktop import split_world
    from examples.experimental.cua_synth.adapters.desktop_harbor import harbor_task, write_task_dir

    for record in records:
        record.native = harbor_task(record, split_world(record.world_id)[0])
        write_task_dir(record.native, tasks_dir)


def replay_main(args) -> list[dict]:
    """Run each admitted record's Harbor task through harbor_agent_function.run with Harbor's oracle (or nop) agent."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "harbor"))
    import harbor_agent_function

    records = [TaskRecord.model_validate_json(line) for line in Path(args.admitted).read_text().splitlines() if line]
    tasks_dir = Path(args.tasks_dir)
    materialize(records, tasks_dir)
    os.environ["HARBOR_TASKS_DIR"] = str(tasks_dir)
    os.environ["HARBOR_ENV_TYPE"] = "e2b"
    os.environ.setdefault("HARBOR_TRIALS_DIR", str(Path(args.out).with_suffix("")) + "-trials")
    rows = []

    async def one(record: TaskRecord) -> dict:
        native = record.native
        os.environ["HARBOR_ENV_KWARGS"] = json.dumps(native["env_kwargs"])
        if native["verifier_import_path"]:
            os.environ["HARBOR_VERIFIER_IMPORT_PATH"] = native["verifier_import_path"]
            judges = str(Path(args.scalecua_data) / "osworld/judge_functions/rl_tasks")
            os.environ["HARBOR_VERIFIER_KWARGS"] = json.dumps(
                {"scalecua_dir": args.scalecua_dir, "judges_dir": judges}
            )
        else:
            os.environ.pop("HARBOR_VERIFIER_IMPORT_PATH", None)
            os.environ.pop("HARBOR_VERIFIER_KWARGS", None)
        for key, value in native["agent_env"].items():
            if args.agent == native["row"]["metadata"]["agent_name"]:
                os.environ[key] = value
            else:
                os.environ.pop(key, None)
        metadata = {**native["row"]["metadata"], "agent_name": args.agent}
        started = time.monotonic()
        try:
            out = await harbor_agent_function.run(args.base_url, native["row"]["prompt"], {}, metadata)
        except Exception as e:  # InfraAbort and setup errors
            out = {"error": f"{type(e).__name__}: {e}"[:1000]}
        return {
            "id": record.id,
            "parent": record.provenance.parent_task,
            "seconds": round(time.monotonic() - started, 1),
            **out,
        }

    async def all_of_them():
        # Env vars select each trial's template and verifier, so trials of one run go one at a time.
        for record in records:
            row = await one(record)
            rows.append(row)
            print(
                json.dumps({k: row.get(k) for k in ("parent", "reward", "exit_status", "error", "seconds")}),
                flush=True,
            )

    asyncio.run(all_of_them())
    Path(args.out).write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))
    scored = Counter(r.get("reward") for r in rows)
    print(json.dumps({"tasks": len(rows), "rewards": {str(k): v for k, v in scored.items()}}))
    return rows


def main(argv: list[str] | None = None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("catalog", "gate", "replay"):
        s = sub.add_parser(name)
        s.add_argument("--scalecua-data", help="HF extreme1228/ScaleCUA snapshot (holds osworld/rl_tasks)")
        s.add_argument("--hybridcua-bundles", help="directory of extracted HybridCUA-8K RL bundles")
        s.add_argument("--scalecua-dir", help="SCALE-CUA checkout (for osworld-evaluator verifiers)")
        s.add_argument("--out", required=True)
    sub.choices["catalog"].add_argument(
        "--split-file", help="keep only tasks whose app family is train in this split file"
    )
    gate = sub.choices["gate"]
    gate.add_argument("--split-file", required=True)
    gate.add_argument("--concurrency", type=int, default=8)
    gate.add_argument("--attempts", type=int, default=3)
    gate.add_argument("--only", nargs="*", help="parent task ids to gate (default: every task with an oracle)")
    gate.add_argument("--no-corrupted", action="store_true")
    replay = sub.choices["replay"]
    replay.add_argument("--admitted", required=True)
    replay.add_argument("--tasks-dir", required=True)
    replay.add_argument(
        "--agent", default="oracle", help="Harbor agent to run: oracle, nop for the untouched control, or computer-1"
    )
    replay.add_argument(
        "--base-url",
        default="http://127.0.0.1:1",
        help="model server root (Miles appends /v1) for a model-driven agent",
    )
    args = p.parse_args(argv)
    if args.cmd == "catalog":
        rows = catalog(scalecua_data=args.scalecua_data, hybridcua_bundles=args.hybridcua_bundles)
        if args.split_file:
            families = SplitFile.model_validate_json(Path(args.split_file).read_text()).families
            rows = [r for r in rows if families.get(r["app"]) == "train"]
        Path(args.out).write_text(
            "".join(json.dumps({k: r[k] for k in ("task_id", "world_id", "instruction", "app")}) + "\n" for r in rows)
        )
        print(f"{len(rows)} tasks -> {args.out}")
    elif args.cmd == "gate":
        gate_main(args)
    else:
        replay_main(args)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
