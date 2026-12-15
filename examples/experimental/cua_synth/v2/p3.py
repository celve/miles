"""P3's MobileGym measurement (design §5, §9 P3, Manager's pick A1): fresh bundle-carrying rollouts on upstream
MobileGym train tasks, blind packets for an independent labeller, the calibration manifest, the solver comparison
and per-turn latency.

Every upstream train task (``runtime_catalog.mobilegym``) is an S4 candidate with no spec, run through
``Tries.rollouts`` (``pillar1.agent.run`` with evidence on, the real reward call), so a rollout is laid out as S4's:

    <out>/candidates/<task_id>/
      candidate.json, calls.jsonl
      <folder>/<n>/{rollout.json, trace/}     folder ``rollouts`` for the policy, ``solver-<name>`` for a solver

A task's workflow is its task id, so the development and evaluation halves (``calibrate.half``) never share a task.
``--split test`` takes MobileGym's 256 benchmark test tasks instead, which share no id with the train tasks: their
prompts exist only after reset, so each record's instruction is a placeholder, and a fresh evaluation set built on them
needs an independent label on every rollout (``manifest --independent all``).
The verifier's label is the upstream verifier's state verdict, MobileGym's ``signals.passed`` in the saved report (the
signal the v2 path reads), not the rollout's ``state_success``, which on upstream rows is the episode's ``is_correct``
and so fails a right state that never called done (design A3); a rollout the verifier never scored has none.
A rollout's instruction is the one its actor was shown, read from its first logged turn: MobileGym's reset renders some
prompts against the live date, so the catalog's text can differ. An independent label, where the labeller gave one, replaces it in the manifest, and every
evaluation-half rollout must have one (``cant_tell`` excludes it). Packets carry an instruction, the final answer, the masked start→end changes and every frame, under
ids that name neither the actor nor the task; the key that maps them back is written beside the packets' folder.

    python -m examples.experimental.cua_synth.v2.p3 rollouts <out> --url URL --checkpoint iter_39 [--role policy] \\
        [--name iter_39] [--split train|test] [--tasks all|dev|eval|<file>] [--count 2] [--concurrency 32]
    python -m examples.experimental.cua_synth.v2.p3 masks <dir> [--tasks all]   # learn the no-op masks still missing
    python -m examples.experimental.cua_synth.v2.p3 packets <out> <dest> --masks DIR [--half dev|eval|all]
    python -m examples.experimental.cua_synth.v2.p3 manifest <out> <manifest.jsonl> --labels <dest>/labels.jsonl \\
        [--half dev|eval|all] [--independent eval|all]
    python -m examples.experimental.cua_synth.v2.p3 solvers <out>
    python -m examples.experimental.cua_synth.v2.p3 latency <out>
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import shutil
import statistics
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

from examples.experimental.cua_synth import runtime_catalog
from examples.experimental.cua_synth.v2 import calibrate
from examples.experimental.cua_synth.v2.author import describe
from examples.experimental.cua_synth.v2.bundle import Trace
from examples.experimental.cua_synth.v2.diff import Masks, diff, material
from examples.experimental.cua_synth.v2.tries import Actor, Candidate, Tries

POLICY_FOLDER = "rollouts"
LABELS = (*calibrate.LABELS, "cant_tell")
PACKET_SCHEMA = "cua_synth.v2.p3.packet/1"
TASK_PREFIX = "Task: "  # pillar1.prompt.task_turn
INDEPENDENT_HALVES = frozenset({"eval"})
SPLITS = ("train", "test")


def candidates(tasks: Iterable[str] | None = None, split: str = "train") -> list[Candidate]:
    """The upstream tasks of ``split`` as spec-less candidates, in catalog order; ``tasks`` narrows them by task id."""
    if split not in SPLITS:
        raise ValueError(f"split {split!r}; one of {SPLITS}")
    wanted = None if tasks is None else set(tasks)
    every = train_candidates() if split == "train" else test_candidates()
    found = [c for c in every if wanted is None or c.id in wanted]
    if wanted is not None and (missing := sorted(wanted - {c.id for c in found})):
        raise ValueError(f"not upstream MobileGym {split} tasks with a prompt: {missing}")
    return found


def train_candidates() -> list[Candidate]:
    # every train task counts here, whatever split its family takes in training
    splits = {row["suite"]: "train" for row in runtime_catalog._mobilegym_rows("train")}
    items = runtime_catalog.mobilegym(splits)
    return [
        Candidate(id=i.record.reset["task_id"], record=i.record)
        for i in items
        if isinstance(i, runtime_catalog.Converted)
    ]


def test_candidates() -> list[Candidate]:
    """MobileGym's benchmark test tasks, on the train tasks' template; the instruction shown is the one reset renders."""
    template = runtime_catalog.mobilegym_template.alias()
    out = []
    for row in runtime_catalog._mobilegym_rows("test"):
        record = runtime_catalog.RuntimeTaskRecord(
            id=f"mobilegym:{row['task_id']}",
            template=template,
            instruction=f"MobileGym test task {row['task_id']}, rendered at reset",
            reset={"task_id": row["task_id"], "task_seed": row["task_seed"]},
            verify={"lang": "mobilegym-judge", "source": json.dumps({"task_id": row["task_id"]})},
            split="held_out",
            family=row["suite"],
        )
        out.append(Candidate(id=row["task_id"], record=record))
    return out


def pick(spec: str, split: str = "train") -> list[str] | None:
    """``all``, a half of the workflows (``dev``/``eval``), or a file of task ids, one per line."""
    if spec == "all":
        return None
    if spec in ("dev", "eval"):
        return [c.id for c in candidates(split=split) if calibrate.half(c.id) == spec]
    return [line.strip() for line in Path(spec).read_text().splitlines() if line.strip()]


async def collect(tries: Tries, role: str, chosen: Sequence[Candidate], count: int, folder: str) -> list[dict]:
    """``count`` valid rollouts of ``role`` per candidate into ``<task>/<folder>``, infra reruns within S4's budget."""

    async def one(candidate: Candidate) -> list[dict]:
        candidate.save(tries.home(candidate.id))
        return await tries.rollouts(candidate, role, count, folder=folder)

    return [r for rows in await asyncio.gather(*(one(c) for c in chosen)) for r in rows]


def rollouts(out: Path, folder: str = POLICY_FOLDER) -> list[dict]:
    """Every valid rollout in ``folder`` across tasks, each with its directory, task and record."""
    found = []
    for home in sorted((Path(out) / "candidates").iterdir()):
        if not (home / "candidate.json").exists():
            continue
        record = Candidate.load(home).record
        shown = None
        for path in sorted((home / folder).glob("*/rollout.json"), key=lambda p: int(p.parent.name)):
            row = json.loads(path.read_text())
            if row["valid"]:
                shown = shown if shown is not None else shown_instructions(home)
                key = f"{folder}/{path.parent.name}"
                if key not in shown:
                    raise ValueError(f"{path.parent}: no logged first turn names the instruction its actor was shown")
                found.append({**row, "dir": str(path.parent), "task": home.name, "record": record,
                              "instruction": shown[key], "verifier": verifier_state(row)})  # fmt: skip
    return found


def verifier_state(row: dict) -> str | None:
    """The upstream verifier's state verdict for a rollout: ``completed`` or ``failed`` from MobileGym's
    ``signals.passed``, or None where the verifier never ran or reported no such signal."""
    details = (row.get("pillar1") or {}).get("details")
    try:
        passed = ((json.loads(details) if isinstance(details, str) else details or {}).get("signals") or {})["passed"]
    except (KeyError, TypeError, ValueError):
        return None
    return None if passed is None else ("completed" if passed >= 1.0 else "failed")


def shown_instructions(home: Path) -> dict[str, str]:
    """``<folder>/<n>`` → the instruction the actor saw on its first turn, from the task's call log."""
    shown = {}
    path = Path(home) / "calls.jsonl"
    for line in path.read_text().splitlines() if path.exists() else ():
        call = json.loads(line)
        if call["context"].get("turn") != 1:
            continue
        users = [m for m in call["messages"] if m["role"] == "user"]
        parts = users[0]["content"] if users and isinstance(users[0]["content"], list) else []
        texts = [p["text"] for p in parts if p.get("type") == "text" and p["text"].startswith(TASK_PREFIX)]
        if texts:
            shown[call["context"]["rollout"]] = texts[0].removeprefix(TASK_PREFIX)
    return shown


async def learn_masks(folder: Path, apps: Iterable[str]) -> dict[str, str]:
    """The explorer's no-op masks (``explore.MaskStore``) for each app in ``apps`` that ``folder`` lacks, learned on a
    bare v2 reset of the app; returns app → ``learned``, ``present`` or the error."""
    from examples.experimental.browser_page.sandbox import SandboxSpec
    from examples.experimental.cua_synth.v2.explore import SANDBOX_TTL_S, MaskError, MaskStore
    from examples.experimental.cua_synth.v2.inventory import INVENTORY_DIR, Inventory
    from examples.experimental.pillar1 import records

    cells = {c.app: c for c in reversed(Inventory.load(INVENTORY_DIR / "mobilegym.json").cells)}
    store = MaskStore(Path(folder).parent, SandboxSpec(ttl_s=SANDBOX_TTL_S, metadata={"recipe": "cua_synth_p3"}))
    if store.dir != Path(folder):
        raise ValueError(f"masks live in a folder named masks, not {folder}")
    done: dict[str, str] = {}
    for app in sorted(set(apps)):
        if store.path(app).exists() and (store.dir / f"{app}.stock.json").exists():
            done[app] = "present"
            continue
        cell = cells[app]
        record = runtime_catalog.RuntimeTaskRecord(
            id=f"cua_synth:p3-masks-{app}", template=records.mobilegym_pin(), instruction=f"Open {cell.app_name}.",
            reset={"apps": [app]}, verify={"lang": "mobilegym-assert", "source": json.dumps(
            {"assertions": [{"path": app, "op": "nonempty"}], "expected_changes": []}),
            "reward": "success"}, split="train", family=cell.family)  # fmt: skip
        try:
            await store.get(cell, records.materialize(record))
            done[app] = "learned"
        except (MaskError, OSError, ValueError) as e:
            done[app] = f"{type(e).__name__}: {e}"[:500]
    return done


def packet_id(rollout_dir: str) -> str:
    return "p" + hashlib.sha256(str(Path(rollout_dir).resolve()).encode()).hexdigest()[:12]


def apps_of(trace: Trace) -> list[str]:
    record = trace.record or {}
    return list((record.get("synth") or {}).get("apps") or record.get("apps") or [])


def write_packets(rows: Sequence[dict], dest: Path, masks_dir: Path | None) -> dict[str, str]:
    """One folder per rollout with what a blind labeller may see; returns packet id → rollout dir."""
    dest.mkdir(parents=True, exist_ok=True)
    masks_for = calibrate.masks_from(masks_dir)
    key = {}
    for row in rows:
        trace_dir = Path(row["dir"]) / "trace"
        trace = Trace.load(trace_dir)
        pid = packet_id(row["dir"])
        home = dest / pid
        if home.exists():
            shutil.rmtree(home)
        (home / "frames").mkdir(parents=True)
        frames = sorted((trace_dir / "frames").glob("*.png"), key=lambda p: int(p.stem))
        for frame in frames:
            shutil.copy(frame, home / "frames" / frame.name)
        changes = material(diff(trace.start, trace.last), masks_for(trace))
        body = {
            "schema": PACKET_SCHEMA,
            "packet": pid,
            "instruction": row["instruction"],
            "final_answer": trace.last.episode.answer if trace.last.episode else None,
            "apps": apps_of(trace),
            "changes": [describe(c) for c in changes],
            "frames": [f"frames/{p.name}" for p in frames],
        }
        (home / "packet.json").write_text(json.dumps(body, ensure_ascii=False, indent=1))
        key[pid] = row["dir"]
    return key


def load_labels(path: Path | None) -> dict[str, dict]:
    """The labeller's ``{packet, label, reason}`` rows by packet id, the last one winning."""
    if path is None or not Path(path).exists():
        return {}
    labels = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            if row["label"] not in LABELS:
                raise ValueError(f"{row['packet']}: label {row['label']!r} is not one of {LABELS}")
            labels[row["packet"]] = row
    return labels


def manifest_rows(
    rows: Sequence[dict], labels: dict[str, dict], actor: str, *, require: frozenset[str] = INDEPENDENT_HALVES
) -> tuple[list[dict], list[dict]]:
    """The calibration manifest (independent label where given and decided, else the verifier's) and its label
    table: every rollout's verifier label, independent label and the one used (None when excluded: ``cant_tell``, or
    no label at all). A rollout in a half named by ``require``, or of a held-out task (``--split test``, a fresh
    evaluation set), without an independent label is refused, never filled from the verifier."""
    needs = [r for r in rows if calibrate.half(r["task"]) in require or r["record"].split == "held_out"]
    if missing := [r["dir"] for r in needs if packet_id(r["dir"]) not in labels]:
        raise ValueError(
            f"{len(missing)} rollouts of the {sorted(require)} half or held out have no independent label: {missing[:5]}"
        )
    manifest, table = [], []
    for row in rows:
        verifier = row["verifier"]
        given = labels.get(packet_id(row["dir"]))
        independent = given["label"] if given else None
        used = None if independent == "cant_tell" else independent or verifier
        table.append({"rollout": row["dir"], "packet": packet_id(row["dir"]), "workflow": row["task"],
                      "half": calibrate.half(row["task"]), "verifier": verifier, "independent": independent,
                      "used": used, "eligible": row["eligible"], "exit_status": row["exit_status"]})  # fmt: skip
        if used is None:
            continue
        manifest.append({"rollout": row["dir"], "label": used, "family": row["record"].family, "actor": actor,
                         "workflow": row["task"], "instruction": row["instruction"]})  # fmt: skip
    return manifest, table


def success_table(out: Path) -> dict:
    """Per rollout folder (an actor): tasks run, valid rollouts, successes, the pooled rate and the mean of per-task
    rates (each task weighted once, whatever its rollout count), overall and on the tasks every folder ran; a success
    is eligible and rewarded 1, as S4 counts it."""
    homes = [h for h in (Path(out) / "candidates").iterdir() if (h / "candidate.json").exists()]
    folders = sorted({p.parent.parent.name for h in homes for p in h.glob("*/*/rollout.json")})
    by = {f: {r["task"]: [] for r in rollouts(out, f)} for f in folders}
    for f in folders:
        for r in rollouts(out, f):
            by[f][r["task"]].append(bool(r["eligible"] and r["reward"] == 1.0))
    shared = set.intersection(*(set(t) for t in by.values())) if by else set()

    def rate(results: dict[str, list[bool]], tasks: Iterable[str]) -> dict:
        flat = [s for t in tasks for s in results[t]]
        tasks = list(tasks)
        return {"tasks": len(tasks), "rollouts": len(flat), "successes": sum(flat),
                "rate": sum(flat) / len(flat) if flat else 0.0,
                "task_mean": statistics.fmean(sum(results[t]) / len(results[t]) for t in tasks) if tasks else 0.0,
                "tasks_solved": sum(any(results[t]) for t in tasks)}  # fmt: skip

    return {f: {"all": rate(r, list(r)), "shared": rate(r, sorted(shared))} for f, r in by.items()} | {
        "shared_tasks": len(shared)
    }


def quantile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))] if ordered else 0.0


def latency(out: Path) -> dict:
    """Per-turn chat wall time by call-log stage (one stage per actor role and folder), from every task's calls."""
    walls: dict[str, list[float]] = {}
    errors: dict[str, int] = {}
    for path in (Path(out) / "candidates").glob("*/calls.jsonl"):
        for line in path.read_text().splitlines():
            call = json.loads(line)
            walls.setdefault(call["stage"], []).append(float(call.get("wall_s") or 0.0))
            errors[call["stage"]] = errors.get(call["stage"], 0) + bool(call.get("error"))
    return {
        stage: {
            "calls": len(w),
            "errors": errors[stage],
            "mean": statistics.fmean(w),
            "p50": quantile(w, 0.5),
            "p90": quantile(w, 0.9),
            "p99": quantile(w, 0.99),
            "max": max(w),
        }  # fmt: skip
        for stage, w in sorted(walls.items())
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("rollouts", help="rollouts of one actor on upstream train tasks")
    run.add_argument("out", type=Path)
    run.add_argument("--url", required=True)
    run.add_argument("--checkpoint", required=True, help="recorded with each rollout")
    run.add_argument("--role", choices=("policy", "solver"), default="policy")
    run.add_argument("--name", default=None, help="a solver's folder is solver-<name>")
    run.add_argument("--request", default="{}", help="JSON merged into each chat request (model, sampling)")
    run.add_argument("--timeout", type=float, default=600.0, help="seconds per chat request")
    run.add_argument("--split", choices=SPLITS, default="train", help="MobileGym's train or benchmark test tasks")
    run.add_argument("--tasks", default="all", help="all, dev, eval, or a file of task ids")
    run.add_argument("--count", type=int, default=2)
    run.add_argument("--concurrency", type=int, default=32)
    mk = sub.add_parser("masks", help="learn the no-op masks the task set's apps still lack")
    mk.add_argument("dir", type=Path)
    mk.add_argument("--split", choices=SPLITS, default="train")
    mk.add_argument("--tasks", default="all")
    pk = sub.add_parser("packets", help="blind packets for the independent labeller")
    pk.add_argument("out", type=Path)
    pk.add_argument("dest", type=Path)
    pk.add_argument("--masks", type=Path, default=None)
    pk.add_argument("--half", choices=("dev", "eval", "all"), default="all")
    pk.add_argument("--folder", default=POLICY_FOLDER)
    mf = sub.add_parser("manifest", help="the calibration manifest and its label table")
    mf.add_argument("out", type=Path)
    mf.add_argument("manifest", type=Path)
    mf.add_argument("--labels", type=Path, default=None)
    mf.add_argument("--folder", default=POLICY_FOLDER)
    mf.add_argument("--actor", default="policy")
    mf.add_argument("--half", choices=("dev", "eval", "all"), default="all", help="the rollouts to write")
    mf.add_argument("--independent", choices=("eval", "all"), default="eval", help="halves needing independent labels")
    for name in ("solvers", "latency"):
        sub.add_parser(name).add_argument("out", type=Path)
    args = parser.parse_args(argv)

    if args.command == "rollouts":
        if args.concurrency < 1 or args.count < 1:
            parser.error("--concurrency and --count are at least 1")
        if args.role == "solver" and not args.name:
            parser.error("a solver needs --name")
        actor = Actor(args.role, args.url, args.checkpoint, json.loads(args.request), timeout_s=args.timeout)
        stand_in = Actor("policy", args.url, args.checkpoint)
        tries = Tries(args.out, actor if args.role == "policy" else stand_in, actor if args.role == "solver" else None,
                      concurrency=args.concurrency)  # fmt: skip
        folder = POLICY_FOLDER if args.role == "policy" else f"solver-{args.name}"
        chosen = candidates(pick(args.tasks, args.split), args.split)
        rows = asyncio.run(collect(tries, args.role, chosen, args.count, folder))
        print(json.dumps({"rollouts": len(rows), "successes": sum(r["success"] for r in rows), "folder": folder}))
    elif args.command == "masks":
        chosen = candidates(pick(args.tasks, args.split), args.split)
        apps = {a for c in chosen for a in runtime_catalog._mobilegym_apps()[c.id]}
        print(json.dumps(asyncio.run(learn_masks(args.dir, apps)), indent=1))
    elif args.command == "packets":
        rows = [r for r in rollouts(args.out, args.folder) if args.half in ("all", calibrate.half(r["task"]))]
        key = write_packets(rows, args.dest, args.masks)
        key_path = args.dest.parent / f"{args.dest.name}.key.json"
        merged = json.loads(key_path.read_text()) if key_path.exists() else {}
        key_path.write_text(json.dumps(merged | key, indent=1, sort_keys=True))
        print(json.dumps({"packets": len(key), "key": str(key_path)}))
    elif args.command == "manifest":
        rows = [r for r in rollouts(args.out, args.folder) if args.half in ("all", calibrate.half(r["task"]))]
        require = INDEPENDENT_HALVES if args.independent == "eval" else frozenset({"dev", "eval"})
        manifest, table = manifest_rows(rows, load_labels(args.labels), args.actor, require=require)
        args.manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in manifest))
        table_path = args.manifest.with_suffix(".labels.jsonl")
        table_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in table))
        print(json.dumps({"manifest": len(manifest), "table": str(table_path)}))
    elif args.command == "solvers":
        print(json.dumps(success_table(args.out), indent=1))
    else:
        print(json.dumps(latency(args.out), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
