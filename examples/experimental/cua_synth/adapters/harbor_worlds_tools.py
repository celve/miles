"""Harbor-worlds tools: upstream tasks as records, corrupted-verifier copies, a parallel gate, native emit and replay.

    T=python -m examples.experimental.cua_synth.adapters.harbor_worlds_tools
    K='--index worlds.json --tasks-dir /data/harbor_tasks'
    $T import $K --split-file splits.json --tasks 16bfe8-d14-h2 4shared--0 --webharbor-oracles oracles/ --out upstream.jsonl
    $T catalog $K --split-file splits.json --out catalog.jsonl         # train-split upstream tasks, for strategies
    $T corrupt --records upstream.jsonl --out corrupted.jsonl
    $T gate $K --records upstream.jsonl --out gated.jsonl --concurrency 8
    $T emit $K --records gated.jsonl --out /data/emitted              # admitted records -> <out>/<kind>/ + rows
    $T replay --emitted /data/emitted --kind wildawm --out replay.jsonl  # Miles's Harbor agent function, oracle agent

A WildAWM upstream record takes the task's check script as its verifier and its ``golden.py`` as its oracle; its
probes are the golden minus one interface's writes (web sites, MCP apps, workspace files), one per interface the
task's ``interface_flow`` names. WebHarbor ships no reference solutions, so a WebHarbor upstream record needs a
hand-written ``<task>.json`` under ``--webharbor-oracles``: ``{"oracle": <webharbor-oracle source>, "probes":
[{"name", "kind", "source"}]}``.
"""

import argparse
import ast
import asyncio
import json
import logging
import os
import re
import sys
import tomllib
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from examples.experimental.cua_synth.adapters.harbor_worlds import (
    ENV_KWARGS,
    WILDAWM_SDK_FILES,
    HarborWorlds,
    WorldEntry,
    emit_native,
    wildawm_checks,
)
from examples.experimental.cua_synth.adapters.harbor_worlds_index import WILDAWM_WEB_DB, catalog
from examples.experimental.cua_synth.gate import run_gate
from examples.experimental.cua_synth.record import Probe, Provenance, Script, TaskRecord
from examples.experimental.cua_synth.splits import load_or_create

logger = logging.getLogger(__name__)

_GOLDEN_EOF = "CUA_SYNTH_GOLDEN_EOF"
_WILDAWM_SOLVE = (
    "python3 /solution/golden.py",
    "bash /opt/wildawm-harbor/restore_webharbor.sh",
)
# How each interface's writes are undone after the golden ran, leaving the other interfaces' writes in place.
_WILDAWM_REVERT = {
    "web": "cp -f /baseline/webharbor/*.db /world/webharbor/\n",
    "mcp": "cp -a /baseline/data/. /world/data/\n",
    "cli": (
        "python3 - <<'PY'\n"
        "import filecmp, os, shutil\n"
        "base, ws = '/baseline/workspace', '/workspace'\n"
        "for d, _, names in os.walk(ws):\n"
        "    for n in names:\n"
        "        p = os.path.join(d, n); b = os.path.join(base, os.path.relpath(p, ws))\n"
        "        if not os.path.isfile(b):\n"
        "            os.remove(p)\n"
        "        elif not filecmp.cmp(p, b, shallow=False):\n"
        "            shutil.copy2(b, p)\n"
        "PY\n"
    ),
}
_ALWAYS_PASS = {
    "wildawm-checks": (
        "import json\n"
        'print("RESULT_JSON=" + json.dumps({"task": "always_pass", "checks": {"always": True}, '
        '"details": {}, "errors": {}, "verdict": "completed"}))\n'
    ),
    "webharbor-verify": 'import json\nprint(json.dumps({"task_id": "", "pass": True, "evidence": ["[PASS] always"]}))\n',
}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("import", "catalog", "gate", "emit"):
        s = sub.add_parser(name)
        s.add_argument("--index", type=Path, required=True)
        s.add_argument("--tasks-dir", type=Path, required=True)
        s.add_argument("--out", type=Path, required=True)
        if name in ("gate", "emit"):
            s.add_argument("--records", type=Path, required=True)
        if name in ("import", "catalog"):
            s.add_argument("--split-file", type=Path, required=True)
    sub.choices["import"].add_argument("--tasks", nargs="+", required=True, help="upstream task dir names")
    sub.choices["import"].add_argument("--webharbor-oracles", type=Path)
    sub.choices["gate"].add_argument("--concurrency", type=int, default=8)
    sub.choices["gate"].add_argument("--work-dir", default="/tmp/cua_synth_harbor")
    sub.choices["gate"].add_argument("--attempts", type=int, default=3)
    s = sub.add_parser("corrupt")
    s.add_argument("--records", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("replay")
    s.add_argument("--emitted", type=Path, required=True)
    s.add_argument("--kind", choices=tuple(ENV_KWARGS), required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--concurrency", type=int, default=8)
    args = p.parse_args(argv)
    {
        "import": _cmd_import,
        "catalog": _cmd_catalog,
        "corrupt": _cmd_corrupt,
        "gate": _cmd_gate,
        "emit": _cmd_emit,
        "replay": _cmd_replay,
    }[args.cmd](args)


def _read(path: Path) -> list[TaskRecord]:
    return [TaskRecord.model_validate_json(line) for line in path.read_text().splitlines() if line.strip()]


def _write(path: Path, records: list[TaskRecord]) -> None:
    path.write_text("".join(r.to_jsonl() + "\n" for r in records))


def _cmd_import(args) -> None:
    substrate = HarborWorlds(str(args.index), str(args.tasks_dir))
    split_file = load_or_create(args.split_file, substrate.list_worlds())
    assignment = split_file.assignments(substrate.list_worlds())
    by_task = {t: w for w in substrate.index.worlds for t in w.tasks}
    records, refused = [], {}
    for task in args.tasks:
        if task not in by_task:
            refused[task] = substrate.index.excluded.get(task, "not in the index")
            continue
        world = by_task[task]
        _, split = assignment[world.context.world.id]
        try:
            records.append(import_task(args.tasks_dir / task, world, split=split, oracles=args.webharbor_oracles))
        except ValueError as e:
            refused[task] = str(e)
    _write(args.out, records)
    print(json.dumps({"imported": len(records), "refused": refused}, indent=1))


def _cmd_catalog(args) -> None:
    substrate = HarborWorlds(str(args.index), str(args.tasks_dir))
    worlds = substrate.list_worlds()
    splits = {w: split for w, (_, split) in load_or_create(args.split_file, worlds).assignments(worlds).items()}
    rows = catalog(substrate.index, splits)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(json.dumps({"train_tasks": len(rows), "train_worlds": len({r["world_id"] for r in rows})}))


def import_task(task_dir: Path, world: WorldEntry, *, split: str, oracles: Path | None) -> TaskRecord:
    """An upstream task as a record: its own verifier, a reference oracle and probes, on its world."""
    if world.kind == "wildawm":
        verifier, oracle, probes = _wildawm_parts(task_dir)
    else:
        verifier, oracle, probes = _webharbor_parts(task_dir, oracles)
    return TaskRecord(
        id=f"harbor_worlds-{world.context.world.id}-{task_dir.name}",
        substrate=HarborWorlds.name,
        world_id=world.context.world.id,
        world_family=world.context.world.family,
        split=split,
        instruction=world.instructions[task_dir.name],
        verifier=verifier,
        oracle=oracle,
        probes=probes,
        provenance=Provenance(strategy="upstream", parent_task=task_dir.name),
    )


def _wildawm_parts(task_dir: Path) -> tuple[Script, Script, list[Probe]]:
    checks = sorted(p for p in (task_dir / "tests").glob("*.py") if p.name not in WILDAWM_SDK_FILES)
    if not checks:
        raise ValueError("has no check script")
    solve = (task_dir / "solution" / "solve.sh").read_text()
    if not all(step in solve for step in _WILDAWM_SOLVE):
        raise ValueError("its solve.sh is not golden.py followed by the site restore")
    golden = (task_dir / "solution" / "golden.py").read_text()
    if _GOLDEN_EOF in golden:
        raise ValueError(f"golden.py holds the heredoc marker {_GOLDEN_EOF}")
    meta = tomllib.loads((task_dir / "task.toml").read_text())["metadata"]
    probes = [
        Probe(name=f"no_{iface}", kind="partial", script=Script(lang="bash", source=golden_minus(golden, iface)))
        for iface in golden_writes(golden, meta)
    ]
    verifier = Script(lang="wildawm-checks", source=json.dumps({p.name: p.read_text() for p in checks}))
    return verifier, Script(lang="wildawm-golden", source=golden), probes


def golden_writes(golden: str, meta: dict) -> list[str]:
    """The interfaces whose state the golden writes, read from its source: a hop that only reads gets no probe,
    since putting back what it never changed leaves the oracle's state."""
    writes = {
        "web": any(WILDAWM_WEB_DB.get(site, "\0") in golden for site in meta.get("sites", [])),
        "mcp": any(f"{app}.db" in golden for app in meta.get("mcp_domains", [])),
        "cli": re.search(r"\bcli\b", meta.get("interface_flow", "")) is not None
        and _WRITES_FILE.search(golden) is not None,
    }
    return [iface for iface, written in writes.items() if written]


_WRITES_FILE = re.compile(r"\.write_text\(|\.write_bytes\(|open\([^)]*,\s*['\"][wax]")


def golden_minus(golden: str, interface: str) -> str:
    """A bash probe: the golden runs in full, then the writes of one interface are put back to the start state."""
    return (
        "#!/bin/bash\nset -euo pipefail\n"
        f"cat > /tmp/golden.py <<'{_GOLDEN_EOF}'\n{golden.rstrip()}\n{_GOLDEN_EOF}\n"
        "python3 /tmp/golden.py --workspace /workspace --data-dir /world/data "
        "--webharbor-dir /world/webharbor --baseline-dir /baseline\n"
        f"{_WILDAWM_REVERT[interface]}"
        "bash /opt/wildawm-harbor/restore_webharbor.sh\n"
    )


def _webharbor_parts(task_dir: Path, oracles: Path | None) -> tuple[Script, Script, list[Probe]]:
    path = (oracles / f"{task_dir.name}.json") if oracles else None
    if path is None or not path.is_file():
        raise ValueError("WebHarbor ships no reference solution and no hand-written oracle is given")
    spec = json.loads(path.read_text())
    module = tomllib.loads((task_dir / "task.toml").read_text())["environment"]["env"]["WH_VERIFY_MODULE"]
    probes = [
        Probe(name=p["name"], kind=p["kind"], script=Script(lang="webharbor-oracle", source=p["source"]))
        for p in spec["probes"]
    ]
    verifier = Script(lang="webharbor-verify", source=(task_dir / "tests" / f"{module}.py").read_text())
    return verifier, Script(lang="webharbor-oracle", source=spec["oracle"]), probes


def _cmd_corrupt(args) -> None:
    out, skipped = [], {}
    for record in _read(args.records):
        for kind, corrupted in corruptions(record).items():
            if corrupted is None:
                skipped[f"{record.id}:{kind}"] = "no literal the verifier checks and the oracle writes"
            else:
                out.append(corrupted)
    _write(args.out, out)
    print(json.dumps({"corrupted": len(out), "skipped": skipped}, indent=1))


def corruptions(record: TaskRecord) -> dict[str, TaskRecord | None]:
    """Mechanically broken copies of a record's verifier: one that always passes, one checking a swapped value."""
    lang = record.verifier.lang
    if lang.startswith("wildawm"):
        scripts = wildawm_checks(record.verifier)
        always = Script(lang="wildawm-checks", source=json.dumps({"check.py": _ALWAYS_PASS["wildawm-checks"]}))
        swaps = {n: value_swap(src, record.oracle.source) for n, src in scripts.items()}
        changed = {n: swap[0] for n, swap in swaps.items() if swap}
        swapped = Script(lang="wildawm-checks", source=json.dumps({**scripts, **changed})) if changed else None
    else:
        always = Script(lang=lang, source=_ALWAYS_PASS[lang])
        swap = value_swap(record.verifier.source, record.oracle.source)
        swapped = None if swap is None else Script(lang=lang, source=swap[0])
    copies = {"always_pass": always, "value_swap": swapped}
    return {
        kind: (
            None
            if script is None
            else record.model_copy(
                update={
                    "id": f"{record.id}-{kind}",
                    "verifier": script,
                    "gate": None,
                    "native": None,
                    "provenance": record.provenance.model_copy(
                        update={"strategy": f"corrupt:{kind}:{record.provenance.strategy}"}
                    ),
                }
            )
        )
        for kind, script in copies.items()
    }


def value_swap(verifier: str, oracle: str) -> tuple[str, int] | None:
    """The verifier with every checked value the oracle also writes replaced by a different value, and how many.

    Every one, not one: a verifier can accept a state through alternative evidence (a detail page or a search
    card), and a value swapped only in the branch the oracle does not take leaves the verdict unchanged.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)  # upstream verifiers hold invalid escapes
        tree = ast.parse(verifier)
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef))
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }
    written = oracle.casefold()
    values = {
        n.value
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant)
        and isinstance(n.value, str)
        and id(n) not in docstrings
        and _is_value(n.value)
        and n.value.casefold() in written
    }
    if not values:
        return None
    return _replace_constants(verifier, tree, values), len(values)


def _is_value(text: str) -> bool:
    """A literal that reads as data (a name, email, date, amount or file name), not code, SQL or a path."""
    if len(text) < 4 or "\n" in text or text.startswith(("/", "-", "%")) or "?" in text or "=" in text:
        return False
    if any(word in text.upper().split() for word in ("SELECT", "FROM", "WHERE", "INSERT", "UPDATE")):
        return False
    return any(c in text for c in " @.-") or any(c.isdigit() for c in text)


def _replace_constants(source: str, tree: ast.AST, values: set[str]) -> str:
    # ast column offsets count UTF-8 bytes, so splice the encoded source.
    data = source.encode()
    offsets = [0]
    for line in data.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    spans = sorted(
        (
            (offsets[n.lineno - 1] + n.col_offset, offsets[n.end_lineno - 1] + n.end_col_offset, n.value)
            for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value in values
        ),
        reverse=True,
    )
    for start, end, value in spans:
        data = data[:start] + repr(f"{value} swapped").encode() + data[end:]
    return data.decode()


def _cmd_gate(args) -> None:
    substrate = HarborWorlds(str(args.index), str(args.tasks_dir), work_dir=args.work_dir)
    records = _read(args.records)
    statuses, reasons = Counter(), Counter()
    with ThreadPoolExecutor(args.concurrency) as pool, args.out.open("w") as out:
        futures = {pool.submit(run_gate, substrate, r, attempts=args.attempts): r for r in records}
        for future in as_completed(futures):
            record = futures[future]
            record.gate = future.result()
            out.write(record.to_jsonl() + "\n")
            out.flush()
            statuses[record.gate.status] += 1
            if record.gate.reason:
                reasons[record.gate.reason.split(":")[0]] += 1
            logger.info("%s: %s %s", record.id, record.gate.status, record.gate.reason or "")
    print(json.dumps({"records": len(records), **statuses, "reasons": dict(reasons)}, indent=1))


def _cmd_emit(args) -> None:
    substrate = HarborWorlds(str(args.index), str(args.tasks_dir))
    rows: dict[str, list[dict]] = {}
    for record in _read(args.records):
        if record.gate is None or record.gate.status != "admitted":
            continue
        native = record.native or substrate.to_native(record)
        emit_native(native, args.tasks_dir, args.out / native["kind"])
        rows.setdefault(native["kind"], []).append(native["row"])
    for kind, kind_rows in rows.items():
        (args.out / f"{kind}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kind_rows))
    print(json.dumps({kind: len(r) for kind, r in rows.items()}))


def _cmd_replay(args) -> None:
    """Run each emitted row through Miles's Harbor agent function with Harbor's oracle agent."""
    harbor_example = Path(__file__).resolve().parents[2] / "harbor"
    sys.path.insert(0, str(harbor_example))  # the agent function imports its siblings by bare name
    os.environ.update(
        HARBOR_TASKS_DIR=str(args.emitted / args.kind),
        HARBOR_ENV_KWARGS=json.dumps(ENV_KWARGS[args.kind]),
    )
    os.environ.setdefault("HARBOR_ENV_TYPE", "agentenv")
    import harbor_agent_function

    rows = [
        json.loads(line) for line in (args.emitted / f"{args.kind}.jsonl").read_text().splitlines() if line.strip()
    ]
    results = asyncio.run(_replay(harbor_agent_function, rows, args.concurrency))
    args.out.write_text("".join(json.dumps(r) + "\n" for r in results))
    scores = Counter(r.get("reward") for r in results)
    print(json.dumps({"rows": len(rows), "rewards": {str(k): v for k, v in scores.items()}}))


async def _replay(agent_function, rows: list[dict], concurrency: int) -> list[dict]:
    gate = asyncio.Semaphore(concurrency)

    async def one(row: dict) -> dict:
        metadata = {**row["metadata"], "agent_name": "oracle"}
        async with gate:
            try:
                out = await agent_function.run("http://127.0.0.1:9/v1", row["prompt"], {}, metadata)
            except Exception as e:  # an InfraAbort or setup error: recorded, not scored
                return {"instance_id": metadata["instance_id"], "error": f"{type(e).__name__}: {e}"}
        return {
            "instance_id": metadata["instance_id"],
            **{k: out.get(k) for k in ("reward", "exit_status", "eval_report", "trial_dir")},
        }

    return await asyncio.gather(*(one(r) for r in rows))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
