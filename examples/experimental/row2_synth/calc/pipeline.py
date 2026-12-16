"""The Calc synthesis pipeline: sample coverage cells, build task packages, then qualify each on fresh desktops.

    # from the miles root, with the AgentENV endpoint and key set as for cua_eval/osworld/template.py
    python -m examples.experimental.row2_synth.calc.pipeline generate --out /tmp/calc-batch --count 5 --seed 0
    python -m examples.experimental.row2_synth.calc.pipeline qualify --batch /tmp/calc-batch --workers 6

``generate`` needs no sandbox. ``qualify`` resolves each envelope's ``package_ref`` and ``lineage_ref`` (refusing
one whose digest changed, or a package generated at another code revision), runs the shared gate on the template
the lineage recorded, and writes ``qualification/<task_id>/`` and ``report.json``.
"""

import argparse
import datetime
import json
import logging
import random
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from examples.experimental.cua_eval.osworld.template import template_alias
from examples.experimental.row2_synth.calc.generate import GROUPS, Discard, build_task, sample_cell
from examples.experimental.row2_synth.calc.task import WORKBOOK_ASSET
from examples.experimental.row2_synth.shared.envelope import digest_file, read_batch, resolve, write_batch_entry
from examples.experimental.row2_synth.shared.qualify import qualify

CATEGORY = "calc"
MAX_DRAWS = 20
_SCRIPTS = Path(__file__).parent / "package"


def generate(out: Path, count: int, seed: int, groups: tuple[str, ...]) -> dict:
    out.mkdir(parents=True, exist_ok=False)
    rng = random.Random(seed)
    made, discarded = [], []
    for i in range(count):
        group = groups[i % len(groups)]
        for _ in range(MAX_DRAWS):
            cell, task_seed = sample_cell(rng, group), rng.randrange(2**31)
            task_id = f"calc-{group}-{task_seed:08x}"
            try:
                task, workbook = build_task(task_id, cell, task_seed)
            except Discard as e:
                discarded.append({"group": group, "seed": task_seed, "reason": str(e)})
                continue
            made.append(_write_package(out, task, workbook, batch_seed=seed))
            break
        else:
            raise RuntimeError(f"no sound {group} task in {MAX_DRAWS} draws")
    summary = {"generated": len(made), "discarded": discarded, "task_ids": made}
    (out / "generate.json").write_text(json.dumps(summary, indent=1))
    return summary


def qualify_batch(
    batch: Path, template: str | None, workers: int, parallel_tasks: int, any_revision: bool = False
) -> dict:
    """Qualify every envelope's package on the template its lineage recorded, unless ``template`` overrides it."""
    revision = _revision()
    plan = []
    for env in read_batch(batch):
        lineage = json.loads(resolve(batch, env.lineage_ref).read_text())
        if lineage["code_revision"] != revision and not any_revision:
            raise RuntimeError(
                f"{env.task_id} was generated at {lineage['code_revision']}, this checkout is {revision}"
            )
        plan.append((env.task_id, resolve(batch, env.package_ref), template or lineage["template"]))

    def one(item):
        task_id, package, task_template = item
        return task_id, qualify(package, batch / "qualification" / task_id, template=task_template, workers=workers)

    with ThreadPoolExecutor(parallel_tasks) as pool:
        results = dict(pool.map(one, plan))
    report = {
        "code_revision": revision,
        "templates": sorted({r["template"] for r in results.values()}),
        "tasks": len(results),
        "admitted": sorted(t for t, r in results.items() if r["admitted"]),
        "held": {
            t: [f"{c['check']}: {c['verdict']} (expected {c['expect']})" for c in r["checks"] if not c["ok"]]
            + ([] if r["resets_agree"] else ["resets disagree"])
            for t, r in results.items()
            if not r["admitted"]
        },
        "checks": {t: {c["check"]: c["verdict"] for c in r["checks"]} for t, r in results.items()},
    }
    (batch / "report.json").write_text(json.dumps(report, indent=1))
    return report


def _write_package(out: Path, task: dict, workbook: bytes, batch_seed: int) -> str:
    package = out / "packages" / task["task_id"]
    package.mkdir(parents=True)
    (package / WORKBOOK_ASSET).write_bytes(workbook)
    (package / "task.json").write_text(json.dumps(task, indent=1))
    for script in sorted(_SCRIPTS.glob("*.py")):
        shutil.copy(script, package / script.name)
    lineage = {
        "task_id": task["task_id"],
        "parents": [],
        "generator": "examples/experimental/row2_synth/calc/generate.py",
        "code_revision": _revision(),
        "batch_seed": batch_seed,
        "task_seed": task["seed"],
        "coverage_cell": task["cell"],
        "assets": {WORKBOOK_ASSET: digest_file(package / WORKBOOK_ASSET)},
        "template": template_alias(),
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    fields = {
        "task_id": task["task_id"],
        "category": CATEGORY,
        "group": task["group"],
        "instruction": task["instruction"],
    }
    write_batch_entry(out, fields, package, lineage)
    return task["task_id"]


def _revision() -> str:
    """The checkout's commit, marked dirty when anything under row2_synth differs from it."""
    here = Path(__file__).parents[1]
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--", "."], cwd=here, capture_output=True, text=True
    ).stdout
    return rev + ("+dirty" if dirty.strip() else "")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--count", type=int, default=5)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--groups", default=",".join(GROUPS))
    q = sub.add_parser("qualify")
    q.add_argument("--batch", type=Path, required=True)
    q.add_argument("--template", default=None, help="desktop template alias (default: each task's lineage)")
    q.add_argument("--any-revision", action="store_true", help="qualify packages generated at another revision")
    q.add_argument("--workers", type=int, default=6, help="sandboxes per task at once")
    q.add_argument("--parallel-tasks", type=int, default=2)
    args = parser.parse_args()
    if args.cmd == "generate":
        groups = tuple(args.groups.split(","))
        if unknown := set(groups) - set(GROUPS):
            parser.error(f"unknown groups {sorted(unknown)}")
        print(json.dumps(generate(args.out, args.count, args.seed, groups), indent=1))
    else:
        report = qualify_batch(args.batch, args.template, args.workers, args.parallel_tasks, args.any_revision)
        print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
