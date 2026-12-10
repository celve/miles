"""Tier-1 Pillar 1 RL pools as one catalog of runtime task records, converted by rule with no model calls.

A runtime record is what an RL run needs to start, run and score one task: the sandbox `template`, the agent's
`instruction`, an optional `reset`, the substrate-native `verify` payload, and `split` by `family` (an app or site,
so a held-out family is held out on every source). Synthesis-only fields (oracle, probes, near misses,
requirements, provenance) stay in the synthesis pool. Each source is one converter:

| source | input | template | verify |
| --- | --- | --- | --- |
| `scalecua` | HF `extreme1228/ScaleCUA` (`osworld/rl_tasks`) | `scalecua-desktop-home-d6345b87a8` | `osworld-evaluator` |
| `hybridcua` | extracted HybridCUA-8K RL bundles | `cuagym-desktop` | `python-reward` |
| `webharbor` | HF `ChilleD/WebHarbor-Tasks` (`tasks/`), LLM-judged tasks left out | the site's Docker image | `webharbor-upstream` |
| `mobilegym` | the MobileGym recipe's `tasks/train.jsonl` | the MobileGym recipe's template | `mobilegym-judge` |
| `cua_synth` | admitted `TaskRecord` JSONL from pilot runs | per substrate, as above | the record's verifier |

    python -m examples.experimental.cua_synth.runtime_catalog --out catalog/ \\
        --scalecua-data <ScaleCUA snapshot> --hybridcua-bundles <rlvr dir> --webharbor-tasks <WebHarbor-Tasks/tasks> \\
        --desktop-splits desktop.json --harbor-splits harbor_worlds.json --browser-page-splits browser_page.json \\
        --pilot round1/desktop/admitted.jsonl ...

It writes `<source>.jsonl` per source, `catalog.jsonl` with every record, `skipped.jsonl` with each task left out and
why, and `summary.json` with counts by source, split, family and template.
"""

import argparse
import base64
import json
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import tomllib
from examples.experimental.browser_page.recipes.mobilegym import mobilegym_template
from examples.experimental.cua_synth.adapters.desktop import FAMILY, SOURCES, SUPPORTED_STEPS
from examples.experimental.cua_synth.adapters.harbor_worlds_index import llm_calls
from examples.experimental.cua_synth.record import TaskRecord
from examples.experimental.cua_synth.splits import SplitFile
from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = 1
SOURCE_NAMES = ("scalecua", "hybridcua", "webharbor", "mobilegym", "cua_synth")
MOBILEGYM_TASKS = mobilegym_template.HERE / "tasks" / "train.jsonl"
MOBILEGYM_INSTRUCTIONS = Path(__file__).with_name("adapters") / "browser_page_tasks.jsonl"
_HYBRIDCUA_NOT_FILES = ("config.json", "reward.py", "task.json")


class RuntimeTaskRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = SCHEMA_VERSION
    id: str = Field(min_length=1)
    template: str = Field(min_length=1)
    instruction: str = Field(min_length=1)
    reset: dict[str, Any] | None = None
    verify: dict[str, Any]
    split: Literal["train", "held_out"]
    family: str = Field(min_length=1)
    tools: list[dict[str, Any]] = Field(default_factory=list)


@dataclass(frozen=True)
class Skip:
    source: str
    task: str
    reason: str


Item = RuntimeTaskRecord | Skip


def _split(splits: SplitFile, family: str) -> str:
    if family not in splits.families:
        raise KeyError(f"family {family!r} has no split in the split file")
    return splits.families[family]


def _replayable(config: list) -> bool:
    return all(isinstance(s, dict) and s.get("type") in SUPPORTED_STEPS for s in config)


def scalecua(data: Path, splits: SplitFile) -> Iterator[Item]:
    """ScaleCUA's OSWorld-style RL tasks the desktop replayer can reset, in the app domains its template serves."""
    source = SOURCES["scalecua"]
    for path in sorted((Path(data) / "osworld/rl_tasks").glob("*/*.json")):
        domain, task_id = path.parent.name, path.stem
        if domain not in source.domains:
            yield Skip("scalecua", task_id, f"domain {domain} is not on {source.template}")
            continue
        task = json.loads(path.read_text())
        config = task.get("config") or []
        if not _replayable(config):
            yield Skip("scalecua", task_id, "a setup step the desktop replayer does not run")
            continue
        yield RuntimeTaskRecord(
            id=f"scalecua:{task_id}",
            template=source.template,
            instruction=task["instruction"],
            reset={"config": config},
            verify={"lang": "osworld-evaluator", "source": json.dumps(task["evaluator"])},
            split=_split(splits, FAMILY[domain]),
            family=FAMILY[domain],
        )


def hybridcua(bundles: Path, splits: SplitFile) -> Iterator[Item]:
    """HybridCUA-8K bundles the desktop replayer can reset, leaving out those their authors marked reject or poor fit."""
    source = SOURCES["hybridcua"]
    for bundle in sorted(d for d in Path(bundles).iterdir() if (d / "config.json").exists()):
        cfg = json.loads((bundle / "config.json").read_text())
        app = cfg.get("app_type")
        if app not in source.domains:
            yield Skip("hybridcua", bundle.name, f"app_type {app} is not on {source.template}")
            continue
        if cfg.get("reject") or cfg.get("train_poor_fit"):
            yield Skip("hybridcua", bundle.name, "marked reject or train_poor_fit upstream")
            continue
        if not _replayable(cfg.get("config") or []):
            yield Skip("hybridcua", bundle.name, "a setup step the desktop replayer does not run")
            continue
        files = {
            f.name: base64.b64encode(f.read_bytes()).decode()
            for f in sorted(bundle.iterdir())
            if f.is_file() and f.name not in _HYBRIDCUA_NOT_FILES
        }
        yield RuntimeTaskRecord(
            id=f"hybridcua:{bundle.name}",
            template=source.template,
            instruction=cfg["instruction"],
            reset={"config": cfg["config"], "files": files},
            verify={"lang": "python-reward", "source": (bundle / "reward.py").read_text()},
            split=_split(splits, FAMILY[app]),
            family=FAMILY[app],
        )


def webharbor(tasks_dir: Path, splits: SplitFile, *, revision: str | None = None) -> Iterator[Item]:
    """WebHarbor tasks whose verifier is a state check, as Harbor task dirs on the site's own image.

    The verify module stays upstream's; it runs under the task's `tests/` harness (test.sh, verify_lib), which is
    the same file set across a site's tasks and is named by its dataset path rather than copied into every record.
    """
    for task_dir in sorted(p for p in Path(tasks_dir).iterdir() if (p / "task.toml").is_file()):
        config = tomllib.loads((task_dir / "task.toml").read_text())
        if config.get("metadata", {}).get("benchmark") != "webharbor":
            yield Skip("webharbor", task_dir.name, "not a WebHarbor task")
            continue
        env = config["environment"]["env"]
        module = env["WH_VERIFY_MODULE"]
        if llm := llm_calls(task_dir / "tests", module):
            yield Skip("webharbor", task_dir.name, f"verifier calls an LLM ({', '.join(sorted(llm))})")
            continue
        family = f"webharbor.{config['metadata']['website']}"
        yield RuntimeTaskRecord(
            id=f"webharbor:{task_dir.name}",
            template=config["environment"]["docker_image"],
            instruction=(task_dir / "instruction.md").read_text().strip(),
            verify={
                "lang": "webharbor-upstream",
                "source": (task_dir / "tests" / f"{module}.py").read_text(),
                "module": module,
                "harness": {
                    "dataset": "ChilleD/WebHarbor-Tasks",
                    "revision": revision,
                    "tests_dir": f"tasks/{task_dir.name}/tests",
                },
                "env": {"WH_TASK_QUES": env["WH_TASK_QUES"]},
            },
            split=_split(splits, family),
            family=family,
        )


def mobilegym(splits: SplitFile, *, tasks: Path = MOBILEGYM_TASKS, template: str | None = None) -> Iterator[Item]:
    """MobileGym's train-split templates at the recipe's seeds; its 256 benchmark test templates stay out.

    MobileGym renders a task's instruction at reset from its seed, so the record's `instruction` is the template's
    example rendering from the committed catalog, and the agent is told the one `/task/reset` returns.
    """
    template = template or mobilegym_template.alias()
    examples = {}
    for line in MOBILEGYM_INSTRUCTIONS.read_text().splitlines():
        row = json.loads(line)
        examples[row["task_id"]] = row["instruction"]
    for line in Path(tasks).read_text().splitlines():
        row = json.loads(line)
        if row["task_id"] not in examples:
            yield Skip("mobilegym", row["task_id"], "no example instruction in browser_page_tasks.jsonl")
            continue
        yield RuntimeTaskRecord(
            id=f"mobilegym:{row['task_id']}",
            template=template,
            instruction=examples[row["task_id"]],
            reset={"task_id": row["task_id"], "task_seed": row["task_seed"]},
            verify={"lang": "mobilegym-judge", "source": json.dumps({"task_id": row["task_id"]})},
            split=_split(splits, row["suite"]),
            family=row["suite"],
        )


def _pilot_template(record: TaskRecord, *, mobilegym: str) -> tuple[str, list[dict]]:
    """The template and declared MCP tools of an admitted synthesis record."""
    if record.substrate == "desktop":
        return SOURCES[record.world_id.partition("-")[0]].template, []
    if record.substrate == "browser_page":
        return mobilegym, []
    if record.substrate == "harbor_worlds":
        task = tomllib.loads(record.native["files"]["task.toml"])
        env = task["environment"]
        if record.native["kind"] == "webharbor":
            return env["docker_image"], []
        # Harbor builds a WildAWM template from the world's environment dir, which its world archive's hash names.
        return f"wildawm-world:{task['metadata']['world_blob_sha256'][:16]}", env.get("mcp_servers", [])
    raise ValueError(f"{record.id}: no runtime template for substrate {record.substrate!r}")


def cua_synth(paths: Iterable[Path], *, template: str | None = None) -> Iterator[Item]:
    """Admitted synthesis records, first occurrence of each id kept; a repeat that differs is refused."""
    mobilegym = template or mobilegym_template.alias()
    seen: dict[str, RuntimeTaskRecord] = {}
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            record = TaskRecord.model_validate_json(line)
            if record.gate is not None and record.gate.status != "admitted":
                yield Skip("cua_synth", record.id, f"gate status {record.gate.status}")
                continue
            tmpl, tools = _pilot_template(record, mobilegym=mobilegym)
            out = RuntimeTaskRecord(
                id=f"cua_synth:{record.id}",
                template=tmpl,
                instruction=record.instruction,
                reset=record.reset or None,
                verify=record.verifier.model_dump(),
                split=record.split,
                family=record.world_family,
                tools=tools,
            )
            if out.id in seen:
                if seen[out.id] != out:
                    raise ValueError(f"{out.id} appears twice with different content")
                yield Skip("cua_synth", record.id, f"duplicate id, kept the first ({path})")
                continue
            seen[out.id] = out
            yield out


def check_catalog(records: list[RuntimeTaskRecord]) -> None:
    """Ids are unique and every family has one split across all sources."""
    ids = Counter(r.id for r in records)
    if dupes := [i for i, n in ids.items() if n > 1]:
        raise ValueError(f"duplicate ids: {dupes[:5]}")
    split_of: dict[str, str] = {}
    for r in records:
        if split_of.setdefault(r.family, r.split) != r.split:
            raise ValueError(f"family {r.family!r} is both {split_of[r.family]} and {r.split} ({r.id})")


def _counts(records: list[RuntimeTaskRecord]) -> dict:
    split_of = {r.family: r.split for r in records}
    return {
        "records": len(records),
        "split": dict(Counter(r.split for r in records)),
        "families": dict(Counter(split_of.values())),
        "with_tools": sum(bool(r.tools) for r in records),
        "template": dict(Counter(r.template for r in records).most_common()),
        "verify_lang": dict(Counter(r.verify.get("lang") for r in records).most_common()),
        "family": {f: dict(Counter(r.split for r in records if r.family == f)) for f in sorted(split_of)},
    }


def summarize(records: list[RuntimeTaskRecord], skips: list[Skip]) -> dict:
    sources = {}
    for source in dict.fromkeys([r.id.partition(":")[0] for r in records] + [s.source for s in skips]):
        sources[source] = _counts([r for r in records if r.id.partition(":")[0] == source])
        sources[source]["skipped"] = dict(Counter(s.reason.split(" (")[0] for s in skips if s.source == source))
    return {"schema_version": SCHEMA_VERSION, **_counts(records), "sources": sources}


def write(out: Path, results: dict[str, list[Item]]) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    records: list[RuntimeTaskRecord] = []
    skips: list[Skip] = []
    for source, items in results.items():
        mine = [i for i in items if isinstance(i, RuntimeTaskRecord)]
        skips += [i for i in items if isinstance(i, Skip)]
        (out / f"{source}.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in mine))
        records += mine
    check_catalog(records)
    (out / "catalog.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in records))
    (out / "skipped.jsonl").write_text("".join(json.dumps(s.__dict__) + "\n" for s in skips))
    summary = summarize(records, skips)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return summary


def _load_splits(path: Path | None, flag: str) -> SplitFile:
    if path is None:
        raise SystemExit(f"{flag} is required for this source")
    return SplitFile.model_validate_json(Path(path).read_text())


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scalecua-data", type=Path)
    p.add_argument("--hybridcua-bundles", type=Path)
    p.add_argument("--webharbor-tasks", type=Path, help="the tasks/ dir of a ChilleD/WebHarbor-Tasks checkout")
    p.add_argument("--webharbor-revision", help="that checkout's commit, recorded in each verify harness")
    p.add_argument("--mobilegym", action="store_true", help="convert the MobileGym recipe's train tasks")
    p.add_argument("--pilot", type=Path, nargs="*", default=[], help="admitted cua_synth TaskRecord JSONL files")
    p.add_argument("--desktop-splits", type=Path)
    p.add_argument("--harbor-splits", type=Path)
    p.add_argument("--browser-page-splits", type=Path)
    p.add_argument("--mobilegym-template", help="override the alias computed from the recipe")
    args = p.parse_args(argv)
    jobs: dict[str, Callable[[], Iterable[Item]]] = {}
    if args.scalecua_data:
        jobs["scalecua"] = lambda: scalecua(args.scalecua_data, _load_splits(args.desktop_splits, "--desktop-splits"))
    if args.hybridcua_bundles:
        jobs["hybridcua"] = lambda: hybridcua(
            args.hybridcua_bundles, _load_splits(args.desktop_splits, "--desktop-splits")
        )
    if args.webharbor_tasks:
        jobs["webharbor"] = lambda: webharbor(
            args.webharbor_tasks, _load_splits(args.harbor_splits, "--harbor-splits"), revision=args.webharbor_revision
        )
    if args.mobilegym:
        jobs["mobilegym"] = lambda: mobilegym(
            _load_splits(args.browser_page_splits, "--browser-page-splits"), template=args.mobilegym_template
        )
    if args.pilot:
        jobs["cua_synth"] = lambda: cua_synth(args.pilot, template=args.mobilegym_template)
    if not jobs:
        raise SystemExit("name at least one source")
    summary = write(args.out, {name: list(job()) for name, job in jobs.items()})
    print(json.dumps({k: summary[k] for k in ("records", "split", "template")}, indent=2))
    return summary


if __name__ == "__main__":
    main()
