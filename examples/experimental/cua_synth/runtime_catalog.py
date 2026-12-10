"""Tier-1 Pillar 1 RL pools as one catalog of runtime task records, converted by rule with no model calls.

A runtime record is what an RL run needs to start, run and score one task: the sandbox `template`, the agent's
`instruction`, an optional `reset`, the substrate-native `verify` payload, and `split` by `family` (an app or site).
Synthesis-only fields (oracle, probes, near misses, requirements, provenance) stay in the synthesis pool.

| source | input | template | verify |
| --- | --- | --- | --- |
| `scalecua` | HF `extreme1228/ScaleCUA` `osworld/rl_tasks` | `scalecua-desktop-home-d6345b87a8` | `osworld-evaluator` |
| `scienceboard` | HF `extreme1228/ScaleCUA` `scienceboard/rl_tasks` | ScaleCUA's ScienceBoard KVM disk | `scienceboard-evaluator` |
| `hybridcua` | extracted HybridCUA-8K RL bundles | `cuagym-desktop` | `python-reward` |
| `webharbor` | HF `ChilleD/WebHarbor-Tasks` `tasks/`, LLM-judged tasks left out | the site's Docker image | `webharbor-upstream` |
| `mobilegym` | the MobileGym recipe's `tasks/train.jsonl` | the MobileGym recipe's template | `mobilegym-judge` |
| `cua_synth` | admitted `TaskRecord` JSONL from pilot runs | per substrate, as above | the record's verifier |

A Harbor task (WebHarbor, and the pilot's Harbor worlds) is materialized from its upstream task dir, which `reset`
names by dataset, revision and path, prepared by `examples/experimental/harbor/prepare_web_tasks.py` and run with
`reset.env_kwargs`; a pilot record's own files and dropped files overlay it, its tests in `verify`.

A held-out family is held out everywhere: a train task that uses a held-out app or site (a MobileGym app, a WebHarbor
site a WildAWM task visits, a desktop app another domain's task opens) is left out of the catalog.

    python -m examples.experimental.cua_synth.runtime_catalog --out catalog/ \\
        --scalecua-data <ScaleCUA snapshot> --hybridcua-bundles <rlvr dir> --webharbor-tasks <WebHarbor-Tasks/tasks> \\
        --mobilegym --pilot round1/browser_page/admitted.jsonl=mobilegym-<digest> ... --splits desktop.json ...

It writes `<source>.jsonl` per source, `catalog.jsonl` with every record, `skipped.jsonl` with each task left out and
why, and `summary.json` with counts by source, split, family and template.
"""

import argparse
import base64
import binascii
import dataclasses
import json
import re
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
MOBILEGYM_TASKS = mobilegym_template.HERE / "tasks"
MOBILEGYM_PROMPTS = Path(__file__).with_name("adapters") / "mobilegym_train_prompts.jsonl"
SCIENCEBOARD_TEMPLATE = "kvm-disk:extreme1228/ScaleCUA-ScienceBoard-VM/Ubuntu2_scienceboard.qcow2"
WEBHARBOR_DATASET = "ChilleD/WebHarbor-Tasks"
WILDAWM_DATASET = "ChilleD/WildAWM"
# Harbor's environment kwargs per kind, as examples/experimental/harbor/README.md gives them.
HARBOR_ENV_KWARGS = {
    "webharbor": {"run_entrypoint": True, "entrypoint_env": ["WH_SITE", "WH_PORT", "WH_DB_NAME"]},
    "wildawm": {"run_entrypoint": True},
}
_HYBRIDCUA_NOT_FILES = ("config.json", "reward.py", "task.json")
# The apps a desktop task opens: named in its instruction, or launched or given a file in its setup data.
# Verifier code is not read, since its boilerplate names apps it never opens (skip lists of ~/.vscode).
_FILES = {"calc": r"\.(xlsx|xls|ods)\b", "writer": r"\.(docx|odt)\b", "impress": r"\.(pptx|odp)\b"}
_LAUNCH = {
    "calc": r"--calc\b|\bscalc\b",
    "writer": r"--writer\b|\bswriter\b",
    "impress": r"--impress\b|\bsimpress\b",
    "vscode": r"\[\s*[\"']code[\"']|\bcode\s+/home/",
    "gimp": r"\[\s*[\"']gimp[\"']|\bgimp\s+/home/",
    "thunderbird": r"\[\s*[\"']thunderbird[\"']",
    "vlc": r"\[\s*[\"']vlc[\"']|\bvlc\s+/home/",
    "chrome": r"\[\s*[\"']google-chrome[\"']",
}
_NAMED = {
    "calc": r"libreoffice[ _]calc",
    "writer": r"libreoffice[ _]writer",
    "impress": r"libreoffice[ _]impress",
    "vscode": r"vs[ _]?code\b|visual studio code",
    "gimp": r"\bgimp\b",
    "thunderbird": r"\bthunderbird\b",
    "vlc": r"\bvlc\b",
    "chrome": r"\bchrome\b",
}
INSTRUCTION_APPS = {
    a: re.compile("|".join(filter(None, (_NAMED[a], _FILES.get(a), _LAUNCH[a]))), re.I) for a in _NAMED
}
SETUP_APPS = {a: re.compile("|".join(filter(None, (_FILES.get(a), _LAUNCH[a]))), re.I) for a in _LAUNCH}
_WILDAWM_WEB = (re.compile(r"\bweb:(\w+)"), re.compile(r"\.web\(\s*['\"](\w+)['\"]"))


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
class Converted:
    """A record and the families of every app or site the task uses, its own included."""

    record: RuntimeTaskRecord
    uses: frozenset[str]


@dataclass(frozen=True)
class Skip:
    source: str
    task: str
    reason: str


Item = Converted | Skip


Splits = dict[str, Literal["train", "held_out"]]  # family -> split, merged from every split file


def load_splits(paths: Iterable[Path]) -> Splits:
    """The split policy: every family of every split file, refusing a family two files split differently."""
    merged: Splits = {}
    for path in paths:
        for family, split in SplitFile.model_validate_json(Path(path).read_text()).families.items():
            if merged.setdefault(family, split) != split:
                raise ValueError(f"family {family!r} is {merged[family]} in one split file and {split} in {path}")
    return merged


def _split(splits: Splits, family: str) -> str:
    if family not in splits:
        raise KeyError(f"family {family!r} has no split in the split files")
    return splits[family]


def _replayable(config: list) -> bool:
    return all(isinstance(s, dict) and s.get("type") in SUPPORTED_STEPS for s in config)


def desktop_uses(family: str, instruction: str, *setup: str) -> frozenset[str]:
    apps = {a for a, pattern in INSTRUCTION_APPS.items() if pattern.search(instruction)}
    apps |= {a for a, pattern in SETUP_APPS.items() if any(pattern.search(t) for t in setup)}
    return frozenset({family} | apps)


def _text_files(files: dict[str, str]) -> list[str]:
    out = []
    for b64 in files.values():
        try:
            out.append(base64.b64decode(b64).decode())
        except (binascii.Error, UnicodeDecodeError):
            continue
    return out


def scalecua(data: Path, splits: Splits) -> Iterator[Item]:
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
        family, evaluator = FAMILY[domain], json.dumps(task["evaluator"])
        record = RuntimeTaskRecord(
            id=f"scalecua:{task_id}",
            template=source.template,
            instruction=task["instruction"],
            reset={"config": config},
            verify={"lang": "osworld-evaluator", "source": evaluator},
            split=_split(splits, family),
            family=family,
        )
        yield Converted(record, desktop_uses(family, task["instruction"], json.dumps(config), evaluator))


def scienceboard(data: Path, splits: Splits) -> Iterator[Item]:
    """ScaleCUA's ScienceBoard RL tasks, which run only on its KVM disk image: no no-KVM template serves them yet."""
    for path in sorted((Path(data) / "scienceboard/rl_tasks").glob("*/*.json")):
        task = json.loads(path.read_text())
        family = task["type"].lower()
        record = RuntimeTaskRecord(
            id=f"scienceboard:{path.stem}",
            template=SCIENCEBOARD_TEMPLATE,
            instruction=task["instruction"],
            reset={"snapshot": task["snapshot"], "config": task.get("config") or []},
            verify={"lang": "scienceboard-evaluator", "source": json.dumps(task["evaluator"])},
            split=_split(splits, family),
            family=family,
        )
        yield Converted(record, frozenset({family}))


def hybridcua(bundles: Path, splits: Splits) -> Iterator[Item]:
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
        family, reward = FAMILY[app], (bundle / "reward.py").read_text()
        record = RuntimeTaskRecord(
            id=f"hybridcua:{bundle.name}",
            template=source.template,
            instruction=cfg["instruction"],
            reset={"config": cfg["config"], "files": files},
            verify={"lang": "python-reward", "source": reward},
            split=_split(splits, family),
            family=family,
        )
        yield Converted(
            record, desktop_uses(family, cfg["instruction"], json.dumps(cfg["config"]), *_text_files(files))
        )


def harbor_reset(kind: str, dataset: str, revision: str, path: str, **overlay: Any) -> dict[str, Any]:
    """Where a Harbor task's sandbox comes from: its upstream task dir, how it is prepared and booted, and overlays."""
    task = {"dataset": dataset, "revision": revision, "path": path}
    return {"harbor_task": task, "prepare": kind, "env_kwargs": HARBOR_ENV_KWARGS[kind], **overlay}


def webharbor(tasks_dir: Path, splits: Splits, *, revision: str) -> Iterator[Item]:
    """WebHarbor tasks whose verifier is a state check; the verify module runs under the task's own `tests/`."""
    for task_dir in sorted(p for p in Path(tasks_dir).iterdir() if (p / "task.toml").is_file()):
        config = tomllib.loads((task_dir / "task.toml").read_text())
        if config.get("metadata", {}).get("benchmark") != "webharbor":
            yield Skip("webharbor", task_dir.name, "not a WebHarbor task")
            continue
        module = config["environment"]["env"]["WH_VERIFY_MODULE"]
        if llm := llm_calls(task_dir / "tests", module):
            yield Skip("webharbor", task_dir.name, f"verifier calls an LLM ({', '.join(sorted(llm))})")
            continue
        family, path = f"webharbor.{config['metadata']['website']}", f"tasks/{task_dir.name}"
        record = RuntimeTaskRecord(
            id=f"webharbor:{task_dir.name}",
            template=config["environment"]["docker_image"],
            instruction=(task_dir / "instruction.md").read_text().strip(),
            reset=harbor_reset("webharbor", WEBHARBOR_DATASET, revision, path),
            verify={
                "lang": "webharbor-upstream",
                "module": module,
                "source": (task_dir / "tests" / f"{module}.py").read_text(),
                "tests_dir": f"{path}/tests",
            },
            split=_split(splits, family),
            family=family,
        )
        yield Converted(record, frozenset({family}))


def _mobilegym_rows(split: str) -> list[dict]:
    return [json.loads(line) for line in (MOBILEGYM_TASKS / f"{split}.jsonl").read_text().splitlines()]


def load_prompts(path: Path, template: str) -> dict[str, dict]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    if other := sorted({r["template"] for r in rows} - {template}):
        raise ValueError(f"{path} was rendered on {other}, not {template}; rerun mobilegym_prompts")
    return {r["task_id"]: r for r in rows}


def mobilegym(splits: Splits, *, template: str | None = None, prompts: Path = MOBILEGYM_PROMPTS) -> Iterator[Item]:
    """MobileGym's train-split templates at the recipe's seeds, with the prompt each renders at reset on `template`
    (`mobilegym_prompts` records them); its 256 benchmark test templates stay out."""
    template = template or mobilegym_template.alias()
    rendered = load_prompts(prompts, template)
    for row in _mobilegym_rows("train"):
        prompt = rendered.get(row["task_id"])
        if prompt is None or prompt["task_seed"] != row["task_seed"]:
            yield Skip("mobilegym", row["task_id"], f"no prompt rendered at seed {row['task_seed']} on {template}")
            continue
        record = RuntimeTaskRecord(
            id=f"mobilegym:{row['task_id']}",
            template=template,
            instruction=prompt["instruction"],
            reset={"task_id": row["task_id"], "task_seed": row["task_seed"]},
            verify={"lang": "mobilegym-judge", "source": json.dumps({"task_id": row["task_id"]})},
            split=_split(splits, row["suite"]),
            family=row["suite"],
        )
        yield Converted(record, frozenset({row["suite"], *row["apps"]}))


@dataclass(frozen=True)
class PilotContext:
    mobilegym_template: str
    webharbor_revision: str
    wildawm_revision: str
    wildawm_paths: dict[str, str]  # WildAWM task id -> its dataset path


def _harbor_overlay(native: dict) -> tuple[dict, dict]:
    """A pilot Harbor record's files and dropped files over its base task: (reset's, verify's).

    Its own solution is left out and the base task's stays dropped, so the task dir holds no oracle."""
    files = {k: v for k, v in native["files"].items() if not k.startswith("solution/")}
    drop = list(native["drop"])

    def part(tests: bool) -> dict:
        return {
            "files": {k: v for k, v in files.items() if k.startswith("tests/") == tests},
            "drop": [p for p in drop if p.startswith("tests/") == tests],
        }

    return part(False), part(True)


def pilot_record(record: TaskRecord, ctx: PilotContext) -> Converted:
    """One admitted synthesis record at runtime: what its native task (`to_native`) runs, in the nine fields."""
    native = record.native or {}
    reset, verify, tools = record.reset or None, record.verifier.model_dump(), []
    instruction, uses = record.instruction, {record.world_family}
    if record.substrate == "desktop":
        template = SOURCES[record.world_id.partition("-")[0]].template
        instruction = native["row"]["prompt"]
        data = [record.verifier.source] if record.verifier.lang == "osworld-evaluator" else []
        uses = desktop_uses(record.world_family, instruction, json.dumps(record.reset), *data)
    elif record.substrate == "browser_page":
        template = ctx.mobilegym_template
        if reset and reset.get("task_id") and reset.get("task_seed") is None:
            reset = {**reset, "task_seed": native["task_seed"]}  # the seed to_native derived from the record id
        instruction = native["instruction"]
        apps = native.get("apps") or _mobilegym_apps()[reset["task_id"]]
        uses = {record.world_family, *apps}
    elif record.substrate == "harbor_worlds":
        task = tomllib.loads(native["files"]["task.toml"])
        kind, base = native["kind"], native["base_task"]
        instruction = native["files"]["instruction.md"].strip()
        reset_overlay, verify_overlay = _harbor_overlay(native)
        verify = {**verify, **verify_overlay}
        if kind == "webharbor":
            template = task["environment"]["docker_image"]
            reset = harbor_reset(kind, WEBHARBOR_DATASET, ctx.webharbor_revision, f"tasks/{base}", **reset_overlay)
        else:
            path = ctx.wildawm_paths[base]
            # Harbor builds a WildAWM world's template from the task's environment dir, which holds the world.
            template = f"harbor-env:{WILDAWM_DATASET}@{ctx.wildawm_revision}:{path}/environment"
            reset = harbor_reset(kind, WILDAWM_DATASET, ctx.wildawm_revision, path, **reset_overlay)
            tools = task["environment"].get("mcp_servers", [])
            sites = set(task["metadata"].get("sites", []))
            for pattern in _WILDAWM_WEB:
                sites |= set(pattern.findall(record.instruction)) | set(pattern.findall(record.verifier.source))
            uses |= {f"webharbor.{s}" for s in sites}
    else:
        raise ValueError(f"{record.id}: no runtime mapping for substrate {record.substrate!r}")
    out = RuntimeTaskRecord(
        id=f"cua_synth:{record.id}",
        template=template,
        instruction=instruction,
        reset=reset,
        verify=verify,
        split=record.split,
        family=record.world_family,
        tools=tools,
    )
    return Converted(out, frozenset(uses))


def _mobilegym_apps() -> dict[str, list[str]]:
    return {r["task_id"]: r["apps"] for split in ("train", "test") for r in _mobilegym_rows(split)}


def cua_synth(pools: Iterable[tuple[Path, str]], ctx: PilotContext) -> Iterator[Item]:
    """Admitted synthesis records from (file, MobileGym template its run admitted them on), in priority order: the
    first occurrence of an id is kept, and a repeat that differs other than by its run's template is refused."""
    seen: dict[str, RuntimeTaskRecord] = {}
    for path, template in pools:
        run_ctx = dataclasses.replace(ctx, mobilegym_template=template)
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            record = TaskRecord.model_validate_json(line)
            if record.gate is not None and record.gate.status != "admitted":
                yield Skip("cua_synth", record.id, f"gate status {record.gate.status}")
                continue
            item = pilot_record(record, run_ctx)
            if item.record.id in seen:
                if seen[item.record.id].model_copy(update={"template": item.record.template}) != item.record:
                    raise ValueError(f"{item.record.id} appears twice with different content")
                yield Skip("cua_synth", record.id, f"duplicate id, kept the first ({path})")
                continue
            seen[item.record.id] = item.record
            yield item


def hold_out(items: list[Converted], splits: Splits) -> tuple[list[RuntimeTaskRecord], list[Skip]]:
    """Every record's split is its family's in the split policy, and no train task uses a family the policy holds out,
    whichever sources are converted together."""
    for item in items:
        r = item.record
        if splits.get(r.family) != r.split:
            raise ValueError(
                f"{r.id}: family {r.family!r} is {splits.get(r.family)} in the split files, not {r.split}"
            )
    held = {f for f, s in splits.items() if s == "held_out"}
    kept, skips = [], []
    for item in items:
        r = item.record
        if r.split == "train" and (crossed := sorted(item.uses & held)):
            source, _, task = r.id.partition(":")
            skips.append(Skip(source, task, f"train task uses held-out {', '.join(crossed)}"))
        else:
            kept.append(r)
    ids = Counter(r.id for r in kept)
    if dupes := [i for i, n in ids.items() if n > 1]:
        raise ValueError(f"duplicate ids: {dupes[:5]}")
    return kept, skips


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


def write(out: Path, results: dict[str, list[Item]], splits: Splits) -> dict:
    items = [i for source in results.values() for i in source if isinstance(i, Converted)]
    skips = [i for source in results.values() for i in source if isinstance(i, Skip)]
    records, crossed = hold_out(items, splits)
    skips += crossed
    out.mkdir(parents=True, exist_ok=True)
    for source in results:
        mine = [r for r in records if r.id.partition(":")[0] == source]
        (out / f"{source}.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in mine))
    (out / "catalog.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in records))
    (out / "skipped.jsonl").write_text("".join(json.dumps(s.__dict__) + "\n" for s in skips))
    summary = summarize(records, skips)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return summary


def _pilot_arg(value: str) -> tuple[Path, str | None]:
    path, _, template = value.partition("=")
    return Path(path), template or None


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scalecua-data", type=Path, help="HF extreme1228/ScaleCUA snapshot (osworld/rl_tasks)")
    p.add_argument("--scienceboard-data", type=Path, help="HF extreme1228/ScaleCUA snapshot (scienceboard/rl_tasks)")
    p.add_argument("--hybridcua-bundles", type=Path)
    p.add_argument("--webharbor-tasks", type=Path, help="the tasks/ dir of a ChilleD/WebHarbor-Tasks checkout")
    p.add_argument("--webharbor-revision", help="ChilleD/WebHarbor-Tasks commit of those tasks and the pilot's")
    p.add_argument("--wildawm-revision", help="ChilleD/WildAWM commit of the pilot's WildAWM base tasks")
    p.add_argument("--wildawm-paths", type=Path, help="JSON of WildAWM task id -> dataset path")
    p.add_argument("--mobilegym", action="store_true", help="convert the MobileGym recipe's train tasks")
    p.add_argument("--mobilegym-prompts", type=Path, default=MOBILEGYM_PROMPTS)
    p.add_argument("--mobilegym-template", help="override the alias computed from the recipe")
    p.add_argument(
        "--pilot",
        type=_pilot_arg,
        nargs="*",
        default=[],
        help="admitted cua_synth TaskRecord JSONL, as <file>[=<MobileGym template its run admitted on>]",
    )
    p.add_argument(
        "--splits", type=Path, nargs="+", required=True, help="every pool's split file: the one held-out policy"
    )
    args = p.parse_args(argv)
    template = args.mobilegym_template or mobilegym_template.alias()
    splits = load_splits(args.splits)
    jobs: dict[str, Callable[[], Iterable[Item]]] = {}
    if args.scalecua_data:
        jobs["scalecua"] = lambda: scalecua(args.scalecua_data, splits)
    if args.scienceboard_data:
        jobs["scienceboard"] = lambda: scienceboard(args.scienceboard_data, splits)
    if args.hybridcua_bundles:
        jobs["hybridcua"] = lambda: hybridcua(args.hybridcua_bundles, splits)
    if (args.webharbor_tasks or args.pilot) and not args.webharbor_revision:
        raise SystemExit("--webharbor-revision is required with --webharbor-tasks or --pilot")
    if args.webharbor_tasks:
        jobs["webharbor"] = lambda: webharbor(args.webharbor_tasks, splits, revision=args.webharbor_revision)
    if args.mobilegym:
        jobs["mobilegym"] = lambda: mobilegym(splits, template=template, prompts=args.mobilegym_prompts)
    if args.pilot:
        if not (args.wildawm_revision and args.wildawm_paths):
            raise SystemExit("--wildawm-revision and --wildawm-paths are required with --pilot")
        ctx = PilotContext(
            mobilegym_template=template,
            webharbor_revision=args.webharbor_revision,
            wildawm_revision=args.wildawm_revision,
            wildawm_paths=json.loads(args.wildawm_paths.read_text()),
        )
        jobs["cua_synth"] = lambda: cua_synth([(path, t or template) for path, t in args.pilot], ctx)
    if not jobs:
        raise SystemExit("name at least one source")
    summary = write(args.out, {name: list(job()) for name, job in jobs.items()}, splits)
    print(json.dumps({k: summary[k] for k in ("records", "split", "template")}, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    main()
