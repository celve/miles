"""Load the Tier-1 `RuntimeTaskRecord` catalog and turn each record into what its family's X11 sandbox runs.

The catalog (`cua_synth/runtime_catalog.py`, one JSONL per source) keeps nine fields per task. This module reads it
back, filters it, and rebuilds per family what the record leaves implicit:

| kind | templates | `materialize` gives | verify |
| --- | --- | --- | --- |
| `desktop` | `scalecua-desktop-home-d6345b87a8`, `cuagym-desktop` | `DesktopTask`: the guest reset files, the X11 display link and 1920x1080, and LIN-3778's Harbor task dir | `osworld-evaluator`, `python-reward` |
| `webharbor` | `wildawm/webharbor:<site>-v1` | `WebHarborTask`: the prepared Harbor task dir (instruction, `tests/`, site image) | `webharbor-upstream` |
| `mobilegym` | `mobilegym-<digest>` | `MobileGymTask`: the recipe's task row at the record's seed, for `/task/reset` | `mobilegym-judge` |
| `cua_synth` (v2) | a content-named desktop template, or the pinned `mobilegym-x11-<digest>` | as its family's, from a native `apps` + `patches` reset on MobileGym; desktop verifiers untrusted | `python-reward`, `mobilegym-assert` |

No task dir it writes or returns holds a reference solution.

A `cua_synth` row is a v2 one only with `verify.reward = "success"`; v1 pilot rows are refused. `materialize` builds any
row (S4 runs pending ones), but `load_records` leaves `cua_synth` out: training imports v2 rows only through
`load_cua_synth`, which needs the S6 export manifest beside each file (`cua_synth/v2/export_manifest.py`).

    python -m examples.experimental.pillar1.records --webharbor-tasks <WebHarbor-Tasks checkout>/tasks \\
        --webharbor-revision <its commit> --out <dir> catalog/scalecua.jsonl.gz catalog/hybridcua.jsonl.gz ...
"""

import argparse
import base64
import gzip
import json
import os
import shutil
import tempfile
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Literal

import tomllib
from examples.experimental.browser_page.recipes.mobilegym import mobilegym_adapter, mobilegym_synth, mobilegym_template
from examples.experimental.cua_synth.adapters.desktop import GUEST_DIR, SOURCES, guest_files
from examples.experimental.cua_synth.adapters.desktop_harbor import SCREEN, harbor_task
from examples.experimental.cua_synth.record import Provenance, Script, TaskRecord
from examples.experimental.cua_synth.runtime_catalog import SCHEMA_VERSION, WEBHARBOR_DATASET, RuntimeTaskRecord
from examples.experimental.cua_synth.v2 import export_manifest
from examples.experimental.harbor.prepare_web_tasks import prepare_task
from examples.experimental.pillar1.x11_chrome import templates

Kind = Literal["desktop", "webharbor", "mobilegym"]
SPLITS = ("train", "held_out")
# The upstream sources Pillar 1 runs; the cua_synth pilot (generated verifiers) and ScienceBoard (KVM-only) are not.
SOURCE_KINDS: dict[str, "Kind"] = {
    "scalecua": "desktop",
    "hybridcua": "desktop",
    "webharbor": "webharbor",
    "mobilegym": "mobilegym",
}
DESKTOP_SOURCES = {source.template: name for name, source in SOURCES.items()}
WEBHARBOR_IMAGE_PREFIX = "wildawm/webharbor:"
MOBILEGYM_TEMPLATE_PREFIX = "mobilegym-"
VERIFY_LANGS: dict[Kind, frozenset[str]] = {
    "desktop": frozenset({"osworld-evaluator", "python-reward"}),
    "webharbor": frozenset({"webharbor-upstream"}),
    "mobilegym": frozenset({"mobilegym-judge"}),
}
CUA_SYNTH = "cua_synth"
# What marks a v2 row and switches its reward to binary success (design D3); only v2 rows may carry it.
V2_REWARD = "success"
V2_VERIFY_LANGS: dict[Kind, frozenset[str]] = {
    "desktop": frozenset({"python-reward"}),
    "mobilegym": frozenset({"mobilegym-assert"}),
}
V2_MOBILEGYM_RESET = frozenset({"apps", "patches", "difficulty"})
# Desktop templates whose name carries their content digest; `cuagym-desktop` is an alias rebuilt in place (LIN-2125).
V2_DESKTOP_TEMPLATES = frozenset({SOURCES["scalecua"].template})
DISPLAY = ":0"
SCREEN_SIZE = (SCREEN["desktop_width"], SCREEN["desktop_height"])


class RecordError(ValueError):
    """A record this loader cannot turn into a runnable task."""


def source_of(record: RuntimeTaskRecord) -> str:
    return record.id.partition(":")[0]


def kind_of(record: RuntimeTaskRecord) -> Kind:
    """The family of sandbox a record runs in, from its template; its source and `verify.lang` must fit that family."""
    source = source_of(record)
    if source == CUA_SYNTH:
        return _v2_kind(record)
    if "reward" in record.verify:
        raise RecordError(f"{record.id}: only cua_synth v2 rows set verify.reward; upstream rewards stay as they are")
    if source not in SOURCE_KINDS:
        raise RecordError(f"{record.id}: source {source!r} is not one Pillar 1 runs ({sorted(SOURCE_KINDS)})")
    if record.template in DESKTOP_SOURCES:
        kind = "desktop"
    elif record.template.startswith(WEBHARBOR_IMAGE_PREFIX):
        kind = "webharbor"
    elif record.template.startswith(MOBILEGYM_TEMPLATE_PREFIX):
        kind = "mobilegym"
    else:
        raise RecordError(f"{record.id}: no Pillar 1 sandbox runs template {record.template!r}")
    if kind != SOURCE_KINDS[source] or (kind == "desktop" and DESKTOP_SOURCES[record.template] != source):
        raise RecordError(f"{record.id}: a {source} record does not run on template {record.template!r}")
    lang = record.verify.get("lang")
    if lang not in VERIFY_LANGS[kind]:
        raise RecordError(f"{record.id}: a {kind} task is judged by {sorted(VERIFY_LANGS[kind])}, not {lang!r}")
    return kind


@cache
def mobilegym_pin() -> str:
    """The X11 MobileGym template this checkout builds, digest included: the one template a v2 row may name."""
    return templates.mobilegym_x11_template().alias


def _v2_kind(record: RuntimeTaskRecord) -> Kind:
    if record.verify.get("reward") != V2_REWARD:
        raise RecordError(
            f"{record.id}: a cua_synth row without verify.reward = {V2_REWARD!r} is a v1 pilot row, which Pillar 1 "
            "does not run"
        )
    if record.template in DESKTOP_SOURCES:
        if record.template not in V2_DESKTOP_TEMPLATES:
            raise RecordError(
                f"{record.id}: {record.template} names no fixed image; a v2 desktop row is pinned to one of "
                f"{sorted(V2_DESKTOP_TEMPLATES)}"
            )
        kind: Kind = "desktop"
    elif record.template.startswith("mobilegym-x11-"):
        if record.template != mobilegym_pin():
            raise RecordError(
                f"{record.id}: pinned to {record.template}, but this checkout's MobileGym template is "
                f"{mobilegym_pin()}; its admission does not hold for this image"
            )
        kind = "mobilegym"
    else:
        raise RecordError(
            f"{record.id}: a v2 row runs on a desktop template or {mobilegym_pin()}, not {record.template!r}"
        )
    lang = record.verify.get("lang")
    if lang not in V2_VERIFY_LANGS[kind]:
        raise RecordError(f"{record.id}: a v2 {kind} task is judged by {sorted(V2_VERIFY_LANGS[kind])}, not {lang!r}")
    return kind


def _lines(path: Path) -> Iterator[str]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        yield from f


def read_records(paths: Iterable[Path]) -> Iterator[RuntimeTaskRecord]:
    """Every record of every file (JSONL, or gzipped JSONL), validated; an invalid line names its file and line."""
    for path in map(Path, paths):
        for n, line in enumerate(_lines(path), 1):
            if not line.strip():
                continue
            try:
                record = RuntimeTaskRecord.model_validate_json(line)
            except ValueError as e:
                raise RecordError(f"{path}:{n}: not a RuntimeTaskRecord: {e}") from e
            if record.schema_version != SCHEMA_VERSION:
                raise RecordError(f"{path}:{n}: schema_version {record.schema_version}, not {SCHEMA_VERSION}")
            yield record


def load_records(
    paths: Iterable[Path],
    *,
    splits: Iterable[str] = SPLITS,
    sources: Iterable[str] | None = None,
    families: Iterable[str] | None = None,
) -> list[RuntimeTaskRecord]:
    """The records of `paths` in the given splits, sources (default: every one of `SOURCE_KINDS`) and families; rows
    of other sources, `cua_synth` among them (see `load_cua_synth`), are left out.

    Each kept record's kind is checked, so a template or verify kind no sandbox runs fails here, not mid-run."""
    splits = frozenset(splits)
    if unknown := splits - set(SPLITS):
        raise ValueError(f"unknown splits {sorted(unknown)}")
    sources = frozenset(SOURCE_KINDS if sources is None else sources)
    if unknown := sources - set(SOURCE_KINDS):
        raise RecordError(f"Pillar 1 runs only the sources {sorted(SOURCE_KINDS)}, not {sorted(unknown)}")
    families = None if families is None else frozenset(families)
    kept: list[RuntimeTaskRecord] = []
    seen: set[str] = set()
    for record in read_records(paths):
        if record.id in seen:
            raise RecordError(f"{record.id} appears twice")
        seen.add(record.id)
        if source_of(record) not in sources:
            continue
        if record.split not in splits or (families is not None and record.family not in families):
            continue
        kind_of(record)
        kept.append(record)
    return kept


def load_cua_synth(paths: Iterable[Path], *, splits: Iterable[str] = SPLITS) -> list[RuntimeTaskRecord]:
    """Training import of v2 rows: every row of each file must be a `cua_synth` row its S6 export manifest binds with
    the same digest and split and the label `trainable`, and must load as `kind_of` checks it, its pin included."""
    splits = frozenset(splits)
    if unknown := splits - set(SPLITS):
        raise ValueError(f"unknown splits {sorted(unknown)}")
    kept: list[RuntimeTaskRecord] = []
    seen: set[str] = set()
    for path in map(Path, paths):
        try:
            entries = export_manifest.read_manifest(path).by_id()
        except ValueError as e:
            raise RecordError(str(e)) from e
        records = list(read_records([path]))
        if unbound := sorted(set(entries) - {r.id for r in records}):
            raise RecordError(f"{path}: its manifest binds records the file does not hold: {unbound[:5]}")
        for record in records:
            if record.id in seen:
                raise RecordError(f"{record.id} appears twice")
            seen.add(record.id)
            if source_of(record) != CUA_SYNTH:
                raise RecordError(f"{record.id}: a cua_synth export holds only cua_synth rows")
            entry = entries.get(record.id)
            if entry is None:
                raise RecordError(f"{record.id}: not admitted; its manifest does not bind it")
            if entry.digest != export_manifest.record_digest(record):
                raise RecordError(f"{record.id}: the record changed since S6 admitted it (digest mismatch)")
            if entry.split != record.split:
                raise RecordError(f"{record.id}: admitted to {entry.split}, but the record says {record.split}")
            if entry.label != export_manifest.TRAINABLE:
                raise RecordError(f"{record.id}: labelled {entry.label}; only trainable rows are imported")
            kind_of(record)
            if record.split in splits:
                kept.append(record)
    return kept


def prompt_row(record: RuntimeTaskRecord) -> dict[str, Any]:
    """A Miles prompt-data row: the instruction, and the whole record as `metadata` (`metadata["id"]`, `["reset"]`)."""
    return {"prompt": record.instruction, "metadata": record.model_dump(mode="json")}


@dataclass(frozen=True)
class DesktopTask:
    """A ScaleCUA or HybridCUA task on its desktop template, as LIN-3778's desktop adapter resets it.

    Upload `guest_files` under `guest_dir`, then run `reset_command` once (as root or `user`): it replays the setup
    steps on display `:0` and links `/tmp/.X11-unix/X1` to `X0` for computer-1's existing-desktop mode. The screen is
    1920x1080. `harbor` is the same task as LIN-3778's emitted Harbor task dir, without `solution/`."""

    record: RuntimeTaskRecord
    source: str
    guest_files: dict[str, bytes]
    harbor: dict[str, Any]
    guest_dir: str = GUEST_DIR
    display: str = DISPLAY
    screen: tuple[int, int] = SCREEN_SIZE
    # An upstream verifier runs as the desktop adapter runs upstream ones; a generated (v2) one under its guard.
    trusted: bool = True

    @property
    def reset_command(self) -> str:
        return f"sh {self.guest_dir}/reset.sh"

    @property
    def agent_env(self) -> dict[str, str]:
        return self.harbor["agent_env"]

    def harbor_files(self) -> dict[str, bytes]:
        return {rel: base64.b64decode(data) for rel, data in self.harbor["files"].items()}


@dataclass(frozen=True)
class WebHarborTask:
    """A WebHarbor task: its prepared Harbor task dir (instruction, `tests/`, the site image in `task.toml`) and how the
    site container boots (`env_kwargs`). The verify module runs under `task_dir / "tests"`."""

    record: RuntimeTaskRecord
    task_dir: Path
    env_kwargs: dict[str, Any]

    @property
    def image(self) -> str:
        return self.record.template

    @property
    def verify_module(self) -> str:
        return self.record.verify["module"]


@dataclass(frozen=True)
class MobileGymTask:
    """A MobileGym train task: `task` is the recipe's task row at the record's seed, the body of `/task/reset`.

    The record's instruction is MobileGym's prompt at the catalog seed; `/task/reset` answers with the prompt at
    `task["task_seed"]`, which is the one to show when the seed was redrawn. A v2 task is the recipe's synth row,
    `template` is the pin its session must open, and `reward` is `success` (binary) rather than MobileGym's own."""

    record: RuntimeTaskRecord
    task: dict[str, Any]
    template: str | None = None
    reward: Literal["upstream", "success"] = "upstream"


Task = DesktopTask | WebHarborTask | MobileGymTask


@dataclass(frozen=True)
class WebHarborTasks:
    """A `ChilleD/WebHarbor-Tasks` checkout's `tasks/` at `revision`, and where prepared task dirs are written."""

    tasks_dir: Path
    revision: str
    out_dir: Path


def materialize(record: RuntimeTaskRecord, *, webharbor: WebHarborTasks | None = None) -> Task:
    """The one way to build a task from a record: its source, template and verify kind are checked first.

    A WebHarbor record is prepared into `webharbor.out_dir / <task>`, which must not exist yet."""
    kind = kind_of(record)
    if kind == "desktop":
        return _desktop_task(record)
    if kind == "webharbor":
        if webharbor is None:
            raise RecordError(f"{record.id}: a WebHarbor record needs its task checkout (WebHarborTasks)")
        return _webharbor_task(record, webharbor)
    if source_of(record) == CUA_SYNTH:
        return _v2_mobilegym_task(record)
    return _mobilegym_task(record)


def _desktop_task(record: RuntimeTaskRecord) -> DesktopTask:
    source = DESKTOP_SOURCES[record.template]
    upstream = source_of(record) != CUA_SYNTH
    if set(record.reset or {}) - {"config", "files"}:
        raise RecordError(f"{record.id}: a desktop reset holds only config and files, not {sorted(record.reset)}")
    # harbor_task emits from a synthesis record; this one carries no oracle, and solution/ is dropped below.
    synth = TaskRecord(
        id=record.id,
        substrate="desktop",
        world_id=f"{source}-{record.family}",
        world_family=record.family,
        split=record.split,
        instruction=record.instruction,
        reset=record.reset or {},
        verifier=Script(lang=record.verify["lang"], source=record.verify["source"]),
        oracle=Script(lang="bash", source=""),
        provenance=Provenance(strategy="upstream" if upstream else CUA_SYNTH),
    )
    native = harbor_task(synth, source)
    native["files"] = {rel: data for rel, data in native["files"].items() if not rel.startswith("solution/")}
    files = guest_files(synth, source)
    return DesktopTask(record=record, source=source, guest_files=files, harbor=native, trusted=upstream)


def _webharbor_task(record: RuntimeTaskRecord, tasks: WebHarborTasks) -> WebHarborTask:
    """The prepared upstream task dir, checked as LIN-3835's `check_harbor_materialize.py` checks it."""
    reset = record.reset or {}
    upstream = reset.get("harbor_task") or {}
    if reset.get("prepare") != "webharbor" or upstream.get("dataset") != WEBHARBOR_DATASET:
        raise RecordError(f"{record.id}: reset does not name a {WEBHARBOR_DATASET} task: {reset}")
    if upstream.get("revision") != tasks.revision:
        raise RecordError(f"{record.id}: needs {WEBHARBOR_DATASET}@{upstream.get('revision')}, not @{tasks.revision}")
    base = upstream["path"].removeprefix("tasks/")
    task_dir = tasks.out_dir / base
    # Never reused: only a dir this call prepared and checked is returned.
    if os.path.lexists(task_dir):
        raise RecordError(f"{record.id}: {task_dir} exists; materialize WebHarbor records into a fresh out_dir")
    tasks.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tasks.out_dir, prefix=".prepare-") as staging:
        fresh = prepare_task(tasks.tasks_dir / base, Path(staging), kind="webharbor", contract=None)
        shutil.rmtree(fresh / "solution", ignore_errors=True)
        _check_webharbor_dir(record, fresh, base)
        fresh.rename(task_dir)
    return WebHarborTask(record=record, task_dir=task_dir, env_kwargs=dict(reset["env_kwargs"]))


def _check_webharbor_dir(record: RuntimeTaskRecord, task_dir: Path, base: str) -> None:
    toml = tomllib.loads((task_dir / "task.toml").read_text())
    tests = task_dir / record.verify["tests_dir"].removeprefix(f"tasks/{base}/")
    problems = []
    if toml["environment"]["docker_image"] != record.template:
        problems.append(f"image {toml['environment']['docker_image']}")
    if (tests / f"{record.verify['module']}.py").read_text() != record.verify["source"]:
        problems.append(f"verify module {record.verify['module']}")
    if (task_dir / "instruction.md").read_text().strip() != record.instruction:
        problems.append("instruction")
    if os.path.lexists(task_dir / "solution"):
        problems.append("a solution/ dir")
    if problems:
        raise RecordError(f"{record.id}: the prepared task dir {task_dir} differs from the record: {problems}")


@cache
def _mobilegym_rows() -> dict[str, dict]:
    rows = {}
    for split in ("train", "test"):
        for line in (mobilegym_template.HERE / "tasks" / f"{split}.jsonl").read_text().splitlines():
            row = json.loads(line)
            rows[row["task_id"]] = row
    return rows


def _mobilegym_task(record: RuntimeTaskRecord) -> MobileGymTask:
    reset = record.reset or {}
    if set(reset) != {"task_id", "task_seed"}:
        raise RecordError(f"{record.id}: a MobileGym reset is {{task_id, task_seed}}, not {sorted(reset)}")
    if json.loads(record.verify["source"]).get("task_id") != reset["task_id"]:
        raise RecordError(f"{record.id}: the judge names another task than the reset")
    row = _mobilegym_rows().get(reset["task_id"])
    if row is None:
        raise RecordError(f"{record.id}: {reset['task_id']!r} is not a task of the MobileGym recipe")
    task = mobilegym_adapter.task_record({**row, "task_seed": reset["task_seed"]})
    return MobileGymTask(record=record, task=task)


def _v2_mobilegym_task(record: RuntimeTaskRecord) -> MobileGymTask:
    """The recipe's synth row for a native reset, as the v1 adapter's `native_task` built it for the same recipe."""
    reset = record.reset or {}
    if extra := set(reset) - V2_MOBILEGYM_RESET:
        raise RecordError(f"{record.id}: a v2 MobileGym reset holds {sorted(V2_MOBILEGYM_RESET)}, not {sorted(extra)}")
    apps = reset.get("apps")
    if not isinstance(apps, list) or not apps:
        raise RecordError(f"{record.id}: a v2 MobileGym reset names the task's apps")
    try:
        spec = json.loads(record.verify["source"])
    except (KeyError, TypeError, ValueError) as e:
        raise RecordError(f"{record.id}: its mobilegym-assert source is not JSON: {e}") from e
    if not isinstance(spec, dict) or "kind" in spec:
        raise RecordError(f"{record.id}: a mobilegym-assert source is an object of assertions and expected_changes")
    task: dict[str, Any] = {
        "task_id": f"synth.{record.id.partition(':')[2]}",
        "task_seed": None,
        "suite": record.family,
        "task_name": record.id,
        "data_source": CUA_SYNTH,
        "instruction": record.instruction,
        "verifier": {**spec, "kind": "assert"},
        "synth": {"apps": apps, "difficulty": reset.get("difficulty", "L2")},
        "apps": apps,
    }
    if "patches" in reset:
        task["patches"] = reset["patches"]
    try:
        mobilegym_adapter.task_record(task)
        mobilegym_synth.check_scope(task, apps)
    except ValueError as e:
        raise RecordError(f"{record.id}: {e}") from e
    return MobileGymTask(record=record, task=task, template=record.template, reward=V2_REWARD)


def materialize_all(
    records: Iterable[RuntimeTaskRecord], *, webharbor: WebHarborTasks | None = None
) -> tuple[list[Task], list[tuple[str, str]]]:
    """Every record materialized, and `(id, error)` for each that could not be."""
    tasks, errors = [], []
    for record in records:
        try:
            tasks.append(materialize(record, webharbor=webharbor))
        except (RecordError, OSError, KeyError, ValueError) as e:
            errors.append((record.id, f"{type(e).__name__}: {e}"))
    return tasks, errors


def summarize(tasks: list[Task], errors: list[tuple[str, str]]) -> dict[str, Any]:
    counts: dict[str, Counter] = {}
    for task in tasks:
        r = task.record
        counts.setdefault(source_of(r), Counter())[r.split] += 1
    return {
        "materialized": len(tasks),
        "errors": len(errors),
        "by_source": {s: dict(c) for s, c in sorted(counts.items())},
        "by_kind": dict(Counter(kind_of(t.record) for t in tasks)),
        "first_errors": errors[:20],
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("catalog", type=Path, nargs="+", help="per-source catalog JSONL (.jsonl or .jsonl.gz)")
    p.add_argument("--split", nargs="+", default=list(SPLITS))
    p.add_argument("--source", nargs="+", help=f"default: all of {sorted(SOURCE_KINDS)}")
    p.add_argument("--family", nargs="+")
    p.add_argument("--webharbor-tasks", type=Path, help="the tasks/ dir of a ChilleD/WebHarbor-Tasks checkout")
    p.add_argument("--webharbor-revision", help="that checkout's commit")
    p.add_argument("--out", type=Path, help="where prepared WebHarbor task dirs are written")
    args = p.parse_args(argv)
    webharbor = None
    if args.webharbor_tasks:
        if not (args.webharbor_revision and args.out):
            raise SystemExit("--webharbor-tasks needs --webharbor-revision and --out")
        webharbor = WebHarborTasks(args.webharbor_tasks, args.webharbor_revision, args.out)
    records = load_records(args.catalog, splits=args.split, sources=args.source, families=args.family)
    summary = summarize(*materialize_all(records, webharbor=webharbor))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if summary["errors"]:
        raise SystemExit(1)
    return summary


if __name__ == "__main__":
    main()
