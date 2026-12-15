"""Design §9 P2: each explorer try goes through author, the S3.4 gate and the static rules, is booked in the planner at
the stage that loses it, and the report counts the funnel by stage."""

import asyncio
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from examples.experimental.cua_synth.calls import CallLog, ModelCall
from examples.experimental.cua_synth.generator import CostLedger, Generator
from examples.experimental.cua_synth.v2 import funnel
from examples.experimental.cua_synth.v2.bundle import Bundle
from examples.experimental.cua_synth.v2.explore import _slug
from examples.experimental.cua_synth.v2.inventory import INVENTORY_DIR, Cell, Evidence, Inventory
from examples.experimental.cua_synth.v2.planner import Planner

from tests.fast.examples.experimental.cua_synth.v2 import author_cases as cases
from tests.fast.examples.experimental.cua_synth.v2.desktop_fixtures import FIXTURES
from tests.fast.examples.experimental.cua_synth.v2.test_author import FixtureClient
from tests.fast.examples.experimental.cua_synth.v2.test_desktop_spec import SPECS

ROOT = os.environ.get("MOBILEGYM_ROOT", "")
needs_mobilegym = pytest.mark.skipif(not (Path(ROOT) / "bench_env").is_dir(), reason="needs a MobileGym checkout")
NOTES = Cell(
    substrate="mobilegym", family="notes", app="notes", app_name="Notes (笔记)", operation="create",
    evidence=(Evidence(source="audit", ref="notes:x"),), added_in=1,
)  # fmt: skip


class FakeExplorer:
    """The explorer as the funnel reads it: one try handed out by a real planner, its trace a packed parity trace."""

    def __init__(self, out: Path, trace_id: str | None, drop: str | None = None):
        self.out, self.log = out, CallLog(out / "calls.jsonl")
        self.planner = Planner.open(
            out / "planner.json", [Inventory(substrate="mobilegym", version=1, cells=(NOTES,))], {"notes": "train"},
            run_seed="r",
        )  # fmt: skip
        self.masks = SimpleNamespace(path=lambda app: out / "masks" / f"{app}.json")
        (out / "masks").mkdir(parents=True, exist_ok=True)
        self.masks.path("notes").write_text(json.dumps(cases.masks("notes").to_dict()))
        self.trace_id, self.drop = trace_id, drop

    async def run_try(self) -> dict:
        t, _ = self.planner.next_try()
        if self.drop is not None:
            self.planner.fail(t.id, self.drop)  # the explorer books its own drops
        else:
            cases.write_trace(self.trace_id, self.out / "tries" / _slug(t.id) / "trace")
        infra = ["attempt 0: InfraAbort: sandbox lost"] * 3 if self.drop == "infra" else []
        row = {"try_id": t.id, "cell_id": t.cell_id, "calls": 4, "sandbox_s": 30.0, "drop": self.drop,
               "depth": 2, "changes": ["apps:notes.notes"], "infra": infra}  # fmt: skip
        return row if self.drop == "infra" else {**row, "exit_status": "done"}


def run(tmp_path, trace_id, reply: str, drop=None):
    explorer = FakeExplorer(tmp_path, trace_id, drop)
    generator = Generator(FixtureClient(reply), CostLedger(), explorer.log)
    row = asyncio.run(funnel.Funnel(explorer, generator, mobilegym_root=ROOT).candidate())
    explorer.log.close()
    (t,) = explorer.planner.state.tries
    return row, t


def fixture(trace_id):
    return cases.CASES[trace_id][1].model_dump_json(by_alias=True)


@needs_mobilegym
def test_a_reply_that_passes_every_stage_is_admitted_and_accepted_in_the_planner(tmp_path):
    row, t = run(tmp_path, "notes.create", fixture("notes.create"))

    assert (row["stage"], row["reason"]) == ("admitted", None)
    assert t.status == "accepted" and t.signature.startswith("sha256:") and t.summary == row["instruction"]
    home = tmp_path / "tries" / _slug(t.id)
    assert json.loads((home / "gate.json").read_text())["passed"]
    assert json.loads((home / "funnel.json").read_text()) == row


@needs_mobilegym
def test_a_literal_naming_a_record_no_screenshot_shows_is_lost_at_the_static_rules(tmp_path):
    row, t = run(tmp_path, "notes.rename", fixture("notes.rename"))

    assert (row["stage"], row["reason"]) == ("static", "rule:visibility")
    assert (t.status, t.reason) == ("failed", "rule:visibility")


@needs_mobilegym
@pytest.mark.parametrize(
    "reply, reason",
    [
        ("I could not find a task here.", "author:unparsed"),
        (json.dumps({"instruction": "Add a note", "entries": []}), "author:refused"),
    ],
)
def test_an_author_reply_with_no_spec_or_one_that_does_not_compile_is_lost_at_author(tmp_path, reply, reason):
    row, t = run(tmp_path, "notes.create", reply)

    assert (row["stage"], row["reason"]) == ("author", reason)
    assert (t.status, t.reason) == ("failed", reason)
    assert not (tmp_path / "tries" / _slug(t.id) / "spec.json").exists()


@needs_mobilegym
def test_an_explorer_drop_is_its_stage_and_reason_with_its_retry_errors_and_is_booked_once(tmp_path):
    row, t = run(tmp_path, None, "unused", drop="infra")

    assert (row["stage"], row["reason"], row["not_run"]) == ("explore", "infra", True)
    assert row["detail"] == ["attempt 0: InfraAbort: sandbox lost"] * 3
    assert (t.status, t.reason) == ("failed", "infra")


@needs_mobilegym
def test_an_explorer_drop_after_an_episode_ran_is_not_counted_as_not_run(tmp_path):
    row, t = run(tmp_path, None, "unused", drop="empty")

    assert (row["stage"], row["reason"], row["not_run"]) == ("explore", "empty", False)


class DesktopExplorer(FakeExplorer):
    """A desktop try: the VLC settings cell, its trace LIN-3989's recorded one; the explorer saves no masks for it."""

    def __init__(self, out: Path):
        self.out, self.log, self.drop = out, CallLog(out / "calls.jsonl"), None
        cell = Inventory.load(INVENTORY_DIR / "desktop.json").cell("desktop/vlc/vlc/settings")
        inv = Inventory(substrate="desktop", version=1, cells=(cell.model_copy(update={"added_in": 1}),))
        self.planner = Planner.open(
            out / "planner.json", [inv], {"vlc": "train"}, run_seed="r", allow_provisional=True
        )
        self.masks = SimpleNamespace(path=lambda app: out / "masks" / f"{app}.json")

    async def run_try(self) -> dict:
        t, _ = self.planner.next_try()
        shutil.copytree(FIXTURES / "vlc-one-instance", self.out / "tries" / _slug(t.id) / "trace")
        return {"try_id": t.id, "cell_id": t.cell_id, "calls": 4, "sandbox_s": 30.0, "drop": None, "depth": 3,
                "changes": ["config:vlcrc"], "infra": [], "exit_status": "done"}  # fmt: skip


@needs_mobilegym
def test_a_desktop_try_is_authored_and_gated_on_the_templates_masks(tmp_path):
    explorer = DesktopExplorer(tmp_path)
    reply = {k: v for k, v in SPECS["vlc-one-instance"].items() if k != "app"} | {"literals": []}
    generator = Generator(FixtureClient(json.dumps(reply)), CostLedger(), explorer.log)
    row = asyncio.run(funnel.Funnel(explorer, generator, mobilegym_root=ROOT).candidate())
    explorer.log.close()

    assert (row["stage"], row["reason"], row["actor"]) == ("admitted", None, {})
    assert explorer.planner.state.tries[0].status == "accepted"


def test_a_missing_mobilegym_checkout_fails_before_any_try_is_handed_out(tmp_path):
    explorer = FakeExplorer(tmp_path, "notes.create")

    with pytest.raises(FileNotFoundError):
        funnel.Funnel(explorer, Generator(FixtureClient("{}"), CostLedger()), mobilegym_root=str(tmp_path / "none"))
    assert explorer.planner.state.tries == []


def test_a_failed_gate_check_is_named_without_its_entry_index():
    assert funnel.first_failed(["probe:wrong_value:0", "start_end"]) == "probe:wrong_value"
    assert funnel.first_failed(["start_end"]) == "start_end"


def test_the_actor_is_read_from_the_apps_start_state_or_its_constant():
    start = Bundle(family="mobilegym", kind="start", step=0, sources={"apps": {"wechat": {"user": {"wxid": "xiaoming001"}},
                                                                       "x": {"user": {}}}, "os": {}, "route": {}})  # fmt: skip

    assert funnel.actor("wechat", start) == {"senderId": "xiaoming001"}
    assert funnel.actor("x", start) == {}
    assert funnel.actor("alipay", start) == {"senderId": "self"}
    assert funnel.actor("notes", start) == {}


def test_the_report_counts_each_stage_from_what_reached_it(tmp_path):
    rows = [("explore", "empty", False), ("explore", "infra", True), ("author", "author:refused", False),
            ("gate", "gate:start_end", False), ("static", "rule:visibility", False), ("admitted", None, False)]  # fmt: skip
    for i, (stage, reason, not_run) in enumerate(rows):
        home = tmp_path / "tries" / f"t{i}"
        home.mkdir(parents=True)
        (home / "funnel.json").write_text(json.dumps({
            "try_id": f"t{i}", "stage": stage, "reason": reason, "not_run": not_run, "explore_calls": 4,
            "sandbox_s": 30.0}))  # fmt: skip
        (home / "explore.json").write_text(json.dumps({
            "try_id": f"t{i}", "cell_id": NOTES.id, "drop": reason if stage == "explore" else None, "scope": None,
            "changes": ["a"], "depth": 2, "calls": 4, "sandbox_s": 30.0}))  # fmt: skip

    log = CallLog(tmp_path / "calls.jsonl")
    for try_id in ("t2", "t3", "t4", "t5", "t5", "elsewhere"):  # t5's author was asked twice; "elsewhere" has no row
        log.write(ModelCall(stage="author", model="m", messages=[], context={"try_id": try_id}))
    log.close()

    report = funnel.report(tmp_path)

    assert (report["candidates"], report["not_run"], report["admitted"]) == (6, 1, 1)
    assert [(s, v["in"], v["lost"]) for s, v in report["stages"].items()] == [
        ("explore", 6, 2), ("author", 4, 1), ("gate", 3, 1), ("static", 2, 1)]  # fmt: skip
    assert (report["stages"]["explore"]["reasons"], report["stages"]["explore"]["not_run"]) == (
        {"empty": 1},
        {"infra": 1},
    )
    assert (report["yield"], report["yield_ran"]) == (0.167, 0.2)
    assert (report["author_calls_per_candidate"], report["author_calls_per_authored"]) == (0.833, 1.25)


@pytest.mark.parametrize("substrate, needs_mobilegym", [("desktop", False), ("mobilegym", True)])
def test_only_a_run_with_mobilegym_cells_needs_a_mobilegym_checkout(substrate, needs_mobilegym, tmp_path, monkeypatch):
    monkeypatch.setenv("MOBILEGYM_ROOT", str(tmp_path / "absent"))
    cell = SimpleNamespace(substrate=substrate)
    explorer = SimpleNamespace(planner=SimpleNamespace(cells=lambda: [cell]))

    if needs_mobilegym:
        with pytest.raises(FileNotFoundError):
            funnel.Funnel(explorer, None)
    else:
        funnel.Funnel(explorer, None)
