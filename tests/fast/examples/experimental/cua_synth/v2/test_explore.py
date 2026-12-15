import argparse
import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from examples.experimental.cua_synth.v2 import explore
from examples.experimental.cua_synth.v2.bundle import Bundle, Trace, TraceWriter
from examples.experimental.cua_synth.v2.diff import Masks
from examples.experimental.cua_synth.v2.explore import Explorer, Seed, assess, explore_prompt, write_trimmed
from examples.experimental.cua_synth.v2.inventory import Cell, Evidence, Inventory
from examples.experimental.cua_synth.v2.planner import CellBrief, Planner
from examples.experimental.cua_synth.v2.verify import verify_trace

from miles.rollout.agentic.errors import InfraAbort

NOTES = Cell(
    substrate="mobilegym",
    family="notes",
    app="notes",
    app_name="Notes (笔记)",
    operation="create",
    evidence=(Evidence(source="audit", ref="notes:x"),),
    added_in=1,
)
BRIEF = CellBrief(
    try_id="mobilegym/notes/notes/create@3",
    cell_id=NOTES.id,
    wording="in Notes (笔记), create something new",
    memory=("added a note titled 周末聚餐",),
    value_seeds=("李华", "128", "读书笔记"),
    depth_target=6,
)
SEEDED = Seed({"apps": {"notes": {"notes": [{"id": "s1", "title": "王小明的笔记"}]}}}, ("王小明的笔记",))


def cached_masks(out: Path, app: str = "notes") -> None:
    (out / "masks").mkdir(exist_ok=True)
    (out / "masks" / f"{app}.json").write_text(json.dumps(Masks().to_dict()))
    (out / "masks" / f"{app}.stock.json").write_text(json.dumps({"app": {}, "os": {}, "frame": {"texts": []}}))


def planner(tmp_path) -> Planner:
    inv = Inventory(substrate="mobilegym", version=1, cells=(NOTES,))
    return Planner.open(tmp_path / "planner.json", [inv], {"notes": "train"}, run_seed="r")


def test_the_prompt_holds_the_cell_wording_memory_values_and_depth_only():
    prompt = explore_prompt(BRIEF)
    assert "in Notes (笔记), create something new" in prompt
    assert "- added a note titled 周末聚餐" in prompt and "make a different kind of change" in prompt
    assert "李华, 128, 读书笔记" in prompt and "about 6 steps" in prompt
    assert BRIEF.try_id not in prompt and "seed" not in prompt.lower()
    assert "already made" not in explore_prompt(BRIEF.model_copy(update={"memory": ()}))


def test_a_try_runs_its_prompt_on_the_pinned_template_with_its_seed_frozen_in_the_task(tmp_path):
    t, brief = planner(tmp_path).next_try()
    record = explore.explore_record(NOTES, brief, SEEDED)
    task = explore.explore_task(record, t)
    assert record.instruction == explore_prompt(brief) and record.template == explore.records.mobilegym_pin()
    assert task.task["task_seed"] == t.seed and task.task["patches"] == [SEEDED.patch]
    assert (
        task.task["apps"] == ["notes"]
        and "patches" not in explore.explore_task(explore.explore_record(NOTES, brief), t).task
    )


@pytest.mark.parametrize(
    "patch, why",
    [
        ({"apps": {"clock": {"alarms": []}}}, "outside the task's apps"),
        ({"apps": {"notes": {}}, "screen": {}}, "state patch objects"),
        ({"os": {"providers": {"contacts": {}}}}, "outside the task's apps"),
    ],
)
def test_a_seed_that_fails_the_record_checks_is_dropped_before_any_sandbox(tmp_path, monkeypatch, patch, why):
    monkeypatch.setattr(explore, "open_screen", None)
    p = planner(tmp_path)
    ex = Explorer(tmp_path, p, base_url="http://unused", seeds={NOTES.id: Seed(patch, ("x",))})
    row = asyncio.run(ex.run_try())
    assert row["drop"] == "seed_invalid" and why in row["error"]
    assert p.state.tries[0].status == "failed" and p.state.tries[0].reason == "seed_invalid"
    assert json.loads((tmp_path / "tries" / explore._slug(row["try_id"]) / "explore.json").read_text()) == row


def test_the_explorer_seeds_are_read_only_and_loaded_one_per_cell(tmp_path):
    ex = Explorer(tmp_path, planner(tmp_path), base_url="http://unused")
    with pytest.raises(TypeError):
        ex.seeds[NOTES.id] = SEEDED
    path = tmp_path / "seeds.json"
    path.write_text(json.dumps({NOTES.id: {"patch": SEEDED.patch, "shown": list(SEEDED.shown)}}))
    assert explore.load_seeds(path) == {NOTES.id: SEEDED}
    path.write_text(json.dumps({NOTES.id: [{"patch": SEEDED.patch, "shown": list(SEEDED.shown)}] * 2}))
    with pytest.raises(ValueError, match="one seed per cell"):
        explore.load_seeds(path)


@pytest.mark.parametrize("shown", [(), ("",), (" ",), "王小明的笔记", ("王小明的笔记", None)])
def test_a_seed_without_a_text_to_show_is_refused_however_it_is_made(shown):
    with pytest.raises(ValueError):
        Seed(SEEDED.patch, shown)
    with pytest.raises(ValueError):
        Seed.from_dict({"patch": SEEDED.patch, "shown": list(shown) if isinstance(shown, tuple) else shown})


def test_the_probe_cli_hands_its_seeds_file_to_the_explorer(tmp_path, monkeypatch):
    handed = []

    async def probe(explorer, tries, concurrency):
        handed.append(dict(explorer.seeds))
        return []

    monkeypatch.setattr(explore, "probe", probe)
    seeds = tmp_path / "seeds.json"
    seeds.write_text(json.dumps({NOTES.id: {"patch": SEEDED.patch, "shown": list(SEEDED.shown)}}))
    explore.main(["probe", str(tmp_path / "out"), "--base-url", "http://unused", "--seeds", str(seeds)])
    assert handed == [{NOTES.id: SEEDED}]


def test_an_infra_failure_reruns_the_try_then_books_it(tmp_path, monkeypatch):
    opened = []

    class Broken:
        async def __aenter__(self):
            opened.append(1)
            raise InfraAbort("SandboxCreateFailed", "no capacity")

        async def __aexit__(self, *exc):
            return False

    monkeypatch.setattr(explore, "open_screen", lambda *a, **k: Broken())
    cached_masks(tmp_path)
    p = planner(tmp_path)
    row = asyncio.run(Explorer(tmp_path, p, base_url="http://unused").run_try())
    assert len(opened) == explore.INFRA_RERUNS + 1 and len(row["infra"]) == explore.INFRA_RERUNS + 1
    assert row["drop"] == "infra" and p.state.tries[0].reason == "infra"


def test_a_frame_read_failing_while_masks_are_learned_reruns_the_try_then_books_it(tmp_path, monkeypatch):
    class Session:
        async def observe(self):
            return b""

        async def run(self, cmd, **kwargs):
            return SimpleNamespace(exit_code=1, stdout="", stderr="cdp: connection refused")

    class Opened:
        async def __aenter__(self):
            return Session()

        async def __aexit__(self, *exc):
            return False

    monkeypatch.setattr(explore.x11_chrome, "open_session", lambda *a, **k: Opened())
    p = planner(tmp_path)
    row = asyncio.run(Explorer(tmp_path, p, base_url="http://unused").run_try())
    assert row["drop"] == "infra" and len(row["infra"]) == explore.INFRA_RERUNS + 1
    assert all("FrameReadError" in line for line in row["infra"])


def test_a_frame_read_failing_mid_episode_is_recorded_not_raised(tmp_path):
    async def run(cmd, **kwargs):
        return SimpleNamespace(exit_code=1, stdout="", stderr="cdp: connection refused")

    class Screen:
        family, size, max_turns, instruction = "mobilegym", (576, 1280), 20, "t"
        session = SimpleNamespace(run=run)
        act = end_episode = None

        async def observe(self, action):
            return b"png"

    framed = explore.FramedScreen(Screen(), tmp_path)
    assert asyncio.run(framed.observe(None)) == b"png"
    assert framed.errors == ["frame 0: FrameReadError: frame text read exited 1: cdp: connection refused"]


def test_an_incomplete_trace_is_rerun_then_booked_as_infra(tmp_path, monkeypatch):
    async def episode(self, t, record, task, verifier, home, row, attempt):
        record_trace(home / "raw", [snapshot(NEW)])
        (home / "raw" / "end.json.gz").unlink()
        body = json.loads((home / "raw" / "trace.json").read_text())
        body |= {"bundles": body["bundles"][:-1], "errors": ["end capture after the episode returned: timeout"]}
        (home / "raw" / "trace.json").write_text(json.dumps(body))
        return {"exit_status": "done", "pillar1": {"turns": 2, "actions": []}}

    monkeypatch.setattr(Explorer, "_episode", episode)
    cached_masks(tmp_path)
    p = planner(tmp_path)
    row = asyncio.run(Explorer(tmp_path, p, base_url="http://unused").run_try())
    assert row["drop"] == "infra" and len(row["infra"]) == explore.INFRA_RERUNS + 1
    assert all("IncompleteTrace" in line for line in row["infra"])


def test_an_app_the_launcher_cannot_reopen_is_booked_as_a_setup_gap_once_and_reported_apart(tmp_path, monkeypatch):
    learned = []

    async def no_icon(self, cell, task):
        learned.append(cell.app)
        return explore._centre({"texts": []}, explore.app_names(cell), "a search result")

    monkeypatch.setattr(explore.MaskStore, "get", no_icon)
    weather = NOTES.model_copy(update={"family": "weather", "app": "weather", "app_name": "Weather (天气)"})
    inv = Inventory(substrate="mobilegym", version=1, cells=(weather,))
    p = Planner.open(tmp_path / "planner.json", [inv], {"weather": "train"}, run_seed="r")
    row = asyncio.run(Explorer(tmp_path, p, base_url="http://unused").run_try())
    assert (row["drop"], learned, row["infra"]) == ("setup:app_launch", ["weather"], [])
    assert p.state.tries[0].reason == "setup:app_launch"
    r = explore.report(tmp_path)
    assert r["setup"] == {weather.id: "setup:app_launch"} and r["overall"]["ran"] == 0


def test_the_framed_screen_hands_run_episode_everything_it_calls_on_a_screen(tmp_path):
    class Screen:
        family, size, max_turns, instruction, session = "mobilegym", (576, 1280), 20, "t", object()
        ended = None

        async def act(self, action):
            pass

        def end_episode(self, stop_reason, answer):
            self.ended = (stop_reason, answer)

    screen = Screen()
    framed = explore.FramedScreen(screen, tmp_path)
    framed.end_episode("FORMAT_ERROR", None)
    assert screen.ended == ("FORMAT_ERROR", None) and framed.act == screen.act


# ---- assessing a trace -----------------------------------------------------------------------------------------


def snapshot(notes, app="notes", step=0, frame=None, todos=(), now=0):
    state = {"apps": {"notes": {"notes": notes, "todos": list(todos)}, "clock": {"alarms": []}}, "os": {}}
    state["os"] |= {"activeAppId": app, "time": {"timestamp": now}}
    return {"state": state, "route": {}, "step": step, "frame": frame}


def record_trace(
    path: Path,
    steps: list[dict],
    frames: dict[int, list[str]] | None = None,
    stop="COMPLETE",
    actions=(),
    start: dict | None = None,
) -> Trace:
    """A trace from ``start`` whose step ``i`` reaches ``steps[i-1]``; ``frames`` gives each frame's on-screen texts."""
    writer = TraceWriter(path, family="mobilegym", record={"task_id": "t"}, template="mobilegym-x11-x")
    writer.add(Bundle.from_snapshot("mobilegym", "start", start or snapshot([{"id": "n1", "title": "old"}])))
    for i, snap in enumerate(steps, 1):
        meta = {"action": {"name": dict(enumerate(actions, 1)).get(i, "click"), "args": {}}}
        writer.add(Bundle.from_snapshot("mobilegym", "step", {**snap, "step": i, "frame": i}, meta))
    end = {**(steps[-1] if steps else snapshot([{"id": "n1", "title": "old"}])), "step": len(steps)}
    end["episode"] = {"stop_reason": stop, "steps": len(steps), "answer": ""}
    writer.add(Bundle.from_snapshot("mobilegym", "end", {**end, "frame": len(steps)}))
    (path / "frames").mkdir(exist_ok=True)
    for n in range(len(steps) + 1):
        (path / "frames" / f"{n}.png").write_bytes(b"png")
        texts = [{"text": t, "box": [0, 0, 9, 9], "truncated": False} for t in (frames or {}).get(n, [])]
        (path / "frames" / f"{n}.json").write_text(json.dumps({"frame": n, "viewport": [576, 1280], "texts": texts}))
    return Trace.load(path)


OLD = [{"id": "n1", "title": "old"}]
NEW = [*OLD, {"id": "n2", "title": "milk"}]


def test_a_note_made_in_two_of_three_steps_is_kept_with_depth_two(tmp_path):
    trace = record_trace(tmp_path, [snapshot(OLD, step=1), snapshot(NEW), snapshot(NEW)])
    a = assess(trace, Masks(), "notes", None, tmp_path / "frames")
    assert (a.drop, a.scope, a.cut, a.depth, a.changes) == (None, None, 2, 2, ("apps:notes.notes[id=n2]",))


def test_a_trace_that_only_navigated_is_dropped_empty(tmp_path):
    trace = record_trace(tmp_path, [snapshot(OLD, app="settings"), snapshot(OLD)])
    assert assess(trace, Masks(), "notes", None, tmp_path / "frames").drop == "empty"


def test_a_change_made_in_another_app_is_dropped_second_app(tmp_path):
    other = snapshot(OLD, app="clock")
    other["state"]["apps"]["clock"]["alarms"] = [{"id": "a1", "enabled": True}]
    trace = record_trace(tmp_path, [snapshot(NEW), snapshot(OLD, app="clock") | {}, other])
    assert assess(trace, Masks(), "notes", None, tmp_path / "frames").drop == "second_app"


def test_a_change_first_reached_past_seventy_percent_of_the_cap_is_too_deep(tmp_path):
    cap = explore.max_depth("mobilegym")
    deep = record_trace(tmp_path / "deep", [snapshot(OLD)] * cap + [snapshot(NEW)])
    assert (assess(deep, Masks(), "notes", None, tmp_path / "deep" / "frames").drop, cap) == ("too_deep", 14)
    edge = record_trace(tmp_path / "edge", [snapshot(OLD)] * (cap - 1) + [snapshot(NEW)])
    a = assess(edge, Masks(), "notes", None, tmp_path / "edge" / "frames")
    assert (a.drop, a.depth) == (None, cap)


def stock_screen(*texts: str) -> dict:
    return {"texts": [{"text": t, "box": [0, 0, 9, 9], "truncated": False} for t in texts]}


def test_a_seed_is_witnessed_only_on_the_start_screen_and_only_where_the_unseeded_one_lacks_it(tmp_path):
    shown = record_trace(tmp_path / "shown", [snapshot(NEW)], frames={0: ["王小明的笔记", "全部"]})
    a = assess(shown, Masks(), "notes", SEEDED, tmp_path / "shown" / "frames", stock_screen("全部"))
    assert (a.drop, a.seen) == (None, {"王小明的笔记": 0})
    also_stock = assess(shown, Masks(), "notes", SEEDED, tmp_path / "shown" / "frames", stock_screen("王小明的笔记"))
    assert (also_stock.drop, also_stock.seen) == ("seed_unseen", {"王小明的笔记": None})
    later = record_trace(tmp_path / "later", [snapshot(OLD), snapshot(NEW)], frames={1: ["王小明的笔记"]})
    assert assess(later, Masks(), "notes", SEEDED, tmp_path / "later" / "frames", stock_screen()).drop == "seed_unseen"


def test_no_op_runs_book_their_seconds_even_when_they_fail_and_a_mask_without_its_stock_is_relearned(
    tmp_path, monkeypatch
):
    opened = []

    class Broken:
        async def __aenter__(self):
            opened.append(1)
            raise InfraAbort("SandboxCreateFailed", "no capacity")

        async def __aexit__(self, *exc):
            return False

    monkeypatch.setattr(explore.x11_chrome, "open_session", lambda *a, **k: Broken())
    store = explore.MaskStore(tmp_path, explore.SandboxSpec())
    (tmp_path / "masks").mkdir()
    (tmp_path / "masks" / "notes.json").write_text(json.dumps(Masks().to_dict()))
    with pytest.raises(InfraAbort):
        asyncio.run(store.get(NOTES, None))
    assert opened == [1] and set(store.setup_s()) == {"notes"}
    assert explore.report(tmp_path)["mask_setup_s"] == store.setup_s()


def test_an_unseen_seed_drops_a_try_that_also_changed_nothing_as_seed_unseen(tmp_path):
    trace = record_trace(tmp_path, [snapshot(OLD, app="settings")])
    a = assess(trace, Masks(), "notes", SEEDED, tmp_path / "frames", stock_screen())
    assert (a.drop, a.scope) == ("seed_unseen", "empty")


def test_a_seed_shows_only_a_whole_value_or_line_it_writes_in_its_row_and_the_stock_state_lacks():
    stock = {"apps": {"notes": {"notes": [{"id": "xn_1", "title": "购物清单"}]}}, "os": {}}
    assert SEEDED.problem(["s1", "王小明的笔记"], stock) is None
    assert Seed({}, ("鸡蛋",)).problem(["牛奶\n鸡蛋"], stock) is None
    assert Seed({}, ("王小明",)).problem(["王小明的笔记"], stock) == "'王小明' is no value the seed writes in its row"
    also_stock = Seed({}, ("购物清单",))
    assert also_stock.problem(["购物清单"], stock) == "'购物清单' is already in the unseeded start state"


def test_a_seed_is_witnessed_only_by_a_whole_text_on_the_start_screen(tmp_path):
    trace = record_trace(tmp_path, [snapshot(NEW)], frames={0: ["王小明的笔记 · 3 条"]})
    a = assess(trace, Masks(), "notes", SEEDED, tmp_path / "frames", stock_screen())
    assert (a.drop, a.seen) == ("seed_unseen", {"王小明的笔记": None})


# ---- a seeded try, end to end through the explorer ---------------------------------------------------------------

STOCK = [{"id": "xn_1", "title": "购物清单", "content": "牛奶"}]
STOCK_TODOS = [{"id": "xt_1", "text": "明天去车站"}]
NOTE = {"id": "xn_9", "title": "周末聚餐", "content": "王小明"}
TODO = {"id": "xt_9", "text": "王小明"}


def seeded_explorer(
    tmp_path, monkeypatch, start: dict, shown: tuple[str, ...], frame0: list[str], drift=False, patch=None
):
    """An explorer over a cached Notes setup (three no-op resets a clock apart, each to-do's text drifting with it
    when ``drift``) whose one try starts at ``start`` with ``frame0`` on screen and adds a note; the seed's patch
    writes ``start``'s lists that differ from the stock ones unless ``patch`` is given."""
    cached_masks(tmp_path)
    for n, kind in enumerate(("still", "wait", "reopen")):
        todos = [{**t, "text": f"{t['text']} {n}"} for t in STOCK_TODOS] if drift else STOCK_TODOS
        bare = snapshot(STOCK, todos=todos, now=n)
        record_trace(tmp_path / "masks" / "noop" / "notes" / kind, [bare], start=bare)
    lists = start["state"]["apps"]["notes"]
    if patch is None:
        written = {k: lists[k] for k, stock in (("notes", STOCK), ("todos", STOCK_TODOS)) if lists[k] != stock}
        patch = {"apps": {"notes": written or {"notes": lists["notes"]}}}

    async def episode(self, t, record, task, verifier, home, row, attempt):
        added = {**start, "state": json.loads(json.dumps(start["state"]))}
        added["state"]["apps"]["notes"]["notes"].append({"id": "n2", "title": "milk"})
        record_trace(home / "raw", [added], frames={0: frame0}, start=start)
        return {"exit_status": "done", "pillar1": {"turns": 2, "actions": []}}

    monkeypatch.setattr(Explorer, "_episode", episode)
    p = planner(tmp_path)
    return p, Explorer(tmp_path, p, base_url="http://unused", seeds={NOTES.id: Seed(patch, shown)})


def test_a_seed_that_adds_one_row_shown_on_the_start_screen_is_kept(tmp_path, monkeypatch):
    start = snapshot([NOTE, *STOCK], todos=STOCK_TODOS, now=7)
    p, ex = seeded_explorer(tmp_path, monkeypatch, start, ("周末聚餐",), ["周末聚餐", "购物清单"])
    row = asyncio.run(ex.run_try())
    assert (row["drop"], row["seen"], row["seed_row"]) == (None, {"周末聚餐": 0}, "apps:notes.notes[id=xn_9]")
    assert row["changes"] == ["apps:notes.notes[id=n2]"] and p.state.tries[0].status == "pending"


def test_a_seed_that_edits_one_stock_row_shown_on_the_start_screen_is_kept(tmp_path, monkeypatch):
    start = snapshot([{**STOCK[0], "title": "周末聚餐"}], todos=STOCK_TODOS)
    _, ex = seeded_explorer(tmp_path, monkeypatch, start, ("周末聚餐",), ["周末聚餐"])
    row = asyncio.run(ex.run_try())
    assert (row["drop"], row["seed_row"]) == (None, "apps:notes.notes[id=xn_1]")


@pytest.mark.parametrize(
    "notes, todos, shown, why",
    [
        # sol's combined patch: the visible note's body would witness the hidden to-do
        ([NOTE, *STOCK], [TODO, *STOCK_TODOS], ("周末聚餐", "王小明"), "not one added or edited row"),
        ([NOTE, *STOCK], [TODO, *STOCK_TODOS], ("王小明",), "not one added or edited row"),
        ([NOTE, {**STOCK[0], "content": "王小明"}], STOCK_TODOS, ("周末聚餐",), "not one added or edited row"),
        # a list patch that leaves a stock row out deletes it
        ([NOTE], STOCK_TODOS, ("周末聚餐",), "not one added or edited row"),
        ([*STOCK], STOCK_TODOS, ("周末聚餐",), "not one added or edited row"),
        ([NOTE, *STOCK], STOCK_TODOS, ("购物清单",), "'购物清单' is no value the seed writes in its row"),
        ([NOTE, *STOCK], STOCK_TODOS, ("王",), "'王' is no value the seed writes in its row"),
    ],
)
def test_a_seed_that_writes_other_than_one_row_or_shows_text_outside_it_is_dropped_invalid(
    tmp_path, monkeypatch, notes, todos, shown, why
):
    start = snapshot(notes, todos=todos, now=7)
    p, ex = seeded_explorer(tmp_path, monkeypatch, start, shown, ["周末聚餐", "王小明", "购物清单", "王"])
    row = asyncio.run(ex.run_try())
    assert row["drop"] == "seed_invalid" and why in row["error"]
    assert (p.state.tries[0].status, p.state.tries[0].reason) == ("failed", "seed_invalid")
    assert not (tmp_path / "tries" / explore._slug(row["try_id"]) / "trace").exists()
    assert explore.report(tmp_path)["overall"]["ran"] == 1


def test_a_second_record_written_where_resets_drift_still_counts(tmp_path, monkeypatch):
    hidden = [{**STOCK_TODOS[0], "text": "周末聚餐"}]
    start = snapshot([NOTE, *STOCK], todos=hidden)
    p, ex = seeded_explorer(tmp_path, monkeypatch, start, ("周末聚餐",), ["周末聚餐"], drift=True)
    row = asyncio.run(ex.run_try())
    assert row["drop"] == "seed_invalid" and "apps:notes.todos differs between unseeded resets" in row["error"]
    assert "exit_status" not in row and p.state.tries[0].reason == "seed_invalid"


@pytest.mark.parametrize(
    "patch, why",
    [
        # selector syntax the simulator applies but the comparison does not model
        ({"apps": {"notes": {"notes[id=xn_1]": {"title": "周末聚餐"}}}}, "by plain field name"),
        ({"apps": {"notes": {"settings": {"sort": "title"}}}}, "by plain field name"),
        ({"apps": {"notes": {}}}, "at least one list"),
    ],
)
def test_a_seed_patch_the_comparison_does_not_model_is_refused_before_its_episode(tmp_path, monkeypatch, patch, why):
    start = snapshot([NOTE, *STOCK], todos=STOCK_TODOS)
    p, ex = seeded_explorer(tmp_path, monkeypatch, start, ("周末聚餐",), ["周末聚餐"], patch=patch)
    row = asyncio.run(ex.run_try())
    assert row["drop"] == "seed_invalid" and why in row["error"] and "exit_status" not in row


def test_stock_text_padded_with_whitespace_is_no_witness(tmp_path, monkeypatch):
    start = snapshot([*STOCK], todos=[{"id": "xt_9", "text": "购物清单 "}, *STOCK_TODOS])
    _, ex = seeded_explorer(tmp_path, monkeypatch, start, ("购物清单 ",), ["购物清单", "明天去车站"])
    row = asyncio.run(ex.run_try())
    assert row["drop"] == "seed_invalid" and "already in the unseeded start state" in row["error"]
    frames = tmp_path / "w"
    record_trace(frames, [snapshot(STOCK)], frames={0: ["购物清单"]})
    assert not explore.witnessed(frames / "frames", stock_screen("购物清单"), "购物清单 ")


def test_reset_drift_outside_what_the_seed_writes_is_not_its_record(tmp_path, monkeypatch):
    start = snapshot([NOTE, *STOCK], todos=[{**STOCK_TODOS[0], "text": "明天去车站 7"}])
    patch = {"apps": {"notes": {"notes": [NOTE, *STOCK]}}}
    _, ex = seeded_explorer(tmp_path, monkeypatch, start, ("周末聚餐",), ["周末聚餐"], drift=True, patch=patch)
    row = asyncio.run(ex.run_try())
    assert (row["drop"], row["seed_row"]) == (None, "apps:notes.notes[id=xn_9]")


def test_a_seeded_value_the_unseeded_start_screen_shows_is_unseen(tmp_path, monkeypatch):
    start = snapshot([NOTE, *STOCK], todos=STOCK_TODOS)
    _, ex = seeded_explorer(tmp_path, monkeypatch, start, ("周末聚餐",), ["周末聚餐"])
    stock = tmp_path / "masks" / "notes.stock.json"
    stock.write_text(json.dumps({"app": {}, "os": {}, "frame": stock_screen("周末聚餐 菜单")}))
    assert asyncio.run(ex.run_try())["drop"] == "seed_unseen"


def test_a_seed_shown_truncated_is_not_witnessed(tmp_path):
    trace = record_trace(tmp_path, [snapshot(NEW)])
    frames = tmp_path / "frames"
    body = json.loads((frames / "0.json").read_text())
    body["texts"] = [{"text": "王小明的笔记", "box": [0, 0, 9, 9], "truncated": True}]
    (frames / "0.json").write_text(json.dumps(body))
    a = assess(trace, Masks(), "notes", SEEDED, frames, stock_screen())
    assert (a.drop, a.scope, a.seen) == ("seed_unseen", None, {"王小明的笔记": None})


def test_the_trimmed_trace_ends_on_the_trimmed_step_with_its_frames(tmp_path):
    trace = record_trace(tmp_path / "raw", [snapshot(OLD), snapshot(NEW), snapshot(NEW)], stop="MAX_STEPS")
    cut = write_trimmed(trace, 2, tmp_path / "raw", tmp_path / "trace")
    assert [b.step for b in cut.steps] == [1, 2] and len(cut.actions) == 2
    assert cut.end.sources == trace.steps[1].sources and cut.end.frame == 2
    assert (cut.end.episode.stop_reason, cut.end.episode.steps, cut.end.meta["trimmed_from"]) == ("COMPLETE", 2, 3)
    assert "action" not in cut.end.meta and cut.end.meta["raw_episode"]["stop_reason"] == "MAX_STEPS"
    assert sorted(p.name for p in (tmp_path / "trace" / "frames").iterdir()) == [
        f"{n}{s}" for n in range(3) for s in (".json", ".png")
    ]
    whole = write_trimmed(trace, None, tmp_path / "raw", tmp_path / "whole")
    assert len(whole.steps) == 3 and whole.end.sources == trace.end.sources
    assert whole.end.episode == trace.end.episode and whole.end.episode.stop_reason == "MAX_STEPS"


@pytest.mark.skipif(
    not (Path(os.environ.get("MOBILEGYM_ROOT", "")) / "bench_env").is_dir(), reason="needs a MobileGym checkout"
)
def test_a_trimmed_trace_scores_offline(tmp_path):
    record = {
        "task_id": "v2.explore",
        "synth": {"apps": ["notes"]},
        "instruction": "add milk",
        "verifier": {
            "kind": "assert",
            "assertions": [{"path": "notes.notes", "op": "new_contains", "expected": {"title": "milk"}}],
            "expected_changes": ["notes"],
        },
    }
    trace = record_trace(tmp_path / "raw", [snapshot(OLD), snapshot(NEW), snapshot(NEW)])
    cut = write_trimmed(trace, 2, tmp_path / "raw", tmp_path / "trace")
    assert asyncio.run(verify_trace(cut, record))["reward"] == 1.0


# ---- the home-screen icon and the report ---------------------------------------------------------------------------


def test_the_reopen_taps_a_search_result_by_either_half_of_the_app_name():
    names = explore.app_names(NOTES.model_copy(update={"app_name": "Phone (电话)"}))
    assert names == ("Phone", "Phone (电话)", "电话")
    frame = {"texts": [{"text": "电话", "box": [300, 700, 340, 720], "truncated": False}]}
    assert explore._centre(frame, names, "x") == {"x": 320, "y": 710}
    with pytest.raises(explore.MaskError):
        explore._centre({"texts": [{**frame["texts"][0], "truncated": True}]}, names, "x")


def test_the_call_log_names_each_screenshot_by_its_frame():
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,xx"}}
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": [{"type": "text", "text": "Task: t"}, image]},
        {"role": "assistant", "content": "Action: wait(seconds=1)"},
        {"role": "user", "content": [image]},
    ]
    refs = explore._image_refs(messages)
    assert (
        refs[1]["content"][1]["text"] == "<image frames/0.png>"
        and refs[3]["content"][0]["text"] == "<image frames/1.png>"
    )
    assert explore._usage('{"usage": {"prompt_tokens": 9}}') == {"prompt_tokens": 9} and explore._usage("oops") == {}


def test_the_report_counts_scope_over_episodes_that_ran(tmp_path):
    rows = [
        {
            "try_id": "a",
            "cell_id": "c1",
            "exit_status": "done",
            "drop": None,
            "scope": None,
            "changes": ["x", "y"],
            "depth": 4,
        },
        {
            "try_id": "b",
            "cell_id": "c1",
            "exit_status": "done",
            "drop": "too_deep",
            "scope": None,
            "changes": ["x"],
            "depth": 16,
        },
        {
            "try_id": "c",
            "cell_id": "c1",
            "exit_status": "done",
            "drop": "empty",
            "scope": "empty",
            "changes": [],
            "depth": 0,
        },
        {"try_id": "d", "cell_id": "c2", "drop": "infra", "changes": []},
    ]
    for row in rows:
        (tmp_path / "tries" / row["try_id"]).mkdir(parents=True)
        row |= {"calls": 6, "sandbox_s": 30.0}
        (tmp_path / "tries" / row["try_id"] / "explore.json").write_text(json.dumps(row))
    r = explore.report(tmp_path)
    assert r["cells"]["c1"] == {
        "tries": 3,
        "ran": 3,
        "kept": 1,
        "in_scope_nonempty_rate": 0.667,
        "diff_size": 1.5,
        "depth": 10.0,
        "drops": {"empty": 1, "too_deep": 1},
        "calls_per_try": 6.0,
        "sandbox_s_per_try": 30.0,
    }
    assert r["cells"]["c2"]["ran"] == 0 and r["cells"]["c2"]["in_scope_nonempty_rate"] is None
    assert r["overall"]["tries"] == 4 and r["overall"]["drops"] == {"empty": 1, "infra": 1, "too_deep": 1}
    assert r["setup"] == {}
    (tmp_path / "masks").mkdir()
    (tmp_path / "masks" / "setup_s.json").write_text(json.dumps({"notes": 99.0}))
    assert explore.report(tmp_path)["mask_setup_s"] == {"notes": 99.0}


def test_a_webharbor_cell_is_not_explored_and_a_desktop_app_with_no_reset_is_a_setup_gap(tmp_path):
    with pytest.raises(ValueError, match="not explored"):
        explore.explore_record(NOTES.model_copy(update={"substrate": "webharbor"}), BRIEF)
    mail = NOTES.model_copy(update={"substrate": "desktop", "family": "thunderbird", "app": "thunderbird"})
    p = Planner.open(tmp_path / "planner.json", [Inventory(substrate="desktop", version=1, cells=(mail,))],
                     {"thunderbird": "train"}, run_seed="r")  # fmt: skip
    row = asyncio.run(Explorer(tmp_path, p, base_url="http://unused").run_try())
    assert row["drop"] == "setup:app_launch" and "no reset launches thunderbird" in row["error"]


def trigger(id, y, x=100, params=None):
    box = [x - 20, y - 10, x + 20, y + 10]
    return {"id": id, "params": json.dumps(params) if params else None, "box": box, "point": [x, y]}


class Phone:
    """A two-tab app: a trigger opens its route, pushed unless it is a tab; back pops, and leaves the app from a tab."""

    TABS = {"tab.home": "/", "tab.chats": "/chats"}
    SCREENS = {
        "/": [
            trigger("tab.home", 1240),
            trigger("tab.chats", 1240, 300),
            trigger("search.open", 100),
            trigger("topic.open", 400, params={"id": "t1"}),
            trigger("system.back", 60, 30),
        ],
        "/chats": [
            trigger("tab.home", 1240),
            trigger("tab.chats", 1240, 300),
            trigger("chat.open", 300, params={"id": "c1"}),
            trigger("chat.open", 400, params={"id": "c2"}),
        ],
    }

    def __init__(self):
        self.front, self.stack, self.tapped = "notes", ["/"], []

    def triggers(self):
        return self.SCREENS.get(self.stack[-1], [trigger("system.back", 60, 30)])

    async def act(self, _session, name, args):
        if name == "click":
            hit = next(t for t in self.triggers() if t["point"] == [args["x"], args["y"]])
            self.tapped.append(hit["id"])
            route = self.TABS.get(hit["id"]) or f"/{hit['id']}"
            self.stack = [route] if hit["id"] in self.TABS else [*self.stack, route]

    async def back(self, _session):
        if len(self.stack) > 1:
            self.stack.pop()
        else:
            self.front = "launcher"


def browse(phone, monkeypatch) -> None:
    async def reopen(_session, _cell):
        phone.front = "notes"

    async def where(_session):
        return phone.front, phone.stack[-1]

    async def read(_session):
        return phone.triggers()

    monkeypatch.setattr(explore, "reopen", reopen)
    monkeypatch.setattr(explore, "_where", where)
    monkeypatch.setattr(explore, "read_triggers", read)
    monkeypatch.setattr(explore.parity, "act", phone.act)
    monkeypatch.setattr(explore, "_back", phone.back)
    asyncio.run(explore.browse(None, NOTES))


def test_browsing_taps_each_tab_and_from_each_its_first_list_item_and_other_trigger_then_comes_back(monkeypatch):
    phone = Phone()
    browse(phone, monkeypatch)
    assert phone.tapped == ["tab.home", "topic.open", "search.open", "tab.chats", "chat.open"]
    assert (phone.front, phone.stack) == ("notes", ["/chats"])


def test_browsing_stops_where_it_cannot_get_back_rather_than_tap_an_unknown_screen(monkeypatch):
    class Trapped(Phone):
        TABS = {**Phone.TABS, "search.open": "/search"}

    phone = Trapped()
    browse(phone, monkeypatch)
    assert phone.tapped == ["tab.home", "topic.open", "search.open"]


def test_browsing_finds_each_opening_again_after_coming_back_rather_than_tap_where_it_was(monkeypatch):
    class Shifting(Phone):
        """Back home, Search moves down and an action takes the point it was at."""

        async def back(self, session):
            await super().back(session)
            if self.stack == ["/"]:
                moved = [trigger("search.open", 200) if t["id"] == "search.open" else t for t in Phone.SCREENS["/"]]
                self.SCREENS = {**Phone.SCREENS, "/": moved}

        async def act(self, session, name, args):
            if name == "click" and self.SCREENS is not Phone.SCREENS and [args["x"], args["y"]] == [100, 100]:
                self.tapped.append("edit")
            else:
                await super().act(session, name, args)

    phone = Shifting()
    browse(phone, monkeypatch)
    assert phone.tapped == ["tab.home", "topic.open", "search.open", "tab.chats", "chat.open"]


def noop_runs(monkeypatch, field):
    def bundle(kind, value):
        body = {"state": {"apps": {"notes": {"notes": [], field: value}}, "os": {}}, "route": {}}
        return Bundle.from_snapshot("mobilegym", kind, body)

    async def noop(_self, _cell, _task, kind, screen):
        screen["texts"] = []
        return explore.NoopRun(bundle("start", 0), bundle("end", int(kind == "browse")), kind != "still")

    monkeypatch.setattr(explore.MaskStore, "_noop", noop)


def test_what_browsing_alone_changed_is_listed_as_a_navigation_candidate_and_never_masked(tmp_path, monkeypatch):
    noop_runs(monkeypatch, "viewedAt")
    (tmp_path / "masks").mkdir()
    masks = asyncio.run(explore.MaskStore(tmp_path, explore.SandboxSpec()).get(NOTES, SimpleNamespace(template="t")))
    assert masks.patterns == frozenset()
    assert masks.meta["navigation_candidates"] == ["apps:notes.viewedAt"]
    assert explore.report(tmp_path)["navigation_candidates"] == {"notes": ["apps:notes.viewedAt"]}


def test_masks_a_browse_run_fed_are_relearned_on_resume(tmp_path, monkeypatch):
    cached_masks(tmp_path)
    fed = Masks(frozenset({("apps", ("notes", "progress"))}), {"kinds": ["still", "wait", "reopen", "browse"]})
    (tmp_path / "masks" / "notes.json").write_text(json.dumps(fed.to_dict()))
    noop_runs(monkeypatch, "progress")
    masks = asyncio.run(explore.MaskStore(tmp_path, explore.SandboxSpec()).get(NOTES, SimpleNamespace(template="t")))
    assert masks.patterns == frozenset()
    assert masks.meta["navigation_candidates"] == ["apps:notes.progress"]


def test_the_report_lists_every_candidate_any_run_found_for_an_app(tmp_path, monkeypatch):
    for out, field in (("a", "viewedAt"), ("b", "openedAt")):
        noop_runs(monkeypatch, field)
        (tmp_path / out / "masks").mkdir(parents=True)
        asyncio.run(explore.MaskStore(tmp_path / out, explore.SandboxSpec()).get(NOTES, SimpleNamespace(template="t")))
    candidates = ["apps:notes.openedAt", "apps:notes.viewedAt"]
    assert explore.report(tmp_path / "b", tmp_path / "a")["navigation_candidates"] == {"notes": candidates}


@pytest.mark.parametrize("cut", ["notes.stock.json", "notes.json", "setup_s.json"])
def test_a_kill_while_saving_the_mask_cache_never_leaves_a_half_written_file(tmp_path, monkeypatch, cut):
    if cut == "setup_s.json":  # written by every no-op run, even one whose sandbox never opened
        monkeypatch.setattr(explore.x11_chrome, "open_session", lambda *a, **kw: _refused())
    else:
        noop_runs(monkeypatch, "viewedAt")
    (tmp_path / "masks").mkdir()
    write_text, write_bytes = Path.write_text, Path.write_bytes

    def killed(write):
        def half(path, data, *args, **kw):
            if path.name.startswith(cut):
                write(path, data[: len(data) // 2])
                raise KeyboardInterrupt
            return write(path, data, *args, **kw)

        return half

    monkeypatch.setattr(Path, "write_text", killed(write_text))
    monkeypatch.setattr(Path, "write_bytes", killed(write_bytes))
    with pytest.raises(KeyboardInterrupt):
        asyncio.run(explore.MaskStore(tmp_path, explore.SandboxSpec()).get(NOTES, SimpleNamespace(template="t")))
    monkeypatch.undo()

    for path in (tmp_path / "masks").glob("*.json"):
        json.loads(path.read_text())


def _refused():
    raise ConnectionError("no sandbox")


def test_a_compound_brief_asks_for_its_count_of_related_changes_and_a_single_one_reads_as_before():
    compound = explore_prompt(BRIEF.model_copy(update={"goals": 3}))
    assert "Make 3 related real changes in this one session, each saved in the app" in compound
    assert "about 6 steps in all" in compound and "one real change" not in compound
    single = explore_prompt(BRIEF)
    assert "Make one real change that is saved in the app" in single and "about 6 steps, then call done" in single


def test_each_try_logs_its_goals_and_the_runs_share_and_the_report_sets_compound_tries_apart(tmp_path, monkeypatch):
    async def episode(self, t, record, task, verifier, home, row, attempt):
        record_trace(home / "raw", [snapshot(NEW)])
        return {"exit_status": "done", "pillar1": {"turns": 2, "actions": []}}

    monkeypatch.setattr(Explorer, "_episode", episode)
    cached_masks(tmp_path)
    inv = Inventory(substrate="mobilegym", version=1, cells=(NOTES,))
    p = Planner.open(tmp_path / "planner.json", [inv], {"notes": "train"}, run_seed="r", compound_share=0.5)
    explorer = Explorer(tmp_path, p, base_url="http://unused")
    rows = [asyncio.run(explorer.run_try()) for _ in range(4)]
    assert [r["goals"] > 1 for r in rows].count(True) == 2 and {r["compound_share"] for r in rows} == {0.5}
    by_goals = explore.report(tmp_path)["by_goals"]
    assert sum(v["tries"] for k, v in by_goals.items() if k != "1") == 2 and by_goals["1"]["tries"] == 2
    assert by_goals["1"]["diff_size"] == 1


def test_the_share_flag_reaches_a_new_planner_and_a_resume_keeps_the_saved_share(tmp_path):
    parser = argparse.ArgumentParser()
    explore.add_compound_share(parser)
    (tmp_path / "new").mkdir()
    new = explore.open_planner(tmp_path / "new", run_seed="r", compound_share=parser.parse_args([]).compound_share)
    assert new.state.compound_share == explore.COMPOUND_SHARE == 0.5
    share = parser.parse_args(["--compound-share", "0.25"]).compound_share
    assert explore.open_planner(tmp_path, run_seed="r", compound_share=share).state.compound_share == 0.25
    assert explore.open_planner(tmp_path, run_seed="r", compound_share=None).state.compound_share == 0.25


@pytest.mark.parametrize("how", ["reset", "close"])
def test_an_explorer_turn_whose_connection_drops_is_resent_and_logged_and_its_client_drops_idle_connections(
    tmp_path, monkeypatch, how
):
    from examples.experimental.cua_synth.calls import read_calls
    from examples.experimental.cua_synth.record import Verdict
    from examples.experimental.cua_synth.v2 import smoke
    from examples.experimental.pillar1 import transport

    from tests.fast.examples.experimental.cua_synth.v2.test_tries import DROPPED, DroppingEndpoint
    from tests.fast.examples.experimental.pillar1.test_agent import FakeScreen, FakeVerifier

    async def run(cmd, **kwargs):
        return SimpleNamespace(exit_code=1, stdout="", stderr="no frame text here")

    screen = FakeScreen()
    screen.session = SimpleNamespace(run=run)

    class Opened:
        async def __aenter__(self):
            return screen

        async def __aexit__(self, *exc):
            return False

    limits = []

    class Client(explore.httpx.AsyncClient):
        def __init__(self, **kwargs):
            limits.append(kwargs.get("limits", explore.httpx.Limits()))
            super().__init__(**kwargs)

    monkeypatch.setattr(explore, "open_screen", lambda *a, **k: Opened())
    monkeypatch.setattr(explore.httpx, "AsyncClient", Client)
    monkeypatch.setattr(transport, "BACKOFF_S", 0.001)
    replies = ["Action: click(x=1, y=2)", 'Action: done(answer="ok")']
    row = {"calls": 0, "sandbox_s": 0.0}
    t = SimpleNamespace(id="t1", cell_id=NOTES.id)
    verifier = FakeVerifier(Verdict(score=0.0, success=False))
    with DroppingEndpoint(how, drop={2}, replies=replies) as endpoint:
        explorer = Explorer(tmp_path, planner(tmp_path), base_url=endpoint.base_url)
        episode = asyncio.run(explorer._episode(t, smoke.wechat_record(), None, verifier, tmp_path / "try", row, 0))
    assert episode["exit_status"] == "done" and endpoint.requests == 3 and row["calls"] == 3
    calls = read_calls(tmp_path / "calls.jsonl")
    got = [(c.context["turn"], c.context.get("resent", False), c.error is None) for c in calls]
    assert got == [(1, False, True), (2, True, False), (2, False, True)]
    assert calls[2].context["retries"][0].startswith(DROPPED[how]) and calls[1].context["reached"] is None
    assert len(limits) == 1 and limits[0].keepalive_expiry == transport.KEEPALIVE_S < 5.0
