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
def test_a_seed_that_fails_the_record_checks_is_refused_as_training_would(tmp_path, patch, why):
    t, brief = planner(tmp_path).next_try()
    with pytest.raises(explore.RecordError, match=why):
        explore.explore_task(explore.explore_record(NOTES, brief, Seed(patch, ("x",))), t)


def test_seeded_tries_are_refused_until_a_seed_is_checked_per_record(tmp_path):
    with pytest.raises(ValueError, match="exactly one record"):
        Explorer(tmp_path, planner(tmp_path), base_url="http://unused", seeds={NOTES.id: SEEDED})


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


def snapshot(notes, app="notes", step=0, frame=None, todos=()):
    state = {"apps": {"notes": {"notes": notes, "todos": list(todos)}, "clock": {"alarms": []}}, "os": {}}
    state["os"]["activeAppId"] = app
    return {"state": state, "route": {}, "step": step, "frame": frame}


def record_trace(
    path: Path, steps: list[dict], frames: dict[int, list[str]] | None = None, stop="COMPLETE", actions=()
) -> Trace:
    """A trace whose step ``i`` reaches ``steps[i-1]``; ``frames`` gives each frame's on-screen texts."""
    writer = TraceWriter(path, family="mobilegym", record={"task_id": "t"}, template="mobilegym-x11-x")
    writer.add(Bundle.from_snapshot("mobilegym", "start", snapshot([{"id": "n1", "title": "old"}])))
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


def test_a_seed_shows_only_text_it_writes_and_the_stock_state_lacks():
    stock = {"app": {"notes": [{"id": "xn_1", "title": "购物清单"}]}, "os": {}}
    assert SEEDED.problem(stock) is None
    stock_title = Seed(SEEDED.patch, ("购物清单",))
    assert stock_title.problem(stock) == "'购物清单' is in no value the seed writes"
    also_stock = Seed({"apps": {"notes": {"notes": [{"id": "s1", "title": "购物清单"}]}}}, ("购物清单",))
    assert also_stock.problem(stock) == "'购物清单' is already in the unseeded start state"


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
        {"try_id": "a", "cell_id": "c1", "drop": None, "scope": None, "changes": ["x", "y"], "depth": 4},
        {"try_id": "b", "cell_id": "c1", "drop": "too_deep", "scope": None, "changes": ["x"], "depth": 16},
        {"try_id": "c", "cell_id": "c1", "drop": "empty", "scope": "empty", "changes": [], "depth": 0},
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


def test_a_desktop_cell_is_refused_until_its_bundles_exist():
    with pytest.raises(ValueError, match="only MobileGym"):
        explore.explore_record(NOTES.model_copy(update={"substrate": "desktop"}), BRIEF)


def trigger(id, y, x=100, params=None):
    return {"id": id, "params": json.dumps(params) if params else None, "box": [x - 20, y - 10, x + 20, y + 10]}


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
            hit = next(
                t
                for t in self.triggers()
                if t["box"][0] <= args["x"] <= t["box"][2] and t["box"][1] <= args["y"] <= t["box"][3]
            )
            self.tapped.append(hit["id"])
            route = self.TABS.get(hit["id"]) or f"/{hit['id']}"
            self.stack = [route] if hit["id"] in self.TABS else [*self.stack, route]
        elif name == "drag" and args == explore.BACK[1]:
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


def test_the_mask_store_masks_what_browsing_alone_changed(tmp_path, monkeypatch):
    def bundle(kind, viewed):
        body = {"state": {"apps": {"notes": {"notes": [], "viewedAt": viewed}}, "os": {}}, "route": {}}
        return Bundle.from_snapshot("mobilegym", kind, body)

    async def noop(_self, _cell, _task, kind, screen):
        screen["texts"] = []
        return explore.NoopRun(bundle("start", 0), bundle("end", int(kind == "browse")), kind in explore.OPENS_APP)

    monkeypatch.setattr(explore.MaskStore, "_noop", noop)
    (tmp_path / "masks").mkdir()
    masks = asyncio.run(explore.MaskStore(tmp_path, explore.SandboxSpec()).get(NOTES, SimpleNamespace(template="t")))
    assert masks.patterns == {("apps", ("notes", "viewedAt"))}
    assert masks.meta["kinds"] == ["still", "wait", "reopen", "browse"]
