"""Offline verify against the live reward path, both on MobileGym's bench_env (a checkout on MOBILEGYM_ROOT)."""

import copy
import os
from pathlib import Path

import pytest
from examples.experimental.browser_page.recipes.mobilegym import mobilegym_adapter as adapter
from examples.experimental.cua_synth.v2.bundle import Bundle, Episode
from examples.experimental.cua_synth.v2.verify import verify

ROOT = os.environ.get("MOBILEGYM_ROOT", "")
pytestmark = pytest.mark.skipif(not (Path(ROOT) / "bench_env").is_dir(), reason="needs a MobileGym checkout")

FAVORITES = ("providers", "media", "favorites")
START = {
    "apps": {"notes": {"notes": [{"id": "n1", "title": "old"}], "pinned": False}, "gallery": {}},
    "os": {"time": 1, "activeAppId": "notes", "providers": {"media": {"favorites": []}}},
}


def record(apps, assertions, **verifier):
    return {
        "task_id": "v2.test",
        "synth": {"apps": apps},
        "instruction": "do it",
        "verifier": {"kind": "assert", "assertions": assertions, **verifier},
    }


NEW_NOTE = {"path": "notes.notes", "op": "new_contains", "expected": {"title": "x"}}
PINNED = {"path": "notes.pinned", "op": "eq", "expected": True}
FAVORITE = {"source": "os", "path": "providers.media.favorites", "op": "contains", "expected": "/sdcard/a.jpg"}
NOTE = {"id": "n2", "title": "x"}


def edit(notes=None, pinned=None, favorites=None, time=9):
    state = copy.deepcopy(START)
    state["os"]["time"] = time
    if notes:
        state["apps"]["notes"]["notes"].append(notes)
    if pinned is not None:
        state["apps"]["notes"]["pinned"] = pinned
    if favorites:
        state["os"]["providers"]["media"]["favorites"] = favorites
    return state


class FakeEnv:
    def __init__(self, state):
        self.state = state

    async def get_state(self, *, required_apps=None):
        return copy.deepcopy(self.state)

    async def get_route(self):
        return {"app": "notes", "path": "/"}


CASES = {
    "solved": (record(["notes"], [NEW_NOTE]), edit(notes=NOTE), "COMPLETE", None),
    "partial": (record(["notes"], [NEW_NOTE, PINNED]), edit(notes=NOTE), "COMPLETE", None),
    "side effect": (
        record(["notes"], [NEW_NOTE], expected_changes=["notes.notes"]),
        edit(NOTE, True),
        "COMPLETE",
        None,
    ),
    "never finished": (record(["notes"], [NEW_NOTE]), edit(notes=NOTE), "MAX_STEPS", None),
    "aborted": (record(["notes"], [NEW_NOTE]), edit(notes=NOTE), "ABORT", "can't"),
    "untouched": (record(["notes"], [NEW_NOTE]), edit(), "COMPLETE", None),
    "gallery favorite in the os store": (
        record(["gallery"], [FAVORITE]),
        edit(favorites=["/sdcard/a.jpg"]),
        "COMPLETE",
        None,
    ),
}


REWARDS = {
    "solved": 0.8,  # unclean: no expected_changes declares the new note
    "partial": 0.4,  # half the checks, finished without the goal
    "side effect": 0.8,
    "never finished": 0.4,
    "aborted": 0.8,
    "untouched": 0.0,
    "gallery favorite in the os store": 0.8,
}


@pytest.mark.parametrize("case", CASES)
async def test_a_saved_bundle_pair_scores_what_the_live_reward_scored(case, tmp_path):
    rec, end_state, stop_reason, answer = CASES[case]
    adapter.MOBILEGYM_ROOT = ROOT
    task, max_steps = adapter.offline_task(rec)
    from bench_env.env.base import Observation

    page = object()
    init_obs = Observation(state=copy.deepcopy(START), route={"app": "notes", "path": "/"})
    adapter._episode = adapter._Episode(page, FakeEnv(end_state), task, rec, init_obs, max_steps)
    episode = {"stop_reason": stop_reason, "steps": 3, "answer": answer}
    live = await adapter.reward(page, {**rec, "episode": episode})

    start = Bundle.from_snapshot("mobilegym", "start", {**await adapter.snapshot(page, start=True), "step": 0})
    end = Bundle.from_snapshot("mobilegym", "end", {**await adapter.snapshot(page), "step": 3, "episode": episode})
    start.save(tmp_path / "start.json.gz")
    end.save(tmp_path / "end.json.gz")
    offline = await verify(rec, Bundle.load(tmp_path / "start.json.gz"), Bundle.load(tmp_path / "end.json.gz"))
    assert offline == live and live["error"] is None
    assert live["reward"] == REWARDS[case]


async def test_offline_scores_differ_where_the_states_do():
    rec = record(["notes"], [NEW_NOTE], expected_changes=["notes.notes"])
    start = Bundle.from_snapshot("mobilegym", "start", {"state": START, "route": {}})
    solved = Bundle.from_snapshot("mobilegym", "end", {"state": edit(notes=NOTE), "route": {}})
    untouched = Bundle.from_snapshot("mobilegym", "end", {"state": edit(), "route": {}})
    facts = Episode("COMPLETE", 2)
    assert (await verify(rec, start, solved, facts))["reward"] == 1.0
    assert (await verify(rec, start, untouched, facts))["reward"] == 0.0


async def test_offline_verify_refuses_what_it_cannot_score_as_the_sandbox_did():
    start = Bundle.from_snapshot("mobilegym", "start", {"state": START, "route": {}})
    end = Bundle.from_snapshot("mobilegym", "end", {"state": edit(), "route": {}})
    with pytest.raises(ValueError, match="episode facts"):
        await verify(record(["notes"], [NEW_NOTE]), start, end)
    judge = {"task_id": "notes.CreateNewNote", "verifier": {"kind": "judge", "params": {}}}
    with pytest.raises(ValueError, match="assert verifier"):
        await verify(judge, start, end, Episode("COMPLETE", 1))
    with pytest.raises(ValueError, match="start bundle"):
        await verify(record(["notes"], [NEW_NOTE]), end, end, Episode("COMPLETE", 1))


class TickingEnv(FakeEnv):
    async def get_state(self, *, required_apps=None):
        self.state["os"]["time"] += 1
        return await super().get_state(required_apps=required_apps)


async def test_the_end_bundle_is_the_state_the_live_judge_scored_not_a_later_read():
    clock = {"source": "os", "path": "time", "op": "eq", "expected": 100}
    rec = record(["notes"], [clock])
    adapter.MOBILEGYM_ROOT = ROOT
    task, max_steps = adapter.offline_task(rec)
    from bench_env.env.base import Observation

    page = object()
    init_obs = Observation(state=copy.deepcopy(START), route={"app": "notes", "path": "/"})
    adapter._episode = adapter._Episode(page, TickingEnv(edit(time=99)), task, rec, init_obs, max_steps)
    episode = {"stop_reason": "COMPLETE", "steps": 1, "answer": None}
    live = await adapter.reward(page, {**rec, "episode": episode})

    start = Bundle.from_snapshot("mobilegym", "start", await adapter.snapshot(page, start=True))
    end = Bundle.from_snapshot("mobilegym", "end", {**await adapter.snapshot(page), "episode": episode})
    assert end.sources["os"]["time"] == 100
    assert live["is_correct"] and await verify(rec, start, end) == live


@pytest.mark.parametrize("path", ['preferences["wifi.password"]', 'preferences.["wifi.password"]'])
async def test_an_expected_change_may_name_a_dotted_key_as_the_assertion_path_does(path):
    changed = {"source": "os", "path": path, "op": "eq", "expected": "x"}
    rec = record(["notes"], [changed], expected_changes=[f"os.{path}"])
    end = copy.deepcopy(START)
    end["os"]["preferences"] = {"wifi.password": "x"}
    start = Bundle.from_snapshot("mobilegym", "start", {"state": {**START, "os": {**START["os"], "preferences": {}}}})
    report = await verify(rec, start, Bundle.from_snapshot("mobilegym", "end", {"state": end}), Episode("COMPLETE", 1))
    assert report["reward"] == 1.0 and not report["unexpected_changes"]


async def test_each_reward_request_judges_the_page_afresh_and_the_end_bundle_is_the_last_one_judged():
    rec = record(["notes"], [{"source": "os", "path": "time", "op": "eq", "expected": 101}])
    adapter.MOBILEGYM_ROOT = ROOT
    task, max_steps = adapter.offline_task(rec)
    from bench_env.env.base import Observation

    page = object()
    init_obs = Observation(state=copy.deepcopy(START), route={"app": "notes", "path": "/"})
    adapter._episode = adapter._Episode(page, TickingEnv(edit(time=99)), task, rec, init_obs, max_steps)
    episode = {"stop_reason": "COMPLETE", "steps": 1, "answer": None}
    first = await adapter.reward(page, {**rec, "episode": episode})
    second = await adapter.reward(page, {**rec, "episode": episode})
    assert not first["is_correct"] and second["is_correct"]
    assert (await adapter.snapshot(page))["state"]["os"]["time"] == 101
