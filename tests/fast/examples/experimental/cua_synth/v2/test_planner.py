"""Design §6: the planner picks the least-covered cell, skips held-out families, stops at the stuck and saturation
limits, freezes each try's seed before the explorer sees it, and resumes from its saved state."""

import json

import pytest
from examples.experimental.cua_synth.splits import assign_splits
from examples.experimental.cua_synth.substrate import World
from examples.experimental.cua_synth.v2.inventory import INVENTORY_DIR, Cell, Evidence, Inventory
from examples.experimental.cua_synth.v2.planner import COMPOUND_GOALS, DEPTHS, Planner, PlannerError, try_seed
from examples.experimental.cua_synth.v2.stub_desktop import stub


def _cell(app: str, op: str = "create", **kw) -> Cell:
    fields = {"family": app, "evidence": (Evidence(source="audit", ref=f"{app}:x"),), "added_in": 1, **kw}
    return Cell(substrate="mobilegym", app=app, app_name=app.title(), operation=op, **fields)


def _inv(*cells: Cell) -> Inventory:
    return Inventory(substrate="mobilegym", version=1, cells=cells)


SPLITS = {"notes": "train", "clock": "train", "sms": "train", "wechat": "held_out"}


def _open(tmp_path, inv=None, splits=SPLITS, **kw) -> Planner:
    inv = inv or _inv(_cell("notes"), _cell("clock"), _cell("sms"))
    return Planner.open(
        tmp_path / "state.json", [inv] if isinstance(inv, Inventory) else inv, splits, run_seed="r", **kw
    )


def _cells_of(planner: Planner, n: int) -> list[str]:
    return [planner.next_try()[0].cell_id for _ in range(n)]


def test_ties_go_to_the_app_with_fewest_tries_then_a_seeded_order(tmp_path):
    picked = _cells_of(_open(tmp_path), 4)
    assert sorted(picked[:3]) == [f"mobilegym/{a}/{a}/create" for a in ("clock", "notes", "sms")]
    assert picked[3] == picked[0]


def test_the_cell_with_fewest_accepted_distinct_workflows_goes_first(tmp_path):
    p = _open(tmp_path)
    picked = []
    # Each pick is closed with this outcome: an accepted signature, or None for a failure.
    for outcome in ["a", "a", None, "a", "b", "a", "x"]:
        t, _ = p.next_try()
        picked.append(t.cell_id.split("/")[1])
        p.fail(t.id, "x") if outcome is None else p.accept(t.id, outcome, "s")
    # A failed third app still beats cells with a workflow; a repeated signature in the second adds no workflow.
    first, second, third = picked[:3]
    assert picked == [first, second, third, third, first, second, second]


MOBILEGYM = Inventory.load(INVENTORY_DIR / "mobilegym.json")
ALL_TRAIN = {c.family: "train" for c in MOBILEGYM.cells}


@pytest.mark.parametrize("close", [False, True])
def test_fifty_tries_touch_every_app_twice_before_any_app_gets_a_third(tmp_path, close):
    p = Planner.open(tmp_path / "state.json", [MOBILEGYM], ALL_TRAIN, run_seed="r")
    per_app = dict.fromkeys({c.app for c in MOBILEGYM.cells}, 0)
    for _ in range(50):
        t, _ = p.next_try()
        app = t.cell_id.split("/")[2]
        per_app[app] += 1
        assert per_app[app] < 3 or min(per_app.values()) >= 2, (app, per_app)
        if close:
            p.fail(t.id, "x")
    assert min(per_app.values()) == 2 and max(per_app.values()) == 3


def test_ties_break_by_the_run_seed_not_the_cell_id(tmp_path):
    apps = ("alipay", "bilibili", "clock", "notes", "sms", "x")
    inv = _inv(*(_cell(a) for a in apps))
    splits = dict.fromkeys(apps, "train")
    orders = [
        [
            t.cell_id
            for t in (Planner.open(tmp_path / f"{s}.json", [inv], splits, run_seed=s).next_try()[0] for _ in apps)
        ]
        for s in ("r", "s")
    ]
    assert orders[0] != orders[1]
    assert sorted(orders[0]) == sorted(orders[1]) == [f"mobilegym/{a}/{a}/create" for a in apps]
    assert orders[0] != sorted(orders[0])


def test_held_out_families_are_never_picked(tmp_path):
    p = _open(tmp_path, _inv(_cell("notes"), _cell("wechat")))
    assert set(_cells_of(p, 5)) == {"mobilegym/notes/notes/create"}
    assert p.report()["not_supported"]["held_out"] == 1


def test_calc_and_vscode_are_skipped_when_the_split_holds_them_out(tmp_path):
    desktop = stub()
    splits = {c.family: "held_out" if c.family in ("calc", "vscode") else "train" for c in desktop.cells}
    p = Planner.open(tmp_path / "s.json", [desktop], splits, run_seed="r", allow_provisional=True)
    families = {p.next_try()[0].cell_id.split("/")[1] for _ in range(len(desktop.cells))}
    assert families == {"chrome", "gimp", "impress", "writer", "thunderbird", "vlc", "os", "text_editor"}


def test_a_policy_that_trains_on_calc_or_vscode_is_refused(tmp_path):
    desktop = stub()
    all_train = assign_splits(
        [World(id=c.family, family=c.family) for c in desktop.cells], held_out_fraction=0, seed="s"
    )
    with pytest.raises(PlannerError, match=r"\['calc', 'vscode'\] must stay held out"):
        Planner.open(tmp_path / "s.json", [desktop], all_train.families, run_seed="r", allow_provisional=True)


def _chrome_only() -> Inventory:
    return Inventory(substrate="desktop", version=1, cells=tuple(c for c in stub().cells if c.family == "chrome"))


def test_a_policy_that_trains_on_calc_is_refused_even_when_the_inventory_has_no_calc(tmp_path):
    with pytest.raises(PlannerError, match="must stay held out"):
        Planner.open(tmp_path / "s.json", [_chrome_only()], {"chrome": "train", "calc": "train"}, run_seed="r")


def test_a_reached_calc_operation_is_never_handed_out(tmp_path):
    splits = {"chrome": "train", "calc": "held_out"}
    p = Planner.open(tmp_path / "s.json", [_chrome_only()], splits, run_seed="r", allow_provisional=True)
    t, _ = p.next_try()
    p.add_operation(try_id=t.id, substrate="desktop", family="calc", app="calc", app_name="Calc", operation="edit")
    picked = {p.next_try()[0].cell_id.split("/")[1] for _ in range(8)}
    assert picked == {"chrome"}


def test_resume_rechecks_the_saved_policy_and_refuses_an_old_state(tmp_path):
    path = tmp_path / "s.json"
    splits = {"chrome": "train", "calc": "held_out"}
    Planner.open(path, [_chrome_only()], splits, run_seed="r")
    saved = json.loads(path.read_text())
    path.write_text(json.dumps({**saved, "splits": {**splits, "calc": "train"}}))
    with pytest.raises(PlannerError, match="must stay held out"):
        Planner.open(path, [_chrome_only()], {**splits, "calc": "train"}, run_seed="r")
    path.write_text(json.dumps({**saved, "schema_version": 1}))
    with pytest.raises(PlannerError, match="state version 1"):
        Planner.open(path, [_chrome_only()], splits, run_seed="r")


def test_a_family_missing_from_the_split_policy_refuses_the_planner(tmp_path):
    with pytest.raises(PlannerError, match="no split"):
        _open(tmp_path, _inv(_cell("gallery")))


def test_deferred_kinds_and_provisional_cells_are_not_handed_out(tmp_path):
    inv = _inv(_cell("notes"), _cell("clock", kind="query"), _cell("sms", basis="provisional", evidence=()))
    p = _open(tmp_path, inv)
    assert set(_cells_of(p, 4)) == {"mobilegym/notes/notes/create"}
    r = p.report()
    assert (r["supported"], r["not_supported"], r["provisional"]["cells"]) == (
        1,
        {"held_out": 0, "deferred": 1, "unlaunchable": 0},
        1,
    )


def test_provisional_cells_are_handed_out_to_a_probe_and_counted_apart(tmp_path):
    p = _open(tmp_path, _inv(_cell("sms", basis="provisional", evidence=())), allow_provisional=True)
    t, _ = p.next_try()
    assert t.cell_id == "mobilegym/sms/sms/create"
    p.fail(t.id, "x")
    r = p.report()
    assert (r["supported"], r["attempted"], r["provisional"]["attempted"]) == (0, 0, 1)


def _only(tmp_path, **kw) -> Planner:
    tmp_path.mkdir(parents=True, exist_ok=True)
    return _open(tmp_path, _inv(_cell("notes")), **kw)


NOTES = "mobilegym/notes/notes/create"


def test_four_failures_leave_a_cell_open_and_the_fifth_makes_it_stuck_until_released(tmp_path):
    p = _only(tmp_path)
    for _ in range(4):
        p.fail(p.next_try()[0].id, "empty diff")
    assert p.report()["stuck"] == []
    p.fail(p.next_try()[0].id, "empty diff")
    assert p.next_try() is None
    assert p.report()["stuck"] == [NOTES]
    p.release_stuck(NOTES)
    assert p.next_try() is not None


def test_a_pending_success_does_not_reopen_a_stuck_cell(tmp_path):
    p = _only(tmp_path)
    tries = [p.next_try()[0] for _ in range(6)]
    for t in tries[:5]:
        p.fail(t.id, "x")
    p.accept(tries[5].id, "sig", "added a todo")
    assert p.next_try() is None


def test_failures_count_in_the_order_tries_close(tmp_path):
    p = _only(tmp_path)
    tries = [p.next_try()[0] for _ in range(6)]
    p.accept(tries[5].id, "sig", "added a todo")
    for t in tries[:5]:
        p.fail(t.id, "x")
    assert p.next_try() is None


def test_an_accept_closed_between_failures_splits_them_whatever_the_issue_order(tmp_path):
    p = _only(tmp_path)
    tries = [p.next_try()[0] for _ in range(6)]
    for t in tries[:4]:
        p.fail(t.id, "x")
    p.accept(tries[5].id, "sig", "added a todo")
    p.fail(tries[4].id, "x")
    assert p.next_try() is not None


def test_an_accept_resets_the_failure_count(tmp_path):
    p = _only(tmp_path)
    for _ in range(4):
        p.fail(p.next_try()[0].id, "x")
    p.accept(p.next_try()[0].id, "sig", "added a todo")
    for _ in range(4):
        p.fail(p.next_try()[0].id, "x")
    assert p.next_try() is not None


def test_four_accepts_with_one_signature_leave_a_cell_open_and_the_fifth_saturates_it(tmp_path):
    p = _only(tmp_path)
    for i in range(4):
        p.accept(p.next_try()[0].id, "same", f"todo {i}")
    p.accept(p.next_try()[0].id, "other", "pinned")
    t, _ = p.next_try()
    p.accept(t.id, "same", "todo 5")
    assert p.next_try() is None
    assert p.report()["saturated"] == [NOTES]


def test_distinct_signatures_do_not_saturate(tmp_path):
    p = _only(tmp_path)
    for i in range(10):
        p.accept(p.next_try()[0].id, f"sig-{i}", "x")
    assert p.next_try() is not None


def _synthetic_run(p: Planner, n: int, labels: dict[str, str]) -> list[str]:
    """`n` tries, each admitted with a new signature and its app's label."""
    picked = []
    for _ in range(n):
        t, _ = p.next_try()
        app = t.cell_id.split("/")[2]
        picked.append(app)
        p.accept(t.id, f"{app}-{len(picked)}", "x", labels[app])
    return picked


EASY_NOTES = {"notes": "easy", "clock": "trainable", "sms": "reserve"}


def test_a_cell_with_two_admitted_tasks_all_easy_goes_behind_cells_with_signal(tmp_path):
    p = _open(tmp_path, _inv(_cell("notes"), _cell("clock")))
    picked = _synthetic_run(p, 10, EASY_NOTES)
    assert picked.count("notes") == 2 and picked[-1] == "clock"
    r = p.report()
    assert r["easy_only"] == ["mobilegym/notes/notes/create"]
    assert r["labels_by_cell"]["mobilegym/notes/notes/create"] == {"trainable": 0, "reserve": 0, "easy": 2}
    assert r["labels_by_cell"]["mobilegym/clock/clock/create"] == {"trainable": 8, "reserve": 0, "easy": 0}


def test_a_reserve_or_trainable_result_keeps_an_easy_cell_in_front(tmp_path):
    p = _open(tmp_path, _inv(_cell("notes"), _cell("sms")))
    assert _synthetic_run(p, 10, {**EASY_NOTES, "sms": "easy", "notes": "reserve"}).count("sms") == 2
    (tmp_path / "q").mkdir()
    q = _open(tmp_path / "q", _inv(_cell("notes"), _cell("sms")))
    for t in [q.next_try()[0] for _ in range(6)]:
        q.accept(t.id, t.id, "x", "reserve" if t.attempt == 0 and "notes" in t.cell_id else "easy")
    assert q.report()["easy_only"] == ["mobilegym/sms/sms/create"]


def test_an_easy_only_cell_is_still_handed_out_when_nothing_else_is_open(tmp_path):
    p = _only(tmp_path)
    _synthetic_run(p, 3, {"notes": "easy"})
    assert p.report()["easy_only"] == [NOTES]
    assert p.next_try()[0].cell_id == NOTES


def test_resume_keeps_the_label_feedback(tmp_path):
    (tmp_path / "whole").mkdir()
    whole = _open(tmp_path / "whole", _inv(_cell("notes"), _cell("clock")))
    expected = _synthetic_run(whole, 10, EASY_NOTES)
    first = _open(tmp_path, _inv(_cell("notes"), _cell("clock")))
    head = _synthetic_run(first, 5, EASY_NOTES)
    resumed = _open(tmp_path, _inv(_cell("notes"), _cell("clock")))
    assert resumed.report()["easy_only"] == ["mobilegym/notes/notes/create"]
    assert head + _synthetic_run(resumed, 5, EASY_NOTES) == expected


def test_a_label_is_one_of_an_admitted_tasks_and_relabel_takes_only_accepted_tries(tmp_path):
    p = _only(tmp_path)
    t = p.next_try()[0]
    with pytest.raises(PlannerError, match="not 'held'"):
        p.accept(t.id, "s", "x", "held")
    p.accept(t.id, "s", "x")
    p.relabel(t.id, "easy")
    assert (
        Planner.open(tmp_path / "state.json", [_inv(_cell("notes"))], SPLITS, run_seed="r").state.tries[0].label
        == "easy"
    )
    with pytest.raises(PlannerError, match="not None"):
        p.relabel(t.id, None)
    pending = p.next_try()[0]
    with pytest.raises(PlannerError, match="pending, not accepted"):
        p.relabel(pending.id, "easy")


LAUNCH = "setup:app_launch"


def _setup_fail(p: Planner, n: int, reason: str = LAUNCH) -> list[str]:
    picked = []
    for _ in range(n):
        t, _ = p.next_try()
        picked.append(t.cell_id)
        p.fail(t.id, reason)
    return picked


def test_three_setup_failures_in_a_row_make_the_cell_stuck_not_run_and_a_resume_keeps_it(tmp_path):
    p = _only(tmp_path)
    _setup_fail(p, 2)
    assert p.report()["stuck_not_run"] == {}
    _setup_fail(p, 1)
    assert p.next_try() is None
    assert p.report()["stuck_not_run"] == {NOTES: LAUNCH} and p.report()["stuck"] == []
    resumed = _open(tmp_path, _inv(_cell("notes")))
    assert resumed.next_try() is None and resumed.report()["stuck_not_run"] == {NOTES: LAUNCH}
    resumed.release_stuck(NOTES)
    assert resumed.next_try() is not None


def test_a_try_in_flight_that_succeeds_after_the_third_setup_failure_leaves_the_cell_stuck(tmp_path):
    p = _only(tmp_path)
    tries = [p.next_try()[0] for _ in range(4)]
    for t in tries[:3]:
        p.fail(t.id, LAUNCH)
    p.accept(tries[3].id, "s", "x")
    resumed = _open(tmp_path, _inv(_cell("notes")))
    assert resumed.next_try() is None and resumed.report()["stuck_not_run"] == {NOTES: LAUNCH}


def test_the_report_gives_the_setup_reason_of_a_cell_now_unlaunchable(tmp_path):
    inv = _inv(_cell("notes"))
    p = Planner.open(tmp_path / "s.json", [inv], SPLITS, run_seed="r")
    _setup_fail(p, 3)
    r = Planner.open(tmp_path / "s.json", [inv], SPLITS, run_seed="r", launchable=lambda c: False).report()
    assert r["cells"][NOTES]["status"] == "unlaunchable" and r["stuck_not_run"] == {NOTES: LAUNCH}


def test_a_setup_failure_is_the_apps_so_every_cell_of_the_app_stops_after_three(tmp_path):
    p = _open(tmp_path, _inv(*(_cell("os", op) for op in ("create", "edit", "delete", "settings")), _cell("notes")),
              splits={**SPLITS, "os": "train"})  # fmt: skip
    picked = []
    for _ in range(12):
        t, _ = p.next_try()
        picked.append(t.cell_id)
        p.fail(t.id, LAUNCH) if "/os/" in t.cell_id else p.accept(t.id, t.id, "x")
    assert sum("/os/" in c for c in picked) == 3
    assert set(p.report()["stuck_not_run"]) == {
        f"mobilegym/os/os/{op}" for op in ("create", "edit", "delete", "settings")
    }


def test_another_reason_or_an_accept_between_setup_failures_resets_the_count(tmp_path):
    p = _only(tmp_path)
    _setup_fail(p, 2)
    _setup_fail(p, 1, "setup:other")
    _setup_fail(p, 1)
    p.accept(p.next_try()[0].id, "s", "x")
    _setup_fail(p, 2)
    assert p.report()["stuck_not_run"] == {} and p.next_try() is not None


def test_a_cell_the_template_cannot_launch_is_never_handed_out(tmp_path):
    inv = _inv(_cell("notes"), _cell("clock"))
    p = Planner.open(tmp_path / "s.json", [inv], SPLITS, run_seed="r", launchable=lambda c: c.app != "clock")
    assert set(_cells_of(p, 3)) == {NOTES}
    r = p.report()
    assert r["cells"]["mobilegym/clock/clock/create"]["status"] == "unlaunchable"
    assert (r["supported"], r["not_supported"]["unlaunchable"]) == (1, 1)
    resumed = Planner.open(tmp_path / "s.json", [inv], SPLITS, run_seed="r", launchable=lambda c: c.app != "clock")
    assert resumed.next_try()[0].cell_id == NOTES


def test_the_explorer_refuses_desktop_apps_no_reset_launches():
    from examples.experimental.cua_synth.v2 import explore

    launchable = {c.app for c in stub().cells if explore.launchable(c)}
    assert launchable == set(explore.DESKTOP_APPS) and "os" not in launchable


def test_the_explorers_desktop_planner_never_hands_out_os(tmp_path):
    from examples.experimental.cua_synth.v2 import explore

    p = explore.open_planner(tmp_path, run_seed="r", inventory=INVENTORY_DIR / "desktop.json", allow_provisional=True)
    assert not any("/os/" in c for c in _cells_of(p, 40))
    assert p.report()["cells"]["desktop/os/os/create"]["status"] == "unlaunchable"


def test_the_seed_is_saved_before_the_try_is_returned(tmp_path):
    p = _only(tmp_path)
    t, brief = p.next_try()
    saved = json.loads((tmp_path / "state.json").read_text())["tries"]
    assert saved == [t.model_dump(mode="json")]
    assert t.seed == try_seed("r", t.cell_id, 0)
    assert brief.try_id == t.id


def test_seeds_differ_per_attempt_and_survive_resume_and_closing(tmp_path):
    p = _only(tmp_path)
    first, second = p.next_try()[0], p.next_try()[0]
    assert first.seed != second.seed
    p.fail(first.id, "x")
    resumed = _only(tmp_path)
    assert [t.seed for t in resumed.state.tries] == [first.seed, second.seed]
    assert resumed.brief(second.id).value_seeds == p.brief(second.id).value_seeds


def test_another_run_seed_gives_other_seeds(tmp_path):
    a = Planner.open(tmp_path / "a.json", [_inv(_cell("notes"))], SPLITS, run_seed="a").next_try()[0]
    b = Planner.open(tmp_path / "b.json", [_inv(_cell("notes"))], SPLITS, run_seed="b").next_try()[0]
    assert a.seed != b.seed


def test_resume_continues_and_refuses_other_inputs(tmp_path):
    p = _open(tmp_path)
    t, _ = p.next_try()
    p.accept(t.id, "s", "x")
    resumed = _open(tmp_path)
    assert resumed.report()["accepted"] == 1
    assert resumed.next_try()[0].id != t.id
    with pytest.raises(PlannerError, match="splits"):
        _open(tmp_path, splits={**SPLITS, "notes": "held_out"})
    with pytest.raises(PlannerError, match="base"):
        _open(tmp_path, _inv(_cell("notes"), _cell("clock")))


def test_a_resumed_run_picks_what_the_uninterrupted_run_picks(tmp_path):
    whole = Planner.open(tmp_path / "whole.json", [MOBILEGYM], ALL_TRAIN, run_seed="r")
    expected = _cells_of(whole, 30)
    first = Planner.open(tmp_path / "split.json", [MOBILEGYM], ALL_TRAIN, run_seed="r")
    head = _cells_of(first, 15)
    resumed = Planner.open(tmp_path / "split.json", [MOBILEGYM], ALL_TRAIN, run_seed="r")
    assert head + _cells_of(resumed, 15) == expected


def test_a_try_closes_once(tmp_path):
    p = _only(tmp_path)
    t, _ = p.next_try()
    p.fail(t.id, "x")
    with pytest.raises(PlannerError, match="already failed"):
        p.accept(t.id, "s", "x")


def test_an_operation_reached_outside_the_inventory_is_added_in_a_new_version(tmp_path):
    p = _only(tmp_path)
    t, _ = p.next_try()
    cell = p.add_operation(
        try_id=t.id, substrate="mobilegym", family="notes", app="notes", app_name="Notes", operation="delete"
    )
    inv = p.state.inventories["mobilegym"]
    assert (inv.version, cell.added_in, cell.evidence) == (2, 2, (Evidence(source="explorer", ref=t.id),))
    assert inv.history[-1].added == ("mobilegym/notes/notes/delete",)
    assert _only(tmp_path).state.inventories["mobilegym"].version == 2
    assert p.next_try()[1].wording == "in Notes, delete or remove something"
    again = p.add_operation(
        try_id=t.id, substrate="mobilegym", family="notes", app="notes", app_name="Notes", operation="delete"
    )
    assert again == cell and p.state.inventories["mobilegym"].version == 2


def test_a_probe_try_turns_a_provisional_cell_demonstrated(tmp_path):
    desktop = stub()
    splits = {c.family: "held_out" if c.family in ("calc", "vscode") else "train" for c in desktop.cells}
    p = Planner.open(tmp_path / "s.json", [desktop], splits, run_seed="r", allow_provisional=True)
    t, _ = p.next_try()
    family, op = t.cell_id.split("/")[1], t.cell_id.split("/")[3]
    cell = p.add_operation(try_id=t.id, substrate="desktop", family=family, app=family, app_name="x", operation=op)
    assert cell.basis == "demonstrated" and p.state.inventories["desktop"].history[-1].demonstrated == (t.cell_id,)


def test_the_report_keeps_supported_attempted_accepted_and_stuck_apart(tmp_path):
    p = _open(tmp_path, _inv(_cell("notes"), _cell("clock"), _cell("sms"), _cell("wechat")))
    clock, notes = p.next_try()[0], p.next_try()[0]
    p.accept(clock.id, "s", "x")
    p.fail(notes.id, "x")
    r = p.report()
    assert (r["supported"], r["attempted"], r["accepted"], r["stuck"]) == (3, 2, 1, [])
    assert r["tries"] == {"pending": 0, "accepted": 1, "failed": 1}


def test_the_brief_carries_the_cell_memory_values_and_a_capped_depth(tmp_path):
    p = _only(tmp_path)
    for i in range(12):
        p.accept(p.next_try()[0].id, f"s{i}", f"added todo {i}")
    _, brief = p.next_try()
    assert brief.wording == "in Notes, create something new"
    assert brief.memory == tuple(f"added todo {i}" for i in range(2, 12))
    assert len(set(brief.value_seeds)) == 3
    assert brief.depth_target == 12
    fresh = Planner.open(tmp_path / "fresh.json", [_inv(_cell("notes"))], SPLITS, run_seed="r", compound_share=0.0)
    assert fresh.next_try()[1].depth_target == 3


def test_the_memory_keeps_the_latest_accepts_in_the_order_they_closed(tmp_path):
    p = _only(tmp_path)
    first, second = p.next_try()[0], p.next_try()[0]
    p.accept(second.id, "s1", "accepted first")
    p.accept(first.id, "s2", "accepted second")
    assert p.next_try()[1].memory == ("accepted first", "accepted second")


def test_a_cell_asks_for_compound_changes_at_exactly_the_runs_share(tmp_path):
    p = _only(tmp_path / "half", compound_share=0.5)
    goals = [p.next_try()[1].goals for _ in range(10)]
    assert all(sum(g > 1 for g in goals[i : i + 2]) == 1 for i in range(0, 10, 2))
    assert {g for g in goals if g > 1} <= set(COMPOUND_GOALS)
    third = _only(tmp_path / "third", compound_share=1 / 3)
    assert sum(third.next_try()[1].goals > 1 for _ in range(9)) == 3
    assert {_only(tmp_path / "none", compound_share=0.0).next_try()[1].goals for _ in range(6)} == {1}


def test_a_compound_brief_is_one_depth_step_deeper_per_extra_change_and_keeps_its_goals(tmp_path):
    p = _only(tmp_path, compound_share=1.0)
    t, brief = p.next_try()
    assert brief.goals in COMPOUND_GOALS and brief.depth_target == DEPTHS[brief.goals - 1]
    assert p.brief(t.id).goals == brief.goals
    assert _only(tmp_path, compound_share=1.0).brief(t.id) == brief == _only(tmp_path).brief(t.id)
    with pytest.raises(PlannerError, match="compound_share"):
        _only(tmp_path, compound_share=0.5)


def test_a_state_saved_before_compound_tries_resumes_single_goal_unless_given_another_share(tmp_path):
    p = _only(tmp_path, compound_share=0.0)
    body = json.loads(p.path.read_text())
    del body["compound_share"]
    p.path.write_text(json.dumps(body))
    assert _only(tmp_path).next_try()[1].goals == 1
    assert _only(tmp_path, compound_share=0.0).state.compound_share == 0.0
    with pytest.raises(PlannerError, match="compound_share"):
        _only(tmp_path, compound_share=0.5)
