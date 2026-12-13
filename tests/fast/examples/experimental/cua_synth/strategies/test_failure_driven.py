"""Failure-driven generation: first deviation, jobs from recorded trajectories, prompts and the screen."""

import random
from pathlib import Path

import pytest

from examples.experimental.cua_synth.fake import checks, set_ops
from examples.experimental.cua_synth.record import Candidate, Probe
from examples.experimental.cua_synth.strategies.failure_driven import FailureDriven, first_deviation, partial_outcome
from examples.experimental.cua_synth.strategies.trajectory import OutcomeCheck, Step, Trajectory, convert, load_catalog
from examples.experimental.cua_synth.substrate import World
from tests.fast.examples.experimental.cua_synth.strategies.stub import OfficeSubstrate
from tests.fast.examples.experimental.cua_synth.strategies.test_dry_run import catalog, trajectories

FIXTURES = Path(__file__).parent / "fixtures"
TASK_MAP = str(FIXTURES / "browser_page_tasks_subset.jsonl")


def _t(success, steps=(), checks=(), world="w", tid=None):
    return Trajectory(
        id=tid or f"{world}{success}{len(steps)}", source="t", world_id=world, task_id="k", success=success,
        steps=[Step(action=a) for a in steps], checks=[OutcomeCheck(name=n, passed=p) for n, p in checks],
    )  # fmt: skip


def test_first_deviation_compares_steps_only_with_successes_on_the_same_world_and_task():
    failed = _t(False, ["open", "click pear", "type 0"])
    ok, other_world = _t(True, ["open", "click pear", "type 5"]), _t(True, ["open", "x"], world="v")
    assert first_deviation(failed, [other_world, ok]) == {
        "kind": "step", "step": 2, "learner": "type 0", "reference": "type 5", "reference_id": ok.id,
    }  # fmt: skip
    assert first_deviation(failed, [other_world]) is None
    assert first_deviation(failed, [_t(True, ["close"])]) is None


def test_a_typed_value_differing_only_in_case_is_the_deviation():
    failed = _t(False, ["open", 'type "secret"', "click cancel"])
    ok = _t(True, ["open", 'type "Secret"', "click save"])
    assert first_deviation(failed, [ok])["step"] == 1


def test_partial_outcome_names_met_and_missed_checks_without_bookkeeping():
    assert partial_outcome(_t(False, checks=[("a", False), ("b", True)])) == {
        "kind": "outcome", "reached": ["b"], "missed": [{"name": "a", "passed": False}],
    }  # fmt: skip
    assert partial_outcome(_t(False, checks=[("answer_sheet.total", False), ("answer_sheet.submitted", True)])) is None
    assert partial_outcome(_t(False, checks=[("a", False)])) is None


def _converted(tmp_path):
    path = tmp_path / "t.jsonl"
    rows, _ = convert(
        "mobilegym-eval",
        [FIXTURES / "mobilegym_eval_train_i29.jsonl"],
        load_catalog(TASK_MAP),
    )
    path.write_text("".join(t.model_dump_json() + "\n" for t in rows))
    return str(path)


def test_jobs_from_recorded_mobilegym_eval_rows(tmp_path):
    strategy = FailureDriven(trajectories=_converted(tmp_path), catalog=TASK_MAP)
    calendar = strategy.jobs([World(id="calendar", family="calendar")])
    assert [j["mode"] for j in calendar] == ["compose"] * 10  # 5 solved tasks; the one partial row only submitted
    (reddit,) = strategy.jobs([World(id="reddit", family="reddit")])
    assert reddit["deviation"] == {
        "kind": "outcome",
        "reached": ["settings.showNSFW"],
        "missed": [{"name": "settings.blurNSFW", "passed": False, "expected": False, "actual": True}],
    }


def test_repeated_trajectory_ids_are_refused(tmp_path):
    path = _converted(tmp_path)
    with pytest.raises(ValueError, match="repeat"):
        FailureDriven(trajectories=[path, path], catalog=TASK_MAP)


def test_requests_carry_the_deviation_and_sources_into_the_prompt(tmp_path):
    sub = OfficeSubstrate()
    strategy = FailureDriven(trajectories=trajectories(tmp_path), catalog=catalog(tmp_path))
    train = [w for w in sub.list_worlds() if w.id != "vault-a"]
    reqs = list(strategy.requests(sub, train, 4, random.Random(0)))
    by_mode = {r.plan["mode"]: r for r in reqs}
    assert set(by_mode) == {"intermediate", "compose"} and {r.world_id for r in reqs} <= {"office-a", "shop-a"}
    shop = next(r for r in reqs if r.world_id == "shop-a")
    assert "'type 0' where the successful run did 'type 5'" in shop.messages[-1]["content"]
    assert by_mode["compose"].parent_task == "t1+t2"
    with pytest.raises(ValueError, match="unknown failure_driven modes"):
        FailureDriven(trajectories=trajectories(tmp_path), catalog=catalog(tmp_path), modes=["invent"])


def test_no_usable_trajectory_raises(tmp_path):
    sub = OfficeSubstrate()
    with pytest.raises(ValueError, match="no usable failure"):
        list(
            FailureDriven(trajectories=trajectories(tmp_path), catalog=catalog(tmp_path)).requests(
                sub, [World(id="none", family="x")], 1, random.Random(0)
            )
        )


def test_screen(tmp_path):
    sub = OfficeSubstrate()
    strategy = FailureDriven(trajectories=trajectories(tmp_path), catalog=catalog(tmp_path))
    reqs = {
        r.plan["mode"]: r
        for r in strategy.requests(sub, [w for w in sub.list_worlds() if w.id == "office-a"], 4, random.Random(0))
    }
    cand = Candidate(instruction="Call.", verifier=checks(), oracle=set_ops(),
                     probes=[Probe(name="p", kind="wrong_value", script=set_ops())])  # fmt: skip
    assert strategy.screen(reqs["compose"], cand) == "no_partial_probe"
    partial = cand.model_copy(update={"probes": [cand.probes[0].model_copy(update={"kind": "partial"})]})
    assert strategy.screen(reqs["compose"], partial) is None
    assert strategy.screen(reqs["intermediate"], cand) is None
    assert (
        strategy.screen(reqs["intermediate"], cand.model_copy(update={"instruction": "Call then mail."}))
        == "unchanged_parent"
    )


def test_normalized_trajectories_outside_the_train_task_map_are_never_used(tmp_path):
    held_out = Trajectory(id="h", source="legacy", world_id="calendar", task_id="calendar.HeldOutTask", success=False,
                          instruction="SECRET held-out task", checks=[OutcomeCheck(name="a", passed=True), OutcomeCheck(name="b", passed=False)])  # fmt: skip
    moved = held_out.model_copy(update={"id": "m", "task_id": "calendar.CreateEvent", "world_id": "alipay"})
    path = tmp_path / "legacy.jsonl"
    path.write_text(held_out.model_dump_json() + "\n" + moved.model_dump_json() + "\n")
    assert (
        FailureDriven(trajectories=str(path), catalog=TASK_MAP).jobs(
            [World(id=w, family=w) for w in ("calendar", "alipay")]
        )
        == []
    )
