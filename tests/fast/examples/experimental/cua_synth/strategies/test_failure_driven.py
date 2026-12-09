"""Failure-driven generation: first deviation, jobs from recorded trajectories, prompts and the screen."""

import random
from pathlib import Path

import pytest

from examples.experimental.cua_synth.fake import checks, set_ops
from examples.experimental.cua_synth.record import Candidate, Probe
from examples.experimental.cua_synth.strategies.failure_driven import FailureDriven, first_deviation
from examples.experimental.cua_synth.strategies.trajectory import OutcomeCheck, Step, Trajectory, convert
from examples.experimental.cua_synth.substrate import World
from tests.fast.examples.experimental.cua_synth.strategies.stub import OfficeSubstrate
from tests.fast.examples.experimental.cua_synth.strategies.test_dry_run import trajectories

FIXTURES = Path(__file__).parent / "fixtures"


def _t(success, steps=(), checks=()):
    return Trajectory(
        id=f"x{success}{len(steps)}", source="t", world_id="w", task_id="k", success=success,
        steps=[Step(action=a) for a in steps], checks=[OutcomeCheck(name=n, passed=p) for n, p in checks],
    )  # fmt: skip


def test_first_deviation_prefers_steps_then_checks():
    failed = _t(False, ["open", "Click  Pear", "type 0"], [("opened", True), ("stock", False)])
    ok = _t(True, ["open", "click pear", "type 5"])
    assert first_deviation(failed, [ok]) == {
        "kind": "step", "step": 2, "learner": "type 0", "reference": "type 5", "reference_id": ok.id,
    }  # fmt: skip
    assert first_deviation(failed, [_t(True, ["close"])])["kind"] == "check"
    assert first_deviation(failed, [])["reached"] == ["opened"]
    assert first_deviation(_t(False, checks=[("a", False), ("b", True)]), []) == {
        "kind": "check", "reached": ["b"], "failed": {"name": "a", "passed": False, "expected": None, "actual": None},
    }  # fmt: skip
    assert first_deviation(_t(False, checks=[("a", False)]), []) is None


def test_jobs_from_recorded_mobilegym_eval_rows(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text(
        "".join(
            t.model_dump_json() + "\n"
            for t in convert("mobilegym-eval", [FIXTURES / "mobilegym_eval_train_i29.jsonl"], {})
        )
    )
    jobs = FailureDriven(trajectories=str(path)).jobs([World(id="calendar", family="calendar")])
    assert [j["mode"] for j in jobs].count("intermediate") == 1
    assert [j["mode"] for j in jobs].count("compose") == 10  # 5 solved tasks, 10 pairs
    assert all(j["world_id"] == "calendar" for j in jobs)


def test_requests_carry_the_deviation_and_sources_into_the_prompt(tmp_path):
    sub = OfficeSubstrate()
    strategy = FailureDriven(trajectories=trajectories(tmp_path))
    train = [w for w in sub.list_worlds() if w.id != "vault-a"]
    reqs = list(strategy.requests(sub, train, 4, random.Random(0)))
    by_mode = {r.plan["mode"]: r for r in reqs}
    assert set(by_mode) == {"intermediate", "compose"} and {r.world_id for r in reqs} <= {"office-a", "shop-a"}
    shop = next(r for r in reqs if r.world_id == "shop-a")
    assert "'type 0' where the successful run did 'type 5'" in shop.messages[-1]["content"]
    assert by_mode["compose"].parent_task == "t1+t2"
    with pytest.raises(ValueError, match="unknown failure_driven modes"):
        FailureDriven(trajectories=trajectories(tmp_path), modes=["invent"])


def test_no_usable_trajectory_raises(tmp_path):
    sub = OfficeSubstrate()
    with pytest.raises(ValueError, match="no usable failure"):
        list(
            FailureDriven(trajectories=trajectories(tmp_path)).requests(
                sub, [World(id="none", family="x")], 1, random.Random(0)
            )
        )


def test_screen(tmp_path):
    sub = OfficeSubstrate()
    strategy = FailureDriven(trajectories=trajectories(tmp_path))
    reqs = {
        r.plan["mode"]: r
        for r in strategy.requests(sub, [w for w in sub.list_worlds() if w.id == "office-a"], 4, random.Random(0))
    }
    cand = Candidate(instruction="Call.", verifier=checks(), oracle=set_ops(),
                     probes=[Probe(name="p", kind="wrong_value", script=set_ops())])  # fmt: skip
    assert strategy.screen(reqs["compose"], cand) == "no_partial_probe"
    assert (
        strategy.screen(
            reqs["compose"],
            cand.model_copy(update={"probes": [cand.probes[0].model_copy(update={"kind": "partial"})]}),
        )
        is None
    )
    assert strategy.screen(reqs["intermediate"], cand) is None
    assert (
        strategy.screen(reqs["intermediate"], cand.model_copy(update={"instruction": "Call then mail."}))
        == "unchanged_parent"
    )
