"""Two-app handoff: app pairs, required probes, and the gate rejecting read-blind and value-blind verifiers."""

import json
import random

import pytest

from examples.experimental.cua_synth.fake import FakeSubstrate, checks, set_ops
from examples.experimental.cua_synth.gate import run_gate
from examples.experimental.cua_synth.record import Candidate, Provenance, Script, TaskRecord
from examples.experimental.cua_synth.strategies.common import read_plan
from examples.experimental.cua_synth.strategies.two_app_handoff import TwoAppHandoff
from tests.fast.examples.experimental.cua_synth.strategies.stub import WORLDS, OfficeSubstrate, answer

PLAN = {"world_id": "office-a", "read_app": "crm", "write_app": "mail"}
B, A = ["mail", "drafts", "d1", "to"], ["crm", "contacts", "alice", "phone"]


def test_requests_cover_both_directions_of_every_multi_app_world():
    sub = OfficeSubstrate()
    reqs = list(
        TwoAppHandoff().requests(sub, [w for w in sub.list_worlds() if w.id != "vault-a"], 2, random.Random(0))
    )
    assert sorted((r.plan["read_app"], r.plan["write_app"]) for r in reqs) == [("crm", "mail"), ("mail", "crm")]
    prompt = reqs[0].messages[-1]["content"]
    assert read_plan(prompt) == reqs[0].plan and '"wrong_value_from_a"' in prompt and '"a_source_changed"' in prompt


def test_a_pool_of_single_app_worlds_raises():
    sub = FakeSubstrate()
    with pytest.raises(ValueError, match="two or more apps"):
        list(TwoAppHandoff().requests(sub, sub.list_worlds(), 1, random.Random(0)))


def _screen(cand: Candidate):
    strategy, sub = TwoAppHandoff(), OfficeSubstrate()
    office = [w for w in sub.list_worlds() if w.id == "office-a"]
    req = next(r for r in strategy.requests(sub, office, 2, random.Random(0)) if r.plan == PLAN)
    return strategy.screen(req, cand)


def _good() -> Candidate:
    return Candidate.model_validate(answer(PLAN, WORLDS["office-a"][1]))


def _gate(verifier: Script | None = None):
    cand = _good()
    if verifier is not None:
        cand = cand.model_copy(update={"verifier": verifier})
    assert _screen(cand) is None
    rec = TaskRecord.from_candidate(cand, substrate="fake", world_id="office-a", world_family="office", split="train",
                                    provenance=Provenance(strategy="two_app_handoff"))  # fmt: skip
    return run_gate(OfficeSubstrate(), rec)


def test_the_gate_admits_a_verifier_that_checks_read_and_write():
    assert _gate().status == "admitted"


@pytest.mark.parametrize(
    "verifier, failing_probe",
    [
        (checks({"path": B, "equals": "111"}), "a_source_changed"),
        (checks({"path": B, "equals": "111"}, {"only_changed": [B, A]}), "a_source_changed"),
        (checks({"changed": True}, {"path": A, "unchanged": True}, {"only_changed": [B]}), "wrong_value_from_a"),
    ],
    ids=["write_only", "allows_a_edit", "value_blind"],
)
def test_the_required_probes_reject_read_blind_and_value_blind_verifiers(verifier, failing_probe):
    result = _gate(verifier)
    assert (result.status, result.reason) == ("rejected", f"probe_not_zero:{failing_probe}")


def _with_probe(cand: Candidate, which: str, **update) -> Candidate:
    return cand.model_copy(
        update={"probes": [p.model_copy(update=update) if p.name == which else p for p in cand.probes]}
    )


def test_screen_checks_each_required_probe_by_name_kind_and_script():
    good = _good()
    assert json.loads(good.oracle.source) == [{"op": "set", "path": B, "value": "111"}]
    cases = {
        "no_wrong_value_from_a_probe": _with_probe(good, "wrong_value_from_a", name="wrong_value"),
        "no_a_source_changed_probe": _with_probe(good, "a_source_changed", kind="other"),
        "a_source_changed_not_oracle_plus_edit": _with_probe(good, "a_source_changed", script=set_ops((A, "x"))),
        "wrong_value_from_a_not_a_value_swap": _with_probe(good, "wrong_value_from_a", script=set_ops((B, "made-up"))),
    }
    for cause, cand in cases.items():
        assert _screen(cand) == cause
    assert (
        _screen(_with_probe(good, "a_source_changed", script=set_ops((B, "111"))))
        == "a_source_changed_not_oracle_plus_edit"
    )
