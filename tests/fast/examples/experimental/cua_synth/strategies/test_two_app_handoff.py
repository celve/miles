"""Two-app handoff: app pairs, required probes, and the gate rejecting read-blind and value-blind verifiers."""

import json
import random

import pytest

from examples.experimental.cua_synth.fake import FakeSubstrate, checks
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


def _gate(verifier: Script | None = None):
    cand = Candidate.model_validate(answer(PLAN, WORLDS["office-a"][1]))
    if verifier is not None:
        cand = cand.model_copy(update={"verifier": verifier})
    assert TwoAppHandoff().screen(None, cand) is None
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


def test_screen_requires_both_named_probes_with_their_kinds():
    cand = Candidate.model_validate(answer(PLAN, WORLDS["office-a"][1]))
    renamed = [
        p.model_copy(update={"name": "wrong_value"}) if p.name == "wrong_value_from_a" else p for p in cand.probes
    ]
    rekinded = [p.model_copy(update={"kind": "other"}) if p.name == "a_source_changed" else p for p in cand.probes]
    assert TwoAppHandoff().screen(None, cand.model_copy(update={"probes": renamed})) == "no_wrong_value_from_a_probe"
    assert TwoAppHandoff().screen(None, cand.model_copy(update={"probes": rekinded})) == "no_a_source_changed_probe"
    assert json.loads(cand.oracle.source) == [{"op": "set", "path": B, "value": "111"}]
