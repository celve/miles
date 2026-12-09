"""Two-app handoff: sources picked from A's state, filled templates, and the built wrong-value probe at the gate."""

import random

import pytest

from examples.experimental.cua_synth.fake import FakeSubstrate, checks, set_ops
from examples.experimental.cua_synth.gate import run_gate
from examples.experimental.cua_synth.record import Candidate, Provenance, TaskRecord
from examples.experimental.cua_synth.strategies.common import read_plan
from examples.experimental.cua_synth.strategies.two_app_handoff import TwoAppHandoff, sources
from tests.fast.examples.experimental.cua_synth.strategies.stub import WORLDS, OfficeSubstrate, answer

B = ["mail", "drafts", "d1", "to"]


def _request(strategy, record="alice", field="phone"):
    sub = OfficeSubstrate()
    office = [w for w in sub.list_worlds() if w.id == "office-a"]
    reqs = strategy.requests(sub, office, 40, random.Random(0))
    return next(
        r for r in reqs
        if r.plan["read_app"] == "crm" and (r.plan["source"]["record"], r.plan["source"]["field"]) == (record, field)
    )  # fmt: skip


def test_sources_are_records_in_the_read_app_with_a_sibling_value():
    got = sources(OfficeSubstrate().world_context("office-a"), "crm")
    assert {(s["record"], s["field"]) for s in got} == {
        (r, f) for r in ("alice", "bob", "carol") for f in ("phone", "city")
    }
    assert next(s for s in got if s["record"] == "alice" and s["field"] == "phone")["wrong"] == "222"


def test_the_prompt_names_the_source_but_the_plan_line_hides_its_values():
    req = _request(TwoAppHandoff())
    shown = read_plan(req.messages[-1]["content"])
    assert shown["source"] == {"collection": ["start_state", "crm", "contacts"], "record": "alice", "field": "phone"}
    assert (req.plan["source"]["value"], req.plan["source"]["wrong"]) == ("111", "222")


def test_a_pool_without_a_two_app_world_raises():
    sub = FakeSubstrate()
    with pytest.raises(ValueError, match="two apps"):
        list(TwoAppHandoff().requests(sub, sub.list_worlds(), 1, random.Random(0)))


def _screened(update=None):
    strategy = TwoAppHandoff()
    req = _request(strategy)
    cand = Candidate.model_validate({**answer(req.plan, WORLDS["office-a"][1]), **(update or {})})
    return strategy.screen(req, cand)


def test_screen_fills_the_value_and_builds_the_wrong_value_probe_from_the_oracle():
    cand = _screened()
    assert cand.oracle == set_ops((B, "111")) and '"equals": "111"' in cand.verifier.source
    wrong = cand.probes[-1]
    assert (wrong.name, wrong.kind, wrong.script) == ("wrong_value_from_a", "wrong_value", set_ops((B, "222")))


def test_screen_rejects_a_literal_value_a_stated_value_or_an_unnamed_source():
    assert _screened({"oracle": set_ops((B, "111")).model_dump()}) == "no_value_placeholder"
    assert _screened({"instruction": "Copy alice's phone, 111, into the draft."}) == "instruction_states_value"
    assert _screened({"instruction": "Copy the phone into the draft."}) == "source_record_unnamed"


def _gate(verifier=None):
    cand = _screened({"verifier": verifier.model_dump()} if verifier else None)
    rec = TaskRecord.from_candidate(cand, substrate="fake", world_id="office-a", world_family="office", split="train",
                                    provenance=Provenance(strategy="two_app_handoff"))  # fmt: skip
    return run_gate(OfficeSubstrate(), rec)


def test_the_gate_admits_a_verifier_bound_to_the_source_value():
    assert _gate().status == "admitted"


def test_the_built_probe_rejects_a_value_blind_verifier():
    result = _gate(checks({"path": ["crm", "contacts", "alice", "phone"], "equals": "{{VALUE}}"}, {"changed": True}))
    assert (result.status, result.reason) == ("rejected", "probe_not_zero:wrong_value_from_a")
