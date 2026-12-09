"""Two-app handoff: the parent's operand and app, sources in another app, and the built task at the gate."""

import json
import random

import pytest

from examples.experimental.cua_synth.fake import checks, set_ops
from examples.experimental.cua_synth.gate import run_gate
from examples.experimental.cua_synth.record import Provenance, TaskRecord
from examples.experimental.cua_synth.strategies.two_app_handoff import (
    TwoAppHandoff,
    handoff,
    operand,
    sources,
    touched_apps,
)
from tests.fast.examples.experimental.cua_synth.strategies.stub import WORLDS, OfficeSubstrate
from tests.fast.examples.experimental.cua_synth.strategies.test_dry_run import DRAFT_BODY, parent_record, write_jsonl

CTX = OfficeSubstrate().world_context("office-a")


def _draft(instruction="Set draft d1's body to 'meet at noon'.", value="meet at noon", **kw):
    return parent_record("office-a", instruction, path=DRAFT_BODY, value=value, **kw)


def test_the_operand_is_the_one_literal_the_parent_writes_that_the_world_lacks():
    assert operand(_draft(), CTX) == "meet at noon"
    assert operand(_draft("Set draft d1's body to hi.", value="hi"), CTX) is None  # "hi" is already d1's body
    assert operand(_draft("Set draft d1's body.", value="meet at noon"), CTX) is None  # not in the instruction


def test_a_parent_must_touch_exactly_one_app():
    assert touched_apps(_draft(), CTX) == ["mail"]
    both = _draft().model_copy(
        update={
            "verifier": checks(
                {"path": list(DRAFT_BODY), "equals": "meet at noon"}, {"path": ["crm", "contacts"], "unchanged": True}
            )
        }
    )
    assert touched_apps(both, CTX) == ["crm", "mail"]
    assert TwoAppHandoff(parents=[]).jobs({"office-a": CTX}) == []


def test_sources_are_another_apps_records_whose_value_shape_matches_the_operand():
    got = sources(CTX, "crm", _draft(), "meet at noon")
    assert {(s["record"], s["field"]) for s in got} == {("alice", "city"), ("bob", "city"), ("carol", "city")}
    assert {
        (s["record"], s["field"])
        for s in sources(CTX, "crm", _draft(value="555", instruction="Set it to 555."), "555")
    } == {(r, "phone") for r in ("alice", "bob", "carol")}


def test_parents_with_a_reset_or_from_held_out_or_ungated_records_give_no_jobs(tmp_path):
    reset = _draft().model_copy(update={"reset": {"x": 1}})
    ungated = _draft().model_copy(update={"gate": None})
    path = write_jsonl(tmp_path / "p.jsonl", [reset, ungated, _draft(split="held_out")])
    assert TwoAppHandoff(parents=path).jobs({"office-a": CTX}) == []


def _gate(cand):
    rec = TaskRecord.from_candidate(cand, substrate="fake", world_id="office-a", world_family="office", split="train",
                                    provenance=Provenance(strategy="two_app_handoff"))  # fmt: skip
    return run_gate(OfficeSubstrate(), rec)


def test_the_built_task_reads_a_and_writes_b_and_its_probes_keep_the_destination():
    src = next(s for s in sources(CTX, "crm", _draft(), "meet at noon") if s["record"] == "bob")
    cand = handoff(_draft(), "meet at noon", "crm", src)
    assert cand.instruction == "Set draft d1's body to 'the city of bob in crm'."
    assert src["value"] == WORLDS["office-a"][1]["crm"]["contacts"]["bob"]["city"]
    assert cand.oracle == set_ops((list(DRAFT_BODY), src["value"]))
    probes = {p.name: json.loads(p.script.source)[0] for p in cand.probes}
    assert probes["wrong_value_from_a"] == {"op": "set", "path": list(DRAFT_BODY), "value": src["wrong"]}
    assert probes["original_value"]["value"] == "meet at noon"
    assert _gate(cand).status == "admitted"


def test_the_built_probe_rejects_a_verifier_blind_to_the_written_value():
    src = sources(CTX, "crm", _draft(), "meet at noon")[0]
    blind = checks({"changed": True}, {"only_changed": [list(DRAFT_BODY)]})
    cand = handoff(_draft().model_copy(update={"verifier": blind}), "meet at noon", "crm", src)
    assert (_gate(cand).status, _gate(cand).reason) == ("rejected", "probe_not_zero:wrong_value_from_a")


def test_requests_build_candidates_and_a_pool_without_one_raises(tmp_path):
    sub = OfficeSubstrate()
    strategy = TwoAppHandoff(parents=write_jsonl(tmp_path / "p.jsonl", [_draft()]))
    office = [w for w in sub.list_worlds() if w.id == "office-a"]
    reqs = list(strategy.requests(sub, office, 3, random.Random(0)))
    assert {r.plan["source"]["record"] for r in reqs} == {"alice", "bob", "carol"} and all(
        r.messages == [] for r in reqs
    )
    with pytest.raises(ValueError, match="no train-world parent"):
        list(strategy.requests(sub, [w for w in sub.list_worlds() if w.id == "shop-a"], 1, random.Random(0)))
