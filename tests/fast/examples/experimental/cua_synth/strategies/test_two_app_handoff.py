"""Two-app handoff: the fake's structural fill from another app, the model fallback, and the screen."""

import json
import random

import pytest

from examples.experimental.cua_synth.fake import FakeSubstrate, checks, instruction_for, set_ops
from examples.experimental.cua_synth.gate import run_gate
from examples.experimental.cua_synth.record import Candidate, Probe, Provenance, TaskRecord
from examples.experimental.cua_synth.strategies.two_app_handoff import TwoAppHandoff, sources, structural_handoffs
from tests.fast.examples.experimental.cua_synth.strategies.stub import WORLDS, OfficeSubstrate
from tests.fast.examples.experimental.cua_synth.strategies.test_dry_run import DRAFT_BODY, parent_record

SUB = OfficeSubstrate()
CTX = SUB.world_context("office-a")
CITIES = {n: r["city"] for n, r in WORLDS["office-a"][1]["crm"]["contacts"].items()}


def _draft(instruction=None, path=DRAFT_BODY, value="meet at noon"):
    return parent_record("office-a", instruction, path=path, value=value)


def _templated(parent):
    return parent.model_copy(update={"instruction": instruction_for(json.loads(parent.oracle.source))})


def test_sources_are_another_apps_records_whose_value_shape_matches():
    assert {(s["record"], s["field"]) for s in sources(CTX, "crm", "meet at noon")} == {(n, "city") for n in CITIES}
    assert {s["field"] for s in sources(CTX, "crm", "555")} == {"phone"}


def test_the_fill_reads_a_real_value_of_app_a_and_keeps_the_b_destination():
    built = structural_handoffs(SUB, CTX, _draft())
    assert {plan["source"]["record"] for plan, _ in built} == set(CITIES)
    plan, cand = next(b for b in built if b[0]["source"]["record"] == "bob")
    assert cand.instruction == 'Set ["mail", "drafts", "d1", "body"] to the city of bob in crm.'
    assert cand.oracle == set_ops((list(DRAFT_BODY), CITIES["bob"]))
    probes = {p.name: json.loads(p.script.source)[0] for p in cand.probes}
    assert probes["wrong_value_from_a"] == {"op": "set", "path": list(DRAFT_BODY), "value": plan["source"]["wrong"]}
    assert probes["original_value"]["value"] == "meet at noon"


def test_a_destination_record_missing_from_the_shown_state_is_kept_not_taken_for_the_operand():
    welcome = ["mail", "drafts", "welcome", "body"]
    built = structural_handoffs(SUB, CTX, _draft(path=welcome, value="sent"))
    assert built and all(json.loads(c.oracle.source)[0]["path"] == welcome for _, c in built)
    assert all(json.loads(p.script.source)[0]["path"] == welcome for _, c in built for p in c.probes)


def test_a_parent_touching_both_apps_or_with_a_reset_gives_no_structural_handoff():
    oracle = set_ops((list(DRAFT_BODY), "meet at noon"), (["crm", "contacts", "bob", "city"], "x"))
    both = _templated(_draft().model_copy(update={"oracle": oracle}))
    assert {s.kind for s in SUB.slots(both)} >= {"value"} and structural_handoffs(SUB, CTX, both) == []
    assert structural_handoffs(SUB, CTX, _draft().model_copy(update={"reset": {"x": 1}})) == []


def _gate(cand):
    rec = TaskRecord.from_candidate(cand, substrate="fake", world_id="office-a", world_family="office", split="train",
                                    provenance=Provenance(strategy="two_app_handoff"))  # fmt: skip
    return run_gate(OfficeSubstrate(), rec)


def test_the_built_probe_admits_a_bound_verifier_and_rejects_a_value_blind_one():
    _, cand = structural_handoffs(SUB, CTX, _draft())[0]
    assert _gate(cand).status == "admitted"
    blind = structural_handoffs(
        SUB,
        CTX,
        _draft().model_copy(update={"verifier": checks({"changed": True}, {"only_changed": [list(DRAFT_BODY)]})}),
    )
    assert blind == []  # the fill finds no verifier condition bound to the value, so nothing is built


def test_without_a_structural_parent_the_model_writes_each_app_pair(tmp_path):
    reqs = list(
        TwoAppHandoff().requests(SUB, [w for w in SUB.list_worlds() if w.id == "office-a"], 2, random.Random(0))
    )
    assert sorted((r.plan["read_app"], r.plan["write_app"], r.binding) for r in reqs) == [
        ("crm", "mail", "model"),
        ("mail", "crm", "model"),
    ]
    with pytest.raises(ValueError, match="two or more apps"):
        list(TwoAppHandoff().requests(FakeSubstrate(), FakeSubstrate().list_worlds(), 1, random.Random(0)))


def test_the_screen_wants_two_named_apps_and_a_wrong_value_probe():
    strategy = TwoAppHandoff()
    req = next(strategy.requests(SUB, [w for w in SUB.list_worlds() if w.id == "office-a"], 1, random.Random(0)))
    probe = Probe(name="p", kind="wrong_value", script=set_ops())
    cand = Candidate(
        instruction="Copy alice's city in crm into the mail draft.",
        verifier=checks(),
        oracle=set_ops(),
        probes=[probe],
    )
    assert strategy.screen(req, cand) is None
    assert (
        strategy.screen(req, cand.model_copy(update={"instruction": "Copy alice's city into the draft."}))
        == "fewer_than_two_apps"
    )
    assert (
        strategy.screen(req, cand.model_copy(update={"probes": [probe.model_copy(update={"kind": "partial"})]}))
        == "no_wrong_value_probe"
    )


def test_a_source_app_is_read_only_from_its_own_state():
    class Nested(OfficeSubstrate):
        def __init__(self):
            super().__init__()
            self.worlds = {"office-a": ("office", {"crm": {}, "mail": {
                "drafts": {"d1": {"to": "x@a.org", "body": "hi"}, "d2": {"to": "y@b.org", "body": "yo"}},
                "crm": {"alice": {"phone": "111"}, "bob": {"phone": "222"}},
            }})}  # fmt: skip

    sub = Nested()
    ctx = sub.world_context("office-a")
    assert sources(ctx, "crm", "555") == []
    assert structural_handoffs(sub, ctx, _draft(value="555")) == []


def test_an_alias_shared_by_two_apps_names_neither():
    class Twin(OfficeSubstrate):
        def world_context(self, world_id):
            return super().world_context(world_id).model_copy(update={"apps": ["mcp:calendar", "web:calendar"]})

    sub, strategy = Twin(), TwoAppHandoff()
    req = next(strategy.requests(sub, [w for w in sub.list_worlds() if w.id == "office-a"], 1, random.Random(0)))
    cand = Candidate(instruction="Set the Calendar timezone to UTC.", verifier=checks(), oracle=set_ops(),
                     probes=[Probe(name="p", kind="wrong_value", script=set_ops())])  # fmt: skip
    assert strategy.screen(req, cand) == "fewer_than_two_apps"
    assert (
        strategy.screen(req, cand.model_copy(update={"instruction": "Copy mcp:calendar's zone to web:calendar."}))
        is None
    )


def test_a_record_id_in_two_collections_of_the_read_app_is_not_a_source():
    class TwoLists(OfficeSubstrate):
        def __init__(self):
            super().__init__()
            people = lambda a, b: {"mira": {"phone": a}, "zora": {"phone": b}}  # noqa: E731
            self.worlds = {"office-a": ("office", {"crm": {"contacts": people("111", "222"), "leads": {**people("333", "444"), "omar": {"phone": "555"}}},
                                                   "mail": WORLDS["office-a"][1]["mail"]})}  # fmt: skip

    ctx = TwoLists().world_context("office-a")
    assert {s["record"] for s in sources(ctx, "crm", "999")} == {"omar"}


def test_a_delete_in_another_app_counts_as_a_write_there():
    parent = _draft()
    ops = [*json.loads(parent.oracle.source), {"op": "delete", "path": ["crm", "contacts", "carol"]}]
    both = _templated(
        parent.model_copy(update={"oracle": parent.oracle.model_copy(update={"source": json.dumps(ops)})})
    )
    assert {s.app for s in SUB.slots(both) if s.kind == "write"} == {"mail", "crm"} and "value" in {
        s.kind for s in SUB.slots(both)
    }
    assert structural_handoffs(SUB, CTX, both) == []


def test_one_mention_inside_a_longer_app_id_names_one_app():
    class Prefixed(OfficeSubstrate):
        def world_context(self, world_id):
            return super().world_context(world_id).model_copy(update={"apps": ["calendar", "web:calendar"]})

    sub, strategy = Prefixed(), TwoAppHandoff()
    req = next(strategy.requests(sub, [w for w in sub.list_worlds() if w.id == "office-a"], 1, random.Random(0)))
    cand = Candidate(instruction="Set the web:calendar timezone to UTC.", verifier=checks(), oracle=set_ops(),
                     probes=[Probe(name="p", kind="wrong_value", script=set_ops())])  # fmt: skip
    assert strategy.screen(req, cand) == "fewer_than_two_apps"


def test_a_record_id_also_in_a_singleton_collection_of_the_read_app_is_not_a_source():
    class Singleton(OfficeSubstrate):
        def __init__(self):
            super().__init__()
            crm = {
                "contacts": {"mira": {"phone": "111"}, "zora": {"phone": "222"}},
                "leads": {"mira": {"phone": "333"}},
            }
            self.worlds = {"office-a": ("office", {"crm": crm, "mail": WORLDS["office-a"][1]["mail"]})}

    assert {s["record"] for s in sources(Singleton().world_context("office-a"), "crm", "999")} == {"zora"}


def test_a_free_text_parent_gets_no_structural_handoff():
    label = ["mail", "drafts", "d1", "label"]
    parent = _draft("Copy the subject of the Mail draft labeled 555 into its reply.", path=label, value="555")
    assert {s.kind for s in SUB.slots(parent)} == {"write"} and structural_handoffs(SUB, CTX, parent) == []
