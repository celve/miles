"""Parameter variation: record discovery, the literal rebind, and which parents qualify."""

import random

import pytest

from examples.experimental.cua_synth.fake import FakeSubstrate, checks, set_ops
from examples.experimental.cua_synth.record import Candidate, Probe, Provenance, TaskRecord
from examples.experimental.cua_synth.strategies.common import entity_sets, substitute
from examples.experimental.cua_synth.strategies.parameter_variation import ParameterVariation, rebind, rebinds

ALICE = ["contacts", "alice", "phone"]


def _parent(split="train", instruction="Change Alice's phone to 555.", oracle=None, world="crm-a"):
    cand = Candidate(
        instruction=instruction,
        verifier=checks({"path": ALICE, "equals": "555"}, {"only_changed": [ALICE]}),
        oracle=oracle or set_ops((ALICE, "555")),
        probes=[Probe(name="typo", kind="wrong_value", script=set_ops((ALICE, "556")))],
    )
    return TaskRecord.from_candidate(cand, substrate="fake", world_id=world, world_family="crm", split=split,
                                     provenance=Provenance(strategy="zero_shot"))  # fmt: skip


def _write(tmp_path, *records):
    path = tmp_path / "parents.jsonl"
    path.write_text("".join(r.model_dump_json() + "\n" for r in records))
    return str(path)


def test_entity_sets_find_record_dicts_and_keyed_record_lists_but_not_apps():
    state = {
        "contacts": {"alice": {"phone": "1"}, "bob": {"phone": "2"}},
        "rows": [{"id": 1, "name": "red"}, {"id": 2, "name": "blue"}],
        "flags": {"a": 1, "b": 2},
    }
    assert entity_sets(state) == [(["contacts"], ["alice", "bob"]), (["rows", "*.name"], ["red", "blue"])]
    apps = {"crm": {"contacts": state["contacts"]}, "mail": {"drafts": {"d1": {"to": ""}}}}
    assert entity_sets(apps) == [(["crm", "contacts"], ["alice", "bob"])]


def test_substitute_is_literal_whole_token_and_keeps_case():
    assert substitute("Alice met alice-b and ALICE; malice", "alice", "bob") == "Bob met alice-b and BOB; malice"
    assert substitute("move Files\\Old", "Files\\Old", "Files\\New") == "move Files\\New"


def test_a_variant_is_the_parent_with_only_the_record_swapped():
    parent = _parent()
    variant = rebind(parent, "alice", "bob")
    assert variant.instruction == "Change Bob's phone to 555."
    for got, want in [(variant.verifier, parent.verifier), (variant.oracle, parent.oracle)]:
        assert got.lang == want.lang and got.source == want.source.replace('"alice"', '"bob"')
    assert [(p.name, p.kind) for p in variant.probes] == [("typo", "wrong_value"), ("original_alice", "wrong_entity")]
    assert variant.probes[-1].script == parent.oracle


def test_rebinds_need_the_old_record_in_both_scripts_and_the_new_one_nowhere():
    ctx = FakeSubstrate().world_context("crm-a")
    assert [rb["to"] for rb in rebinds(ctx, _parent())] == ["bob"]
    assert rebinds(ctx, _parent(instruction="Give Alice bob's phone.")) == []
    assert rebinds(ctx, _parent(oracle=set_ops((["contacts", "x"], "555")))) == []


def test_requests_carry_built_candidates_from_train_parents_only(tmp_path):
    sub = FakeSubstrate()
    strategy = ParameterVariation(parents=_write(tmp_path, _parent(), _parent(split="held_out", instruction="Held.")))
    reqs = list(strategy.requests(sub, sub.list_worlds(), 2, random.Random(0)))
    assert [r.candidate.instruction for r in reqs] == ["Change Bob's phone to 555."] * 2 and reqs[0].messages == []
    assert {r.parent_task for r in reqs} == {_parent().id}
    with pytest.raises(ValueError, match="no train-world parent"):
        list(
            ParameterVariation(parents=_write(tmp_path, _parent(split="held_out"))).requests(
                sub, sub.list_worlds(), 1, random.Random(0)
            )
        )
