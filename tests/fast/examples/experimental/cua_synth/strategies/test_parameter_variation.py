"""Parameter variation: record discovery, the literal rebind, and which parents qualify."""

import random

import pytest

from examples.experimental.cua_synth.fake import FakeSubstrate, checks, set_ops
from examples.experimental.cua_synth.record import Candidate, GateResult, Probe, Provenance, TaskRecord
from examples.experimental.cua_synth.strategies.common import entity_sets, substitute
from examples.experimental.cua_synth.strategies.parameter_variation import ParameterVariation, rebind, rebinds

ALICE = ["contacts", "alice", "phone"]
PEOPLE = {
    "contacts": {
        n: {"phone": f"{i}{i}{i}", "city": c}
        for i, (n, c) in enumerate([("dana", "Oslo"), ("erin", "Rome"), ("finn", "Lima")])
    }
}


def _parent(
    split="train", instruction="Change Alice's phone to 555.", oracle=None, world="crm-a", path=ALICE, gated=True
):
    cand = Candidate(
        instruction=instruction,
        verifier=checks({"path": path, "equals": "555"}, {"only_changed": [path]}),
        oracle=oracle or set_ops((path, "555")),
        probes=[Probe(name="typo", kind="wrong_value", script=set_ops((path, "556")))],
    )
    rec = TaskRecord.from_candidate(cand, substrate="fake", world_id=world, world_family="crm", split=split,
                                    provenance=Provenance(strategy="zero_shot"))  # fmt: skip
    return rec.model_copy(update={"gate": GateResult(status="admitted")}) if gated else rec


def _dana(instruction="Change Dana's phone to 555.", **kw):
    return _parent(instruction=instruction, path=["contacts", "dana", "phone"], **kw)


def _write(tmp_path, *records):
    path = tmp_path / "parents.jsonl"
    path.write_text("".join(r.model_dump_json() + "\n" for r in records))
    return str(path)


def _ctx(state):
    return FakeSubstrate({"w": ("crm", state)}).world_context("w")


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
    ctx = _ctx(PEOPLE)
    assert [rb["to"] for rb in rebinds(ctx, _dana())] == ["erin", "finn"]
    assert [rb["to"] for rb in rebinds(ctx, _dana(instruction="Give Dana erin's phone, 555."))] == ["finn"]
    assert rebinds(ctx, _dana(oracle=set_ops((["contacts", "x"], "555")))) == []


@pytest.mark.parametrize(
    "state, path",
    [
        (
            {"items": {n: {"status": "open", "priority": "low"} for n in ("status", "priority", "misc")}},
            ["items", "status", "status"],
        ),
        (
            {"items": {n: {"status": "open", "priority": "low"} for n in ("status", "priority", "misc")}},
            ["items", "misc", "status"],
        ),
        (
            {"contacts": {**PEOPLE["contacts"], "dana": {"phone": "000", "city": "erin"}}},
            ["contacts", "erin", "phone"],
        ),
    ],
    ids=["old_id_is_also_a_field", "new_ids_are_also_fields", "new_id_is_also_a_value"],
)
def test_ids_that_also_name_something_else_in_the_world_are_never_rebound(state, path):
    parent = _parent(instruction=f"Set {path[1]}'s {path[2]} to 555.", path=path)
    assert [
        rb
        for rb in rebinds(_ctx(state), parent)
        if rb["to"] in {"status", "priority", "erin"} or rb["from"] in {"status", "erin"}
    ] == []


def test_an_id_the_script_api_names_is_never_rebound():
    assert rebinds(FakeSubstrate().world_context("crm-a"), _parent()) == []


def test_requests_carry_built_candidates_from_admitted_train_parents_only(tmp_path):
    sub = FakeSubstrate({"w": ("crm", PEOPLE)})
    held, ungated = _dana(split="held_out", instruction="Held."), _dana(gated=False, instruction="Ungated dana 555.")
    strategy = ParameterVariation(
        parents=_write(tmp_path, _dana(world="w"), held, ungated.model_copy(update={"world_id": "w"}))
    )
    reqs = list(strategy.requests(sub, sub.list_worlds(), 2, random.Random(0)))
    assert sorted(r.candidate.instruction for r in reqs) == [
        "Change Erin's phone to 555.",
        "Change Finn's phone to 555.",
    ]
    assert reqs[0].messages == [] and {r.parent_task for r in reqs} == {_dana(world="w").id}
    with pytest.raises(ValueError, match="no train-world parent"):
        list(ParameterVariation(parents=_write(tmp_path, held)).requests(sub, sub.list_worlds(), 1, random.Random(0)))
