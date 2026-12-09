"""Parameter variation: the fake's structural rebinding, the model fallback, and the screen."""

import json
import random

import pytest

from examples.experimental.cua_synth.fake import FakeSubstrate, checks, instruction_for, set_ops
from examples.experimental.cua_synth.record import Candidate, GateResult, Probe, Provenance, Script, TaskRecord
from examples.experimental.cua_synth.strategies.common import entity_sets
from examples.experimental.cua_synth.strategies.parameter_variation import ParameterVariation, structural_variants

PEOPLE = {
    "contacts": {
        n: {"phone": f"{i}{i}{i}", "city": c}
        for i, (n, c) in enumerate([("dana", "Oslo"), ("erin", "Rome"), ("finn", "Lima")])
    }
}
DANA = ["contacts", "dana", "phone"]


def _parent(instruction=None, path=DANA, value="555", split="train", gated=True, lang="kv-ops"):
    cand = Candidate(
        instruction=instruction or instruction_for(json.loads(set_ops((path, value)).source)),
        verifier=checks({"path": path, "equals": value}, {"only_changed": [path]}),
        oracle=set_ops((path, value)) if lang == "kv-ops" else Script(lang=lang, source="print('x')"),
        probes=[Probe(name="typo", kind="wrong_value", script=set_ops((path, "556")))],
    )
    rec = TaskRecord.from_candidate(cand, substrate="fake", world_id="w", world_family="crm", split=split,
                                    provenance=Provenance(strategy="zero_shot"))  # fmt: skip
    return rec.model_copy(update={"gate": GateResult(status="admitted")}) if gated else rec


def _sub(state=PEOPLE):
    return FakeSubstrate({"w": ("crm", state)})


def _write(tmp_path, *records):
    path = tmp_path / "parents.jsonl"
    path.write_text("".join(r.model_dump_json() + "\n" for r in records))
    return str(path)


def test_entity_sets_find_record_dicts_and_keyed_record_lists_but_not_apps():
    state = {
        "contacts": {"alice": {"phone": "1"}, "bob": {"phone": "2"}},
        "rows": [{"id": 1, "name": "red"}, {"id": 2, "name": "blue"}],
    }
    assert entity_sets(state) == [(["contacts"], ["alice", "bob"]), (["rows", "*.name"], ["red", "blue"])]
    assert entity_sets({"crm": {"contacts": state["contacts"]}, "mail": {"drafts": {"d1": {"to": ""}}}}) == [
        (["crm", "contacts"], ["alice", "bob"])
    ]


def test_the_fake_rebinds_the_record_in_every_script_and_keeps_the_operation():
    sub = _sub()
    ((rebind, cand), _) = structural_variants(sub, sub.world_context("w"), _parent())
    assert rebind["to"] == "erin" and cand.instruction == 'Set ["contacts", "erin", "phone"] to "555".'
    erin = ["contacts", "erin", "phone"]
    assert cand.oracle == set_ops((erin, "555")) and cand.verifier == checks(
        {"path": erin, "equals": "555"}, {"only_changed": [erin]}
    )
    assert [(p.name, json.loads(p.script.source)[0]["path"]) for p in cand.probes] == [
        ("typo", erin),
        ("original_dana", DANA),
    ]


def test_a_record_id_that_is_also_a_written_value_or_repeated_in_the_instruction_is_not_rebound():
    sub = _sub({"towns": {"Mira": {"city": "x"}, "Zora": {"city": "y"}}})
    mira = _parent("Set Mira's city to the Italian town named 'Mira'.", path=["towns", "Mira", "city"], value="Mira")
    assert structural_variants(sub, sub.world_context("w"), mira) == []


def test_requests_are_structural_where_the_substrate_can_bind_and_model_written_otherwise(tmp_path):
    sub = _sub()
    strategy = ParameterVariation(parents=_write(tmp_path, _parent(), _parent("Run it.", lang="python")))
    reqs = list(strategy.requests(sub, sub.list_worlds(), 3, random.Random(0)))
    assert sorted(r.binding for r in reqs) == ["model", "structural", "structural"]
    model = next(r for r in reqs if r.binding == "model")
    assert model.candidate is None and "Run it." in model.messages[-1]["content"]
    assert all(r.candidate is not None and r.messages == [] for r in reqs if r.binding == "structural")


def test_only_admitted_train_parents_are_used(tmp_path):
    sub = _sub()
    path = _write(tmp_path, _parent(split="held_out"), _parent(gated=False, instruction="Ungated."))
    with pytest.raises(ValueError, match="no admitted parent"):
        list(ParameterVariation(parents=path).requests(sub, sub.list_worlds(), 1, random.Random(0)))


def test_the_screen_rejects_a_model_variant_identical_to_its_parent_in_any_part(tmp_path):
    sub, parent = _sub(), _parent("Run it.", lang="python")
    strategy = ParameterVariation(parents=_write(tmp_path, parent))
    (req,) = strategy.requests(sub, sub.list_worlds(), 1, random.Random(0))
    changed = Candidate(instruction="Run it for Erin.", verifier=checks({"path": DANA, "equals": "1"}),
                        oracle=set_ops((DANA, "1")), probes=parent.probes)  # fmt: skip
    assert strategy.screen(req, changed) is None
    for field in ("instruction", "verifier", "oracle"):
        assert strategy.screen(req, changed.model_copy(update={field: getattr(parent, field)})) == "unchanged_parent"


@pytest.mark.parametrize(
    "instruction, path, value",
    [
        (
            "Set Mira's route to the fixed migration reference.",
            ["towns", "Mira", "route"],
            ["crm", "contacts", "Mira"],
        ),
        ("Set the first contact's city to the Italian town Mira.", ["towns", "Mira", "city"], "Mira"),
    ],
    ids=["id_inside_written_data", "id_only_as_the_written_value"],
)
def test_an_id_that_also_occurs_as_data_is_not_a_structural_slot(instruction, path, value):
    sub = _sub({"towns": {"Mira": {"city": "x", "route": []}, "Zora": {"city": "y", "route": []}}})
    parent = _parent(path=path, value=value)
    assert "entity" not in {s.kind for s in sub.slots(parent)}
    assert structural_variants(sub, sub.world_context("w"), parent) == []


def test_a_non_ascii_id_that_also_occurs_as_data_is_not_a_structural_slot():
    sub = _sub({"contacts": {"mía": {"city": "x"}, "zora": {"city": "y"}}})
    parent = _parent(path=["contacts", "mía", "city"], value="Mía")
    assert "entity" not in {s.kind for s in sub.slots(parent)}
    assert structural_variants(sub, sub.world_context("w"), parent) == []


def test_an_id_with_json_escaped_characters_that_also_occurs_as_data_is_not_a_structural_slot():
    old = "Files\\Old"
    sub = _sub({"devices": {old: {"route": "x"}, "Files\\New": {"route": "y"}}})
    parent = _parent(path=["devices", old, "route"], value=old)
    assert "entity" not in {s.kind for s in sub.slots(parent)}
    assert structural_variants(sub, sub.world_context("w"), parent) == []


def test_a_free_text_parent_gets_no_structural_variant():
    sub = _sub({"customers": {"west": {"region": "West", "city": "x"}, "north": {"region": "East", "city": "y"}}})
    parent = _parent(
        "Set the city of the only customer in the West region to Porto.",
        path=["customers", "west", "city"],
        value="Porto",
    )
    assert {s.kind for s in sub.slots(parent)} == {"write"} and structural_variants(
        sub, sub.world_context("w"), parent
    ) == []


def test_a_key_holding_a_slash_renders_apart_from_the_nested_path_it_spells():
    flat, nested = ["crm", "contacts", "mira/north", "phone"], ["crm", "contacts", "mira", "north", "phone"]
    assert instruction_for(json.loads(set_ops((flat, "5")).source)) != instruction_for(
        json.loads(set_ops((nested, "5")).source)
    )
    sub = _sub({"contacts": {"dana": {"phone": "111"}, "mira/north": {"phone": "222"}}})
    ((rebind, cand),) = structural_variants(sub, sub.world_context("w"), _parent())
    assert rebind["to"] == "mira/north" and cand.instruction == 'Set ["contacts", "mira/north", "phone"] to "555".'
