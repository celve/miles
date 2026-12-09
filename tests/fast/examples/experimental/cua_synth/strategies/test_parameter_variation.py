"""Parameter variation: entity discovery, rebinding plans, parents, and the screen."""

import random

import pytest

from examples.experimental.cua_synth.fake import FakeSubstrate, checks, set_ops
from examples.experimental.cua_synth.record import Candidate, Probe
from examples.experimental.cua_synth.strategies.common import entity_sets, mentions, read_plan
from examples.experimental.cua_synth.strategies.parameter_variation import ParameterVariation
from tests.fast.examples.experimental.cua_synth.strategies.stub import OfficeSubstrate
from tests.fast.examples.experimental.cua_synth.strategies.test_dry_run import parent_record, write_jsonl


def test_entity_sets_find_record_dicts_and_keyed_record_lists():
    state = {
        "contacts": {"alice": {"phone": "1"}, "bob": {"phone": "2"}},
        "rows": [{"id": 1, "name": "red"}, {"id": 2, "name": "blue"}],
        "flags": {"a": 1, "b": 2},
    }
    assert entity_sets(state) == [(["contacts"], ["alice", "bob"]), (["rows", "*.name"], ["red", "blue"])]
    apps = {"crm": {"contacts": state["contacts"]}, "mail": {"drafts": {"d1": {"to": ""}}}}
    assert entity_sets(apps) == [(["crm", "contacts"], ["alice", "bob"])]


def test_mentions_is_whole_token_and_case_blind():
    assert mentions("Change Bob's phone", "bob") and not mentions("a bobcat", "bob")


def _variation(tmp_path, *records, **kwargs):
    return ParameterVariation(parents=write_jsonl(tmp_path / "p.jsonl", records), **kwargs)


def test_rebinds_the_named_entity_to_its_unnamed_sibling(tmp_path):
    sub = FakeSubstrate()
    rec = parent_record("crm-a", "Change Alice's phone to 555.", prefix=())
    strategy = _variation(tmp_path, rec)
    reqs = list(strategy.requests(sub, sub.list_worlds(), 2, random.Random(0)))
    assert [r.plan["rebind"] for r in reqs] == [
        {"collection": ["start_state", "contacts"], "from": "alice", "to": "bob"}
    ] * 2
    prompt = reqs[0].messages[-1]["content"]
    assert "Change Alice's phone to 555." in prompt and read_plan(prompt) == reqs[0].plan
    assert {r.parent_task for r in reqs} == {rec.id} and {r.strategy for r in reqs} == {"parameter_variation"}


def test_examples_are_parents_and_a_world_with_none_raises(tmp_path):
    sub = OfficeSubstrate()
    reqs = list(
        ParameterVariation().requests(sub, [w for w in sub.list_worlds() if w.id == "office-a"], 1, random.Random(0))
    )
    assert reqs[0].parent_task == "office-a#example0" and reqs[0].plan["rebind"]["to"] == "bob"
    with pytest.raises(ValueError, match="no train-world parent"):
        list(
            ParameterVariation().requests(sub, [w for w in sub.list_worlds() if w.id == "shop-a"], 1, random.Random(0))
        )


def test_held_out_records_in_a_parent_file_are_never_loaded(tmp_path):
    sub = FakeSubstrate()
    held = parent_record("crm-a", "Change Alice's phone to 555.", split="held_out", prefix=())
    with pytest.raises(ValueError, match="no train-world parent"):
        list(_variation(tmp_path, held, use_examples=False).requests(sub, sub.list_worlds(), 1, random.Random(0)))


def test_screen(tmp_path):
    sub = FakeSubstrate()
    rec = parent_record("crm-a", "Change Alice's phone to 555.", prefix=())
    strategy = _variation(tmp_path, rec)
    (req,) = strategy.requests(sub, [w for w in sub.list_worlds() if w.id == "crm-a"], 1, random.Random(0))
    bob = ["contacts", "bob", "phone"]
    good = Candidate(
        instruction="Change Bob's phone to 555.",
        verifier=checks({"path": bob, "equals": "555"}),
        oracle=set_ops((bob, "555")),
        probes=[Probe(name="alice", kind="wrong_entity", script=set_ops((["contacts", "alice", "phone"], "555")))],
    )
    assert strategy.screen(req, good) is None
    cases = {
        "unchanged_parent": {"instruction": rec.instruction},
        "verifier_not_regenerated": {"verifier": rec.verifier},
        "rebind_target_missing": {"verifier": rec.verifier.model_copy(update={"source": "{}"}), "oracle": rec.oracle},
        "no_wrong_entity_probe": {"probes": [p.model_copy(update={"kind": "wrong_value"}) for p in good.probes]},
    }
    for cause, update in cases.items():
        assert strategy.screen(req, good.model_copy(update=update)) == cause
