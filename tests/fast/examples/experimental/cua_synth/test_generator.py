"""Candidate parsing and the cost ledger."""

import json

import pytest

from examples.experimental.cua_synth.generator import Completion, CostLedger, InvalidCandidate, parse_candidate

CANDIDATE = {
    "instruction": "Mark the mail from eve as read.",
    "verifier": {"lang": "python", "source": "def verify(s, i): return 0.0"},
    "oracle": {"lang": "python", "source": "pass"},
    "probes": [{"name": "p", "kind": "partial", "script": {"lang": "python", "source": "pass"}}],
}


def test_a_fenced_reply_parses():
    cand = parse_candidate(f"Here it is:\n```json\n{json.dumps(CANDIDATE)}\n```\n")
    assert cand.probes[0].kind == "partial" and cand.reset == {}


def test_a_reply_that_echoes_the_schema_first_parses_its_candidate():
    from examples.experimental.cua_synth.record import Candidate

    schema = json.dumps(Candidate.model_json_schema())
    cand = parse_candidate(f"\n\n{schema}\n{json.dumps(CANDIDATE, indent=1)}")
    assert cand.instruction == CANDIDATE["instruction"]


@pytest.mark.parametrize("joint", ["\n", ",\n"], ids=["bare", "comma"])
def test_members_written_bare_after_an_echoed_schema_parse_as_the_candidate(joint):
    from examples.experimental.cua_synth.record import Candidate

    members = json.dumps(CANDIDATE)[1:]
    cand = parse_candidate(json.dumps(Candidate.model_json_schema()) + joint + members + "}")
    assert cand.instruction == CANDIDATE["instruction"] and cand.probes[0].name == "p"


@pytest.mark.parametrize(
    "reply",
    [
        "no json here",
        json.dumps({**CANDIDATE, "instruction": ""}),
        json.dumps({**CANDIDATE, "probes": [{**CANDIDATE["probes"][0], "kind": "nonsense"}]}),
        "{not json}",
        json.dumps({**CANDIDATE, "reset": {"label": "\ud800"}}),
        json.dumps(CANDIDATE)[:-1] + ', "n": ' + "9" * 5000 + "}",
        '{"type": "object", "properties": {}}\n}',
        '{"type": "object", "properties": {}}\n' + json.dumps(CANDIDATE)[1:-2] + "}}",
        '{"type": "object", "properties": {}}\n' + json.dumps({**CANDIDATE, "instruction": ""})[1:],
    ],
    ids=[
        "no-json",
        "empty-instruction",
        "bad-probe-kind",
        "not-json",
        "lone-surrogate",
        "huge-int",
        "schema-then-brace",
        "schema-then-broken-members",
        "schema-then-invalid-members",
    ],
)
def test_bad_replies_are_invalid_and_keep_the_raw_text(reply):
    with pytest.raises(InvalidCandidate) as err:
        parse_candidate(reply)
    assert err.value.raw == reply


def test_ledger_prices_paid_models_and_records_tokens_for_self_hosted():
    ledger = CostLedger({"paid": (2.0, 10.0)})
    ledger.add("paid", Completion(text="", prompt_tokens=1_000_000, completion_tokens=100_000), wall_s=1.5)
    ledger.add("local", Completion(text="", prompt_tokens=500, completion_tokens=50), wall_s=0.5)
    assert ledger.models["paid"].usd == pytest.approx(3.0)
    assert ledger.models["local"].model_dump() == {
        "calls": 1,
        "prompt_tokens": 500,
        "completion_tokens": 50,
        "wall_s": 0.5,
        "usd": 0.0,
    }
    assert ledger.total_usd == pytest.approx(3.0)


def test_a_stage_key_books_calls_apart_at_the_models_price():
    ledger = CostLedger({"paid": (2.0, 10.0)})
    ledger.add("paid", Completion(text="", prompt_tokens=1_000_000, completion_tokens=0), wall_s=1, key="paid judge")
    assert set(ledger.models) == {"paid judge"} and ledger.models["paid judge"].usd == pytest.approx(2.0)
