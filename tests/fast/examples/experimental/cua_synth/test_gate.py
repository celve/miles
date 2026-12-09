"""The 0/1/0 gate on the fake substrate, including D1's planted verifiers."""

import pytest

from examples.experimental.cua_synth.fake import FakeSubstrate, checks, set_ops
from examples.experimental.cua_synth.gate import run_gate
from examples.experimental.cua_synth.record import Candidate, Probe, Provenance, Script, TaskRecord, Verdict

ALICE_PHONE = ["contacts", "alice", "phone"]
GOOD_VERIFIER = checks({"path": ALICE_PHONE, "equals": "999"}, {"only_changed": [ALICE_PHONE]})
GOOD_ORACLE = set_ops((ALICE_PHONE, "999"))
ALWAYS_ONE = checks()
ALWAYS_ZERO = checks({"path": ["no_such_key"], "equals": 1})
SOMETHING_CHANGED = checks({"changed": True})

PROBES = [
    Probe(name="bob_phone", kind="wrong_entity", script=set_ops((["contacts", "bob", "phone"], "999"))),
    Probe(name="typo", kind="wrong_value", script=set_ops((ALICE_PHONE, "998"))),
    Probe(
        name="also_city",
        kind="unrelated_write",
        script=set_ops((ALICE_PHONE, "999"), (["contacts", "alice", "city"], "Nice")),
    ),
]


def _record(verifier: Script = GOOD_VERIFIER, oracle: Script = GOOD_ORACLE, probes=PROBES):
    cand = Candidate(
        instruction="Change Alice's phone number to 999.", verifier=verifier, oracle=oracle, probes=probes
    )
    return TaskRecord.from_candidate(
        cand,
        substrate="fake",
        world_id="crm-a",
        world_family="crm",
        split="train",
        provenance=Provenance(strategy="test"),
    )


def test_good_task_is_admitted_with_every_check_from_a_fresh_reset():
    sub = FakeSubstrate()
    gate = run_gate(sub, _record())
    assert gate.status == "admitted" and gate.reason is None
    assert [(c.name, c.score, c.success) for c in gate.checks] == [
        ("untouched", 0.0, False),
        ("oracle", 1.0, True),
        ("probe:bob_phone", 0.0, False),
        ("probe:typo", 0.0, False),
        ("probe:also_city", 0.0, False),
    ]
    assert sub.resets == 5
    assert sub.opened == sub.closed == 1


@pytest.mark.parametrize(
    "verifier, reason",
    [
        (ALWAYS_ONE, "untouched_not_zero"),
        (ALWAYS_ZERO, "oracle_not_one"),
        (SOMETHING_CHANGED, "probe_not_zero:bob_phone"),
    ],
    ids=["always_1", "always_0", "wrong_entity_blind"],
)
def test_planted_verifiers_are_rejected(verifier, reason):
    gate = run_gate(FakeSubstrate(), _record(verifier=verifier))
    assert gate.status == "rejected"
    assert gate.reason == reason


def test_partial_credit_on_a_wrong_state_rejects_without_success():
    city = ["contacts", "alice", "city"]
    verifier = checks({"path": ALICE_PHONE, "equals": "999"}, {"path": city, "equals": "Nice"}, partial_credit=True)
    probe = Probe(name="phone_only", kind="partial", script=set_ops((ALICE_PHONE, "999")))
    gate = run_gate(
        FakeSubstrate(),
        _record(verifier=verifier, oracle=set_ops((ALICE_PHONE, "999"), (city, "Nice")), probes=[probe]),
    )
    assert (gate.status, gate.reason) == ("rejected", "probe_not_zero:phone_only")
    assert (gate.checks[-1].score, gate.checks[-1].success) == (0.5, False)


@pytest.mark.parametrize(
    "on, reason",
    [("untouched", "untouched_not_zero"), ("probe", "probe_not_zero:bob_phone")],
    ids=["untouched", "probe"],
)
def test_a_near_zero_score_is_not_zero(on, reason):
    class NearZero(FakeSubstrate):
        def verify(self, session, record):
            verdict = super().verify(session, record)
            untouched = session["state"] == session["initial"]
            if verdict.score == 0.0 and untouched == (on == "untouched"):
                return Verdict(score=1e-7, success=False)
            return verdict

    gate = run_gate(NearZero(), _record())
    assert (gate.status, gate.reason) == ("rejected", reason)
    assert gate.checks[-1].score == 1e-7


@pytest.mark.parametrize(
    "kwargs, reason",
    [
        ({"probes": []}, "no_probes"),
        (
            {"oracle": Script(lang="kv-ops", source='[{"op": "set", "path": ["nope", "x"], "value": 1}]')},
            "oracle_error",
        ),
        ({"verifier": Script(lang="kv-checks", source='{"conditions": [{"bogus": 1}]}')}, "verifier_error:untouched"),
        ({"verifier": Script(lang="kv-checks", source="not json")}, "verifier_error:untouched"),
        (
            {"probes": [Probe(name="bad", kind="partial", script=Script(lang="bash", source="true"))]},
            "probe_error:bad",
        ),
    ],
)
def test_broken_candidates_are_rejected_with_a_reason(kwargs, reason):
    gate = run_gate(FakeSubstrate(), _record(**kwargs))
    assert (gate.status, gate.reason) == ("rejected", reason)


def test_infra_faults_are_retried_from_a_new_session():
    sub = FakeSubstrate(infra_faults=2)
    gate = run_gate(sub, _record(), attempts=3)
    assert gate.status == "admitted"
    assert gate.checks[0].attempts == 3
    assert sub.opened == sub.closed


def test_persistent_infra_failure_aborts_and_never_rejects():
    sub = FakeSubstrate(infra_faults=100)
    gate = run_gate(sub, _record(verifier=ALWAYS_ONE), attempts=2)
    assert gate.status == "aborted"
    assert gate.reason.startswith("infra:untouched:InfraError")
    assert sub.opened == sub.closed


def test_only_changed_list_slots_keep_their_positions():
    sub = FakeSubstrate({"w": ("f", {"inbox": ["a", "b", "c"]})})
    verifier = checks({"only_changed": [["inbox", 0], ["inbox", 1]]})
    record = _record(verifier=verifier).model_copy(update={"world_id": "w"})
    scores = []
    for edits in ([(["inbox", 0], "x"), (["inbox", 1], "y")], [(["inbox", 0], "x"), (["inbox", 2], "z")]):
        session = sub.open("w")
        sub.reset(session, record)
        assert sub.run_script(session, set_ops(*edits)).ok
        scores.append(sub.verify(session, record).score)
    assert scores == [1.0, 0.0]
