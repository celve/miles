"""The 0/1/0 gate on the fake substrate, including D1's planted verifiers."""

import pytest

from examples.experimental.cua_synth.fake import FakeSubstrate
from examples.experimental.cua_synth.gate import run_gate
from examples.experimental.cua_synth.record import Candidate, Probe, Provenance, Script, TaskRecord

GOOD_VERIFIER = """
def verify(state, initial):
    expected = {**initial["contacts"], "alice": {**initial["contacts"]["alice"], "phone": "999"}}
    return 1.0 if state["contacts"] == expected else 0.0
"""
ALWAYS_ONE = "def verify(state, initial):\n    return 1.0\n"
ALWAYS_ZERO = "def verify(state, initial):\n    return 0.0\n"
SOMETHING_CHANGED = "def verify(state, initial):\n    return 1.0 if state != initial else 0.0\n"

PROBES = [
    Probe(
        name="bob_phone",
        kind="wrong_entity",
        script=Script(lang="python", source="state['contacts']['bob']['phone'] = '999'"),
    ),
    Probe(
        name="typo",
        kind="wrong_value",
        script=Script(lang="python", source="state['contacts']['alice']['phone'] = '998'"),
    ),
    Probe(
        name="also_city",
        kind="unrelated_write",
        script=Script(lang="python", source="state['contacts']['alice'].update(phone='999', city='Nice')"),
    ),
]


def _record(
    verifier: str = GOOD_VERIFIER, oracle: str = "state['contacts']['alice']['phone'] = '999'", probes=PROBES
) -> TaskRecord:
    cand = Candidate(
        instruction="Change Alice's phone number to 999.",
        verifier=Script(lang="python", source=verifier),
        oracle=Script(lang="python", source=oracle),
        probes=probes,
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
        (SOMETHING_CHANGED, "probe_accepted:bob_phone"),
    ],
    ids=["always_1", "always_0", "wrong_entity_blind"],
)
def test_planted_verifiers_are_rejected(verifier, reason):
    gate = run_gate(FakeSubstrate(), _record(verifier=verifier))
    assert gate.status == "rejected"
    assert gate.reason == reason


def test_success_on_the_untouched_state_rejects_even_at_score_zero():
    gate = run_gate(FakeSubstrate(), _record(verifier="def verify(state, initial):\n    return (0.0, True)\n"))
    assert gate.reason == "untouched_not_zero"


@pytest.mark.parametrize(
    "kwargs, reason",
    [
        ({"probes": []}, "no_probes"),
        ({"oracle": "raise RuntimeError('broken oracle')"}, "oracle_error"),
        ({"verifier": "def verify(state, initial):\n    return state['missing']\n"}, "verifier_error:untouched"),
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
