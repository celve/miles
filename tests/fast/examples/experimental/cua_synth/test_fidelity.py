"""The fidelity stages: near misses from a separate adversarial call, the fidelity judge, their runner and regate wiring."""

import json

import pytest
from examples.experimental.cua_synth.calls import read_calls
from examples.experimental.cua_synth.fake import FakeSubstrate, checks, set_ops
from examples.experimental.cua_synth.fidelity import ADVERSARY_SYSTEM, JUDGE_SYSTEM, Fidelity
from examples.experimental.cua_synth.generator import Completion, CostLedger, Generator
from examples.experimental.cua_synth.record import Candidate, Probe, Provenance, TaskRecord, Verdict
from examples.experimental.cua_synth.regate import regate
from examples.experimental.cua_synth.runner import main, run
from examples.experimental.cua_synth.splits import assign_splits
from examples.experimental.cua_synth.strategies.two_app_handoff import _ask
from examples.experimental.cua_synth.strategy import FIDELITY_RULES, Request, ZeroShot, candidate_prompt

PHONE, CITY = ["contacts", "alice", "phone"], ["contacts", "alice", "city"]
INSTRUCTION = "Change Alice's phone number to 999 and leave everything else as it is."
TIGHT = checks({"path": PHONE, "equals": "999"}, {"only_changed": [PHONE]})
LOOSE = checks({"path": PHONE, "equals": "999"})  # misses "leave everything else as it is"
PROBES = [Probe(name="bob_phone", kind="wrong_entity", script=set_ops((["contacts", "bob", "phone"], "999")))]

NEAR_MISSES = {
    "requirements": [{"id": "R1", "text": "Alice's phone is 999", "quote": "phone number to 999"},
                     {"id": "R2", "text": "nothing else changes", "quote": "leave everything else as it is"}],
    "near_misses": [
        {"name": "phone_998", "kind": "requirement", "requirement_id": "R1",
         "script": {"lang": "kv-ops", "source": json.dumps([{"op": "set", "path": PHONE, "value": "998"}])}},
        {"name": "city_too", "kind": "requirement", "requirement_id": "R2",
         "script": {"lang": "kv-ops", "source": json.dumps(
             [{"op": "set", "path": PHONE, "value": "999"}, {"op": "set", "path": CITY, "value": "Nice"}])}},
    ],
}  # fmt: skip
AGREE = {"exact_completion_passes": True, "wrong_completion_fails": True, "oracle_fair": True, "reason": ""}
DISAGREE = {**AGREE, "wrong_completion_fails": False, "reason": "changing Alice's city too still passes"}


class Routed:
    """A chat client answering the adversary, the judge and the generator from separate reply queues."""

    model = "routed"

    def __init__(self, *, near=(), judge=(), generate=()):
        self.queues = {ADVERSARY_SYSTEM: list(near), JUDGE_SYSTEM: list(judge), "generate": list(generate)}
        self.prompts: dict[str, list] = {k: [] for k in self.queues}

    def complete(self, messages):
        key = messages[0]["content"] if messages[0]["content"] in self.queues else "generate"
        self.prompts[key].append(messages)
        reply = self.queues[key].pop(0)
        return Completion(text=reply if isinstance(reply, str) else json.dumps(reply))


def _record(verifier=TIGHT, requirements=()):
    cand = Candidate(instruction=INSTRUCTION, verifier=verifier, oracle=set_ops((PHONE, "999")), probes=PROBES,
                     requirements=list(requirements))  # fmt: skip
    return TaskRecord.from_candidate(cand, substrate="fake", world_id="crm-a", world_family="crm", split="train",
                                     provenance=Provenance(strategy="test"))  # fmt: skip


def _shown(text: str, prompt: str) -> bool:
    return text in prompt or json.dumps(text)[1:-1] in prompt


def _fidelity(client, **kwargs):
    return Fidelity(Generator(client, CostLedger()), **kwargs)


def test_a_verifier_blind_to_a_stated_requirement_is_rejected_naming_it():
    record = _record(LOOSE)
    gate = _fidelity(Routed(near=[NEAR_MISSES]), near_misses=True).gate(FakeSubstrate(), record)
    assert (gate.status, gate.reason) == ("rejected", "near_miss_not_zero:city_too: nothing else changes")
    assert [c.name for c in gate.checks][-2:] == ["near_miss:phone_998", "near_miss:city_too"]
    assert [p.name for p in record.near_misses] == ["phone_998", "city_too"]


def test_a_tight_verifier_passes_every_near_miss_and_keeps_them_on_the_record():
    record = _record(TIGHT)
    gate = _fidelity(Routed(near=[NEAR_MISSES]), near_misses=True).gate(FakeSubstrate(), record)
    assert gate.status == "admitted"
    near = [c for c in gate.checks if c.name.startswith("near_miss:")]
    assert [(c.score, c.details["requirement"]) for c in near] == [(0.0, "Alice's phone is 999"),
                                                                   (0.0, "nothing else changes")]  # fmt: skip
    assert TaskRecord.model_validate_json(record.to_jsonl()).near_misses == record.near_misses


def test_the_adversary_never_sees_the_verifier_or_the_probes_but_sees_the_authors_requirements():
    reply = {
        **NEAR_MISSES,
        "requirements": [{**NEAR_MISSES["requirements"][0], "id": "A1"}, NEAR_MISSES["requirements"][1]],
        "near_misses": [{**NEAR_MISSES["near_misses"][0], "requirement_id": "A1"}, NEAR_MISSES["near_misses"][1]],
    }
    client = Routed(near=[reply])
    gate = _fidelity(client, near_misses=True).gate(
        FakeSubstrate(), _record(LOOSE, requirements=["Alice's phone is 999"])
    )
    prompt = client.prompts[ADVERSARY_SYSTEM][0][1]["content"]
    assert not _shown(LOOSE.source, prompt) and "bob_phone" not in prompt
    assert INSTRUCTION in prompt and "- A1: Alice's phone is 999" in prompt
    assert gate.reason == "near_miss_not_zero:city_too: nothing else changes"


def test_a_near_miss_that_cannot_run_or_crashes_the_verifier_is_no_evidence_so_the_record_is_inconclusive():
    class CrashesWithoutContacts(FakeSubstrate):
        def verify(self, session, record):
            if "contacts" not in session["state"]:
                return Verdict(error="KeyError: contacts")
            return super().verify(session, record)

    phone, rest = NEAR_MISSES["near_misses"]
    broken = {**NEAR_MISSES, "near_misses": [
        {**phone, "script": {"lang": "bash", "source": "true"}},
        {**rest, "script": {"lang": "kv-ops", "source": json.dumps([{"op": "delete", "path": ["contacts"]}])}},
    ]}  # fmt: skip
    gate = _fidelity(Routed(near=[broken]), near_misses=True).gate(CrashesWithoutContacts(), _record(LOOSE))
    assert [c.details.get("skipped") for c in gate.checks[-3:-1]] == ["script_failed", "verifier_error"]
    assert gate.status == "aborted"
    assert (
        gate.reason == "inconclusive:near_miss_coverage: 2 of 2 untested: Alice's phone is 999; nothing else changes"
    )


def test_a_stated_requirement_without_a_near_miss_that_ran_is_never_admitted():
    phone, rest = NEAR_MISSES["near_misses"]
    partly = {**NEAR_MISSES, "near_misses": [phone, {**rest, "script": {"lang": "bash", "source": "true"}}]}
    gate = _fidelity(Routed(near=[partly]), near_misses=True).gate(FakeSubstrate(), _record(LOOSE))
    assert (gate.status, gate.checks[-1].name) == ("aborted", "near_miss_coverage")
    assert gate.checks[-1].details["untested"] == ["nothing else changes"]
    client = Routed(near=[{**NEAR_MISSES, "near_misses": [phone]}] * 3)
    gate = _fidelity(client, near_misses=True, attempts=3).gate(FakeSubstrate(), _record(LOOSE))
    assert gate.status == "aborted" and gate.reason.endswith("no near miss for: nothing else changes")


@pytest.mark.parametrize(
    "replies",
    [
        ["not json"] * 3,
        [{**NEAR_MISSES, "near_misses": [{**NEAR_MISSES["near_misses"][0], "requirement_id": None}]}] * 3,
    ],
    ids=["unparseable", "no-usable-near-miss"],
)
def test_a_failed_adversary_aborts_the_record_and_never_rejects_it(replies):
    client = Routed(near=replies)
    gate = _fidelity(client, near_misses=True, attempts=3).gate(FakeSubstrate(), _record(LOOSE))
    assert gate.status == "aborted" and gate.reason.startswith("infra:near_miss_writer:")
    assert len(client.prompts[ADVERSARY_SYSTEM]) == 3


def test_a_bad_near_miss_entry_is_dropped_and_another_kind_read_as_requirement():
    entries = [
        {**NEAR_MISSES["near_misses"][1], "kind": "wrong_value"},
        {**NEAR_MISSES["near_misses"][0], "requirement_id": ""},
        {"name": "no_script", "kind": "requirement", "requirement_id": "R2"},
        {**NEAR_MISSES["near_misses"][0], "name": "unknown_id", "requirement_id": "R9"},
        {**NEAR_MISSES["near_misses"][1], "kind": "negation"},
    ]
    record = _record(LOOSE)
    reply = {"requirements": NEAR_MISSES["requirements"][1:], "near_misses": entries}
    gate = _fidelity(Routed(near=[reply]), near_misses=True).gate(FakeSubstrate(), record)
    assert [(p.name, p.kind) for p in record.near_misses] == [
        ("city_too", "requirement"),
        ("city_too_", "requirement"),
    ]
    assert gate.reason == "near_miss_not_zero:city_too: nothing else changes"


def test_a_near_miss_on_a_requirement_the_instruction_never_states_is_dropped():
    invented = {**NEAR_MISSES["near_misses"][1], "name": "invented", "requirement_id": "R3"}
    requirements = [
        NEAR_MISSES["requirements"][0],
        {"id": "R3", "text": "Bob's city stays", "quote": "keep Bob's city"},
    ]
    record = _record(LOOSE)
    client = Routed(near=[{"requirements": requirements, "near_misses": [NEAR_MISSES["near_misses"][0], invented]}])
    gate = _fidelity(client, near_misses=True).gate(FakeSubstrate(), record)
    assert gate.status == "admitted" and [p.name for p in record.near_misses] == ["phone_998"]
    only_invented = Routed(near=[{"requirements": requirements[1:], "near_misses": [invented]}] * 3)
    gate = _fidelity(only_invented, near_misses=True, attempts=3).gate(FakeSubstrate(), _record(LOOSE))
    assert gate.status == "aborted" and "no requirement quotes the instruction" in gate.reason


def test_one_near_miss_covers_only_its_own_requirement_even_when_quotes_are_shared():
    shared = [{**r, "quote": INSTRUCTION} for r in NEAR_MISSES["requirements"]]
    client = Routed(near=[{"requirements": shared, "near_misses": NEAR_MISSES["near_misses"][:1]}] * 3)
    gate = _fidelity(client, near_misses=True, attempts=3).gate(FakeSubstrate(), _record(LOOSE))
    assert gate.status == "aborted" and gate.reason.endswith("no near miss for: nothing else changes")


def test_a_requirement_the_author_listed_must_come_back_from_the_adversary():
    client = Routed(near=[NEAR_MISSES] * 3)
    gate = _fidelity(client, near_misses=True, attempts=3).gate(
        FakeSubstrate(), _record(LOOSE, requirements=["nothing else changes"])
    )
    assert gate.status == "aborted" and gate.reason.endswith("author requirements missing: A1")


def test_two_requirements_under_one_id_are_retried_never_merged():
    one_id = [{**r, "id": "R1"} for r in NEAR_MISSES["requirements"]]
    client = Routed(near=[{"requirements": one_id, "near_misses": NEAR_MISSES["near_misses"][:1]}] * 3)
    gate = _fidelity(client, near_misses=True, attempts=3).gate(FakeSubstrate(), _record(LOOSE))
    assert gate.status == "aborted" and gate.reason.endswith("requirement ids repeated: R1")


@pytest.mark.parametrize(
    "author_entry, cause",
    [
        ({**NEAR_MISSES["requirements"][0], "id": "A1"}, "author requirement A1 rewritten"),
        ({**NEAR_MISSES["requirements"][1], "id": "A1", "quote": "leave all else alone"}, "quotes words not in"),
        ({**NEAR_MISSES["requirements"][1], "id": "A1", "not_stated": True}, "both quoted and not_stated"),
        ({**NEAR_MISSES["requirements"][1], "id": "R2", "not_stated": True}, "cannot be not_stated"),
    ],
)
def test_a_stated_requirement_is_never_rewritten_dropped_or_set_aside_by_a_contradictory_reply(author_entry, cause):
    reply = {"requirements": [author_entry, NEAR_MISSES["requirements"][0]],
             "near_misses": [{**NEAR_MISSES["near_misses"][0], "requirement_id": author_entry["id"]},
                             NEAR_MISSES["near_misses"][0]]}  # fmt: skip
    client = Routed(near=[reply] * 3)
    gate = _fidelity(client, near_misses=True, attempts=3).gate(
        FakeSubstrate(), _record(LOOSE, requirements=["nothing else changes"])
    )
    assert gate.status == "aborted" and cause in gate.reason


def test_an_author_requirement_the_instruction_does_not_state_is_set_aside_only_explicitly_and_on_the_record():
    reply = {"requirements": [{"id": "A1", "text": "Alice's email stays", "not_stated": True},
                              NEAR_MISSES["requirements"][0]], "near_misses": NEAR_MISSES["near_misses"][:1]}  # fmt: skip
    gate = _fidelity(Routed(near=[reply]), near_misses=True).gate(
        FakeSubstrate(), _record(TIGHT, requirements=["Alice's email stays"])
    )
    coverage = next(c for c in gate.checks if c.name == "near_miss_coverage")
    assert gate.status == "admitted" and coverage.details["not_stated"] == ["Alice's email stays"]


def test_near_misses_are_written_only_after_the_base_gate_admits_and_its_checks_are_kept():
    client = Routed()
    always_one = _fidelity(client, near_misses=True).gate(FakeSubstrate(), _record(checks()))
    assert always_one.reason == "untouched_not_zero" and client.prompts[ADVERSARY_SYSTEM] == []
    failing = _fidelity(Routed(near=["not json"] * 3), near_misses=True, attempts=3).gate(
        FakeSubstrate(), _record(LOOSE)
    )
    assert failing.status == "aborted" and [c.name for c in failing.checks] == [
        "untouched",
        "oracle",
        "probe:bob_phone",
    ]


def test_the_judge_rejects_a_disagreeing_task_with_its_reason_and_admits_an_agreeing_one():
    rejected = _fidelity(Routed(judge=[DISAGREE]), judge=True).gate(FakeSubstrate(), _record(LOOSE))
    assert rejected.status == "rejected"
    assert rejected.reason == "fidelity:wrong_completion_fails: changing Alice's city too still passes"
    admitted = _fidelity(Routed(judge=[AGREE]), judge=True).gate(FakeSubstrate(), _record(TIGHT))
    assert admitted.status == "admitted" and admitted.checks[-1].name == "fidelity"


def test_the_judge_reads_the_verifier_oracle_and_probes_and_skips_what_the_gate_rejected():
    client = Routed(judge=[AGREE])
    _fidelity(client, judge=True).gate(FakeSubstrate(), _record(TIGHT))
    prompt = client.prompts[JUDGE_SYSTEM][0][1]["content"]
    assert _shown(TIGHT.source, prompt) and "bob_phone" in prompt
    always_one = _fidelity(client, judge=True).gate(FakeSubstrate(), _record(checks()))
    assert always_one.reason == "untouched_not_zero" and len(client.prompts[JUDGE_SYSTEM]) == 1


def _candidate(verifier):
    return json.dumps(Candidate(instruction=INSTRUCTION, verifier=verifier, oracle=set_ops((PHONE, "999")),
                                probes=PROBES).model_dump())  # fmt: skip


def test_run_gates_generated_candidates_on_near_misses(tmp_path):
    client = Routed(near=[NEAR_MISSES], generate=[_candidate(LOOSE)])
    gen = Generator(client, CostLedger())
    sub = FakeSubstrate({"crm-a": FakeSubstrate().worlds["crm-a"]})
    summary = run(substrate=sub, strategy=ZeroShot(), generator=gen, count=1, out_dir=tmp_path / "run",
                  split_file=assign_splits(sub.list_worlds(), held_out_fraction=0, seed="s"),
                  fidelity=Fidelity(gen, near_misses=True))  # fmt: skip
    assert summary["rejection_causes"] == {"near_miss_not_zero": 1}
    assert (summary["cost"]["routed"]["calls"], summary["cost"]["routed near_misses"]["calls"]) == (1, 1)


def test_near_misses_are_on_by_default_with_a_model_and_can_be_turned_off():
    import argparse

    from examples.experimental.cua_synth.generator import ChatClient
    from examples.experimental.cua_synth.runner import add_fidelity_args, fidelity_from_args

    p = argparse.ArgumentParser()
    p.add_argument("--attempts", type=int, default=3)
    add_fidelity_args(p)
    gen = Generator(ChatClient(base_url="http://x/v1", model="m"), CostLedger())
    assert fidelity_from_args(p.parse_args([]), gen).near_misses
    assert fidelity_from_args(p.parse_args(["--no-near-misses"]), gen) is None
    assert fidelity_from_args(p.parse_args([]), None) is None
    assert fidelity_from_args(p.parse_args(["--no-near-misses", "--fidelity-judge"]), gen).near_misses is False


def test_cli_fidelity_flags_need_a_model(tmp_path):
    with pytest.raises(ValueError, match="need a model"):
        main(["--substrate", "fake", "--count", "1", "--out", str(tmp_path / "o"),
              "--split-file", str(tmp_path / "s.json"), "--near-misses"])  # fmt: skip


def test_regate_measures_the_judge_even_where_near_misses_reject(tmp_path):
    client = Routed(near=[NEAR_MISSES, NEAR_MISSES], judge=[AGREE, DISAGREE])
    gen = Generator(client, CostLedger())
    rows = regate(FakeSubstrate(), [_record(LOOSE), _record(TIGHT)], tmp_path / "rows.jsonl",
                  near_misses=Fidelity(gen, near_misses=True), judge=Fidelity(gen, judge=True))  # fmt: skip
    assert [(r["gate"]["status"], r["judge"]["wrong_completion_fails"]) for r in rows] == [
        ("rejected", True), ("admitted", False)]  # fmt: skip
    assert [json.loads(line)["id"] for line in (tmp_path / "rows.jsonl").read_text().splitlines()] == [
        r["id"] for r in rows]  # fmt: skip
    calls = read_calls(tmp_path / "rows.calls.jsonl")
    assert sorted(c.stage for c in calls) == ["judge", "judge", "near_misses", "near_misses"] and gen.log is None


def test_regate_keeps_its_rows_and_its_call_log_apart_whatever_the_rows_are_named(tmp_path):
    gen = Generator(Routed(judge=[AGREE]), CostLedger())
    [row] = regate(FakeSubstrate(), [_record(TIGHT)], tmp_path / "calls.jsonl", near_misses=None,
                   judge=Fidelity(gen, judge=True))  # fmt: skip
    assert [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()] == [row]
    assert [c.stage for c in read_calls(tmp_path / "calls.calls.jsonl")] == ["judge"]


class _Built:
    name = "built"

    def requests(self, substrate, worlds, count, rng):
        cand = Candidate.model_validate_json(_candidate(TIGHT))
        yield Request(world_id=worlds[0].id, messages=[], strategy="built", candidate=cand)


@pytest.mark.parametrize("with_generator", [True, False], ids=["own_ledger", "fidelity_only"])
def test_the_summary_books_a_fidelity_generator_on_its_own_ledger(tmp_path, with_generator):
    sub = FakeSubstrate({"crm-a": FakeSubstrate().worlds["crm-a"]})
    gen = Generator(Routed(generate=[_candidate(TIGHT)]), CostLedger(gpus={"routed": 8})) if with_generator else None
    judge = Fidelity(Generator(Routed(judge=[AGREE]), CostLedger(gpus={"routed": 8})), judge=True)
    summary = run(substrate=sub, strategy=ZeroShot() if with_generator else _Built(), generator=gen, count=1,
                  out_dir=tmp_path / "run", split_file=assign_splits(sub.list_worlds(), held_out_fraction=0, seed="s"),
                  fidelity=judge)  # fmt: skip
    assert summary["admitted"] == 1 and summary["cost"]["routed judge"]["calls"] == 1
    assert summary["cost"]["routed judge"]["gpu_hours"] > 0 and summary["total_gpu_hours"] > 0
    assert [c.stage for c in read_calls(tmp_path / "run" / "calls.jsonl")][-1] == "judge"


def test_generation_prompts_carry_the_fidelity_rules():
    ctx = FakeSubstrate().world_context("crm-a")
    assert FIDELITY_RULES in candidate_prompt(ctx, "ask")[1]["content"]
    for rule in ("acting user", "exact", "new, so an edited existing item fails", "reads it from the first app"):
        assert rule in FIDELITY_RULES
    assert "the oracle reads the value from crm when it runs, never as a literal" in _ask("crm", "shop")
