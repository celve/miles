"""Candidate parsing and the cost ledger."""

import json

import httpx
import pytest
from examples.experimental.cua_synth import generator as generator_module
from examples.experimental.cua_synth.calls import CallLog, read_calls
from examples.experimental.cua_synth.fidelity import FidelityVerdict
from examples.experimental.cua_synth.generator import (
    ChatClient,
    Completion,
    CostLedger,
    Generator,
    InvalidCandidate,
    ReplyError,
    book,
    parse_candidate,
    parse_reply,
)
from examples.experimental.cua_synth.record import Candidate
from examples.experimental.cua_synth.runner import _parse_gpus
from examples.experimental.cua_synth.v2 import pipeline
from examples.experimental.pillar1 import transport
from pydantic import BaseModel

ECHO = json.dumps(Candidate.model_json_schema()) + "\n"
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
    cand = parse_candidate(f"\n\n{ECHO}{json.dumps(CANDIDATE, indent=1)}")
    assert cand.instruction == CANDIDATE["instruction"]


@pytest.mark.parametrize("joint", ["", ","], ids=["bare", "comma"])
def test_members_written_bare_after_an_echoed_schema_parse_as_the_candidate(joint):
    cand = parse_candidate(ECHO + joint + json.dumps(CANDIDATE)[1:] + "\n```")
    assert cand.instruction == CANDIDATE["instruction"] and cand.probes[0].name == "p"


def test_a_judge_reply_that_goes_on_after_its_bare_members_close_stays_invalid():
    echo = json.dumps(FidelityVerdict.model_json_schema())
    passing = '"exact_completion_passes": true, "wrong_completion_fails": true, "oracle_fair": true}'
    reply = f'{echo}\n{passing}, "wrong_completion_fails": false, "reason": "an unrelated edit passes"}}'
    with pytest.raises(InvalidCandidate):
        parse_reply(reply, FidelityVerdict)
    assert parse_reply(f"{echo}\n{passing}", FidelityVerdict).wrong_completion_fails


@pytest.mark.parametrize(
    "reply",
    [
        "no json here",
        json.dumps({**CANDIDATE, "instruction": ""}),
        json.dumps({**CANDIDATE, "probes": [{**CANDIDATE["probes"][0], "kind": "nonsense"}]}),
        "{not json}",
        json.dumps({**CANDIDATE, "reset": {"label": "\ud800"}}),
        json.dumps(CANDIDATE)[:-1] + ', "n": ' + "9" * 5000 + "}",
        ECHO + "}",
        ECHO + json.dumps(CANDIDATE)[1:-2] + "}}",
        ECHO + json.dumps({**CANDIDATE, "instruction": ""})[1:],
        ECHO + json.dumps(CANDIDATE)[1:] + ', "requirements": ["the mail stays in the inbox"]}',
        '{"title": "Other", "type": "object", "properties": {"unrelated": {}}}\n' + json.dumps(CANDIDATE)[1:],
        ECHO + json.dumps(CANDIDATE)[1:-1] + ', "n": ' + "[" * 100_000 + "]" * 100_000 + "}",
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
        "schema-then-members-that-go-on",
        "unrelated-schema",
        "schema-then-deep-nesting",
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
        "failed": 0,
        "unknown_usage": 0,
        "prompt_tokens": 500,
        "completion_tokens": 50,
        "wall_s": 0.5,
        "usd": 0.0,
        "gpu_hours": None,
    }
    assert ledger.total_usd == pytest.approx(3.0)


def test_self_hosted_calls_are_booked_in_engine_busy_gpu_hours_shared_while_concurrent():
    ledger = CostLedger({"paid": (2.0, 10.0)}, gpus={"local": 8})
    ledger.add("local", Completion(text=""), wall_s=3600, key="local author", start=0.0)
    ledger.add("local", Completion(text=""), wall_s=3600, key="local judge", start=1800.0)
    ledger.add("paid", Completion(text=""), wall_s=1, start=0.0)
    ledger.add("other", Completion(text=""), wall_s=1, start=0.0)
    booked = ledger.to_dict()
    assert booked["local author"]["gpu_hours"] == pytest.approx(6.0)
    assert booked["local judge"]["gpu_hours"] == pytest.approx(6.0)
    assert ledger.total_gpu_hours == pytest.approx(12.0)
    assert booked["other"]["gpu_hours"] is None and ledger.unbooked == ["other"]


def test_a_run_sums_gpu_hours_across_engine_pools_serving_one_model_name():
    big, small = CostLedger(gpus={"m": 8}), CostLedger(gpus={"m": 2})
    big.add("m", Completion(text="", prompt_tokens=10), wall_s=3600, start=0.0)
    small.add("m", Completion(text="", prompt_tokens=5), wall_s=3600, start=0.0)
    for order in ([big, small], [small, big, big]):
        cost = book(order)
        assert cost["total_gpu_hours"] == pytest.approx(10.0) and cost["cost"]["m"]["gpu_hours"] == pytest.approx(10.0)
        assert (cost["cost"]["m"]["calls"], cost["cost"]["m"]["prompt_tokens"]) == (2, 15)


def test_an_empty_interval_books_nothing():
    ledger = CostLedger(gpus={"local": 8})
    ledger.add("local", Completion(text=""), wall_s=0, start=5.0)
    assert ledger.total_gpu_hours == 0 and ledger.to_dict()["local"]["gpu_hours"] == 0


@pytest.mark.parametrize("item", ["m=-1", "m=0", "m=nan", "m=inf", "=8"])
def test_gpus_must_be_a_positive_count(item):
    with pytest.raises(ValueError, match="positive number of GPUs"):
        _parse_gpus([item])


class _Answer(BaseModel):
    failed: bool


def _post_answering(monkeypatch, answer):
    def post(url, **kwargs):
        if isinstance(answer, Exception):
            raise answer
        return httpx.Response(answer[0], **answer[1], request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)


_ENGINE_ERROR = {"error": {"message": "out of KV cache"}, "usage": {"prompt_tokens": 7, "completion_tokens": 0}}


@pytest.mark.parametrize(
    "answer, reached, response, tokens",
    [
        ((500, {"text": json.dumps(_ENGINE_ERROR)}), True, json.dumps(_ENGINE_ERROR), 7),
        ((200, {"text": '{"usage": {"prompt_tokens": 7}}'}), True, '{"usage": {"prompt_tokens": 7}}', 7),
        ((500, {"text": "engine overloaded"}), None, "engine overloaded", 0),
        ((502, {"text": '{"error": "bad gateway"}'}), None, '{"error": "bad gateway"}', 0),
        ((200, {"text": "<html>proxy</html>"}), None, "<html>proxy</html>", 0),
        (httpx.ConnectError("refused"), False, None, 0),
        (httpx.ReadTimeout("slow"), None, None, 0),
    ],
)
def test_a_failed_call_is_logged_with_what_came_back_and_booked_by_whether_it_reached_the_engine(
    tmp_path, monkeypatch, answer, reached, response, tokens
):
    _post_answering(monkeypatch, answer)
    clock = iter([0.0, 3600.0])
    monkeypatch.setattr(generator_module.time, "monotonic", lambda: next(clock))
    ledger, log = CostLedger(gpus={"m": 8}), CallLog(tmp_path / "calls.jsonl")
    with pytest.raises((ReplyError, httpx.TransportError)):
        Generator(ChatClient(base_url="http://x/v1", model="m"), ledger, log).ask(
            [{"role": "user", "content": "q"}], _Answer
        )
    [call] = read_calls(tmp_path / "calls.jsonl")
    assert call.reply is None and call.response == response
    assert call.error and call.stage == "generate" and call.prompt_tokens == tokens
    cost = ledger.to_dict()["m"]
    assert (cost["calls"], cost["failed"], cost["unknown_usage"], cost["prompt_tokens"]) == (
        1, 1, int(reached is None), tokens)  # fmt: skip
    assert ledger.total_gpu_hours == pytest.approx(8.0 if reached else 0.0)


def test_the_logged_response_keeps_fields_beside_the_content(tmp_path, monkeypatch):
    body = {"choices": [{"message": {"content": '{"failed": false}', "reasoning_content": "first I check"}}]}
    _post_answering(monkeypatch, (200, {"json": body}))
    log = CallLog(tmp_path / "calls.jsonl")
    Generator(ChatClient(base_url="http://x/v1", model="m"), CostLedger(), log).ask([], _Answer)
    [call] = read_calls(tmp_path / "calls.jsonl")
    assert call.reply == '{"failed": false}' and "first I check" in call.response and call.status == 200


def test_a_reply_its_check_refuses_is_logged_with_the_refusal(tmp_path, monkeypatch):
    _post_answering(monkeypatch, (200, {"json": {"choices": [{"message": {"content": '{"failed": true}'}}]}}))
    log = CallLog(tmp_path / "calls.jsonl")

    def refuse(reply):
        raise ValueError("no requirement quotes the instruction")

    with pytest.raises(ValueError):
        Generator(ChatClient(base_url="http://x/v1", model="m"), CostLedger(), log).ask(
            [], _Answer, stage="near_misses", check=refuse
        )
    [call] = read_calls(tmp_path / "calls.jsonl")
    assert call.stage == "near_misses" and call.error == "ValueError: no requirement quotes the instruction"


def test_a_stage_key_books_calls_apart_at_the_models_price():
    ledger = CostLedger({"paid": (2.0, 10.0)})
    ledger.add("paid", Completion(text="", prompt_tokens=1_000_000, completion_tokens=0), wall_s=1, key="paid judge")
    assert set(ledger.models) == {"paid judge"} and ledger.models["paid judge"].usd == pytest.approx(2.0)


def _post_playing(monkeypatch, answers):
    sent = []

    def post(url, **kwargs):
        sent.append(url)
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return httpx.Response(answer[0], **answer[1], request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(transport, "BACKOFF_S", 0.0)
    return sent


_OK = (200, {"json": {"choices": [{"message": {"content": '{"failed": false}'}}], "usage": {"prompt_tokens": 3}}})


def test_a_call_whose_connection_drops_is_resent_each_lost_attempt_booked_failed_and_named_on_the_logged_call(
    tmp_path, monkeypatch
):
    sent = _post_playing(monkeypatch, [httpx.ReadError(""), httpx.RemoteProtocolError("Server disconnected"), _OK])
    ledger, log = CostLedger(gpus={"m": 8}), CallLog(tmp_path / "calls.jsonl")
    reply = Generator(ChatClient(base_url="http://x/v1", model="m"), ledger, log, resends=3).ask(
        [{"role": "user", "content": "q"}], _Answer
    )
    assert reply == _Answer(failed=False) and len(sent) == 3
    calls = read_calls(tmp_path / "calls.jsonl")
    *lost, call = calls
    assert call.error is None and call.prompt_tokens == 3
    assert [r.split("(")[0] for r in call.context["retries"]] == ["ReadError", "RemoteProtocolError"]
    assert [(c.context["resent_as"], c.context["reached"], c.error.split(":")[0]) for c in lost] == [
        (call.call_id, None, "ReadError"),
        (call.call_id, None, "RemoteProtocolError"),
    ]
    assert lost[0].started_at < lost[1].started_at < call.started_at
    counts = ("calls", "failed", "unknown_usage", "prompt_tokens")
    live = ledger.to_dict()["m"]
    assert tuple(live[k] for k in counts) == (3, 2, 2, 3)
    # a report rebuilt from the log alone counts the same
    rebuilt = pipeline.replay(calls, {"m": 8}, key=lambda c: c.stage).to_dict()["m generate"]
    assert tuple(rebuilt[k] for k in counts) == tuple(live[k] for k in counts)


def test_a_generator_resends_nothing_unless_its_caller_says_its_endpoint_keeps_no_state(tmp_path, monkeypatch):
    sent = _post_playing(monkeypatch, [httpx.ReadError("")])
    with pytest.raises(httpx.ReadError):
        Generator(ChatClient(base_url="http://x/v1", model="m", api_key="k"), CostLedger()).ask(
            [{"role": "user", "content": "q"}], _Answer
        )
    assert len(sent) == 1


def test_a_call_that_keeps_dropping_is_resent_a_bounded_number_of_times_and_an_error_reply_never(
    tmp_path, monkeypatch
):
    sent = _post_playing(monkeypatch, [httpx.ConnectError("refused")] * (transport.STATELESS_RESENDS + 1))
    ledger, log = CostLedger(), CallLog(tmp_path / "calls.jsonl")
    with pytest.raises(httpx.ConnectError):
        Generator(ChatClient(base_url="http://x/v1", model="m"), ledger, log, resends=3).ask(
            [{"role": "user", "content": "q"}], _Answer
        )
    *lost, call = read_calls(tmp_path / "calls.jsonl")
    assert len(lost) == 3 and all(c.context["reached"] is False for c in lost)
    assert len(sent) == transport.STATELESS_RESENDS + 1 and len(call.context["retries"]) == transport.STATELESS_RESENDS
    assert ledger.to_dict()["m"]["failed"] == transport.STATELESS_RESENDS + 1
    assert call.context["reached"] is False
    sent = _post_playing(monkeypatch, [(500, {"text": "engine overloaded"})])
    with pytest.raises(ReplyError):
        Generator(ChatClient(base_url="http://x/v1", model="m"), CostLedger()).ask(
            [{"role": "user", "content": "q"}], _Answer
        )
    assert len(sent) == 1


@pytest.mark.parametrize(
    "answers",
    [
        [httpx.ReadError("")] * (transport.STATELESS_RESENDS + 1),
        [httpx.ConnectError("refused")] * (transport.STATELESS_RESENDS + 1),
        [httpx.ReadError(""), (503, {"text": "<html>gateway</html>"})],
        [httpx.ReadError(""), (500, {"text": json.dumps(_ENGINE_ERROR)})],
    ],
)
def test_a_report_rebuilt_from_the_log_of_a_call_that_ended_failing_books_what_the_live_ledger_did(
    tmp_path, monkeypatch, answers
):
    _post_playing(monkeypatch, answers)
    ledger, log = CostLedger(gpus={"m": 8}), CallLog(tmp_path / "calls.jsonl")
    with pytest.raises((ReplyError, httpx.TransportError)):
        Generator(ChatClient(base_url="http://x/v1", model="m"), ledger, log, resends=3).ask(
            [{"role": "user", "content": "q"}], _Answer
        )
    counts = ("calls", "failed", "unknown_usage", "prompt_tokens")
    live = ledger.to_dict()["m"]
    rebuilt = pipeline.replay(read_calls(tmp_path / "calls.jsonl"), {"m": 8}, key=lambda c: c.stage)
    assert tuple(rebuilt.to_dict()["m generate"][k] for k in counts) == tuple(live[k] for k in counts)
    assert rebuilt.total_gpu_hours == pytest.approx(ledger.total_gpu_hours, abs=1e-6)
