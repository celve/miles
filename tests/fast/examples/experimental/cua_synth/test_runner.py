"""The runner: the CLI end to end against a local OpenAI-compatible stub, and run()'s edge paths."""

import http.server
import json
import threading
import time
from pathlib import Path

import httpx
import pytest

from examples.experimental.cua_synth.calls import CallLog, read_calls
from examples.experimental.cua_synth.fake import FakeSubstrate, checks, set_ops
from examples.experimental.cua_synth.generator import Completion, CostLedger, Generator
from examples.experimental.cua_synth.record import Candidate
from examples.experimental.cua_synth.runner import _Pool, main, run
from examples.experimental.cua_synth.splits import SplitError, SplitFile, assign_splits
from examples.experimental.cua_synth.strategy import Request, ZeroShot
from examples.experimental.cua_synth.substrate import CandidateError, InfraError, World

GOOD_ORACLE = set_ops((["flag"], 1))
GOOD_VERIFIER = checks({"path": ["flag"], "equals": 1}, {"only_changed": [["flag"]]})


def _candidate(verifier, oracle=GOOD_ORACLE) -> str:
    return json.dumps(
        {
            "instruction": "Set the flag to 1.",
            "verifier": verifier.model_dump(),
            "oracle": oracle.model_dump(),
            "probes": [
                {"name": "two", "kind": "wrong_value", "script": set_ops((["flag"], 2)).model_dump()},
                {"name": "other", "kind": "wrong_entity", "script": set_ops((["other"], 1)).model_dump()},
            ],
        }
    )


REPLIES = [
    _candidate(GOOD_VERIFIER),
    "I cannot do that.",
    _candidate(checks()),
    _candidate(GOOD_VERIFIER),
    _candidate(checks({"changed": True})),
    f"```json\n{_candidate(GOOD_VERIFIER)}\n```",
]


@pytest.fixture
def endpoint():
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, self.headers.get("Authorization"), body))
            reply = {
                "choices": [{"message": {"content": REPLIES[len(seen) - 1], "reasoning_content": "thinking"}}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 100},
            }
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1", seen
    server.shutdown()


def _jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_cli_writes_admitted_rejected_invalid_and_a_costed_summary(tmp_path, endpoint, monkeypatch):
    base_url, seen = endpoint
    monkeypatch.setenv("TEST_SYNTH_KEY", "sk-secret")
    out = tmp_path / "run"
    summary = main(
        [
            "--substrate", "fake", "--count", "6", "--out", str(out), "--split-file", str(tmp_path / "splits.json"),
            "--held-out-fraction", "0", "--base-url", base_url, "--model", "m", "--api-key-env", "TEST_SYNTH_KEY", "--price", "m=1,10", "--no-near-misses",
        ]
    )  # fmt: skip

    assert {(path, auth, body["model"]) for path, auth, body in seen} == {
        ("/v1/chat/completions", "Bearer sk-secret", "m")
    }
    assert (summary["admitted"], summary["rejected"], summary["invalid"], summary["aborted"]) == (3, 2, 1, 0)
    assert summary["rejection_causes"] == {"invalid_candidate": 1, "untouched_not_zero": 1, "probe_not_zero": 1}
    assert summary["yield"] == pytest.approx(0.5)
    assert summary["total_usd"] == pytest.approx(6 * (1000 * 1 + 100 * 10) / 1e6)
    assert summary["usd_per_admitted"] == pytest.approx(summary["total_usd"] / 3)
    assert json.loads((out / "summary.json").read_text()) == summary

    splits = SplitFile.model_validate_json((tmp_path / "splits.json").read_text())
    admitted = _jsonl(out / "admitted.jsonl")
    assert len({r["world_id"] for r in admitted}) == 3
    for r in admitted:
        assert r["gate"]["status"] == "admitted" and r["native"]["task_id"] == r["id"]
        assert r["world_family"] == splits.worlds[r["world_id"]] and r["split"] == splits.families[r["world_family"]]
        assert r["provenance"]["generator_model"] == "m" and len(r["provenance"]["prompt_hash"]) == 16
    rejected = sorted(r["gate"]["reason"] for r in _jsonl(out / "rejected.jsonl"))
    assert rejected == ["probe_not_zero:two", "untouched_not_zero"]
    assert _jsonl(out / "invalid.jsonl")[0]["raw"] == "I cannot do that."
    assert not any("sk-secret" in p.read_text() for p in out.iterdir())

    with pytest.raises(FileExistsError):
        main(["--substrate", "fake", "--count", "1", "--out", str(out), "--split-file", str(tmp_path / "splits.json"),
              "--base-url", base_url, "--model", "m"])  # fmt: skip


def test_cli_logs_every_calls_full_prompt_and_reply_and_books_gpu_hours(tmp_path, endpoint):
    base_url, seen = endpoint
    out = tmp_path / "run"
    summary = main(
        [
            "--substrate", "fake", "--count", "6", "--out", str(out), "--split-file", str(tmp_path / "splits.json"),
            "--held-out-fraction", "0", "--base-url", base_url, "--model", "m", "--gpus", "m=8", "--no-near-misses",
        ]
    )  # fmt: skip

    calls = read_calls(out / "calls.jsonl")
    assert sorted(c.reply for c in calls) == sorted(REPLIES)
    assert sorted(json.dumps(c.messages) for c in calls) == sorted(json.dumps(body["messages"]) for _, _, body in seen)
    assert all(
        c.model == "m" and (c.prompt_tokens, c.completion_tokens) == (1000, 100) and c.wall_s > 0 for c in calls
    )
    assert all(json.loads(c.response)["choices"][0]["message"]["reasoning_content"] == "thinking" for c in calls)
    invalid = next(c for c in calls if c.reply == "I cannot do that.")
    assert invalid.error.startswith("InvalidCandidate") and invalid.context["world_id"]
    by_id = {c.call_id: c for c in calls}
    for r in _jsonl(out / "admitted.jsonl"):
        assert by_id[r["provenance"]["call_id"]].reply in REPLIES
    assert summary["total_gpu_hours"] > 0 and summary["unbooked_models"] == []
    assert summary["cost"]["m"]["gpu_hours"] == pytest.approx(summary["total_gpu_hours"])


def test_cli_lists_a_model_with_no_price_and_no_gpus_as_unbooked(tmp_path, endpoint):
    base_url, _ = endpoint
    summary = main(
        [
            "--substrate", "fake", "--count", "1", "--out", str(tmp_path / "run"), "--split-file",
            str(tmp_path / "splits.json"), "--held-out-fraction", "0", "--base-url", base_url, "--model", "m",
            "--no-near-misses",
        ]
    )  # fmt: skip
    assert summary["unbooked_models"] == ["m"] and summary["cost"]["m"]["gpu_hours"] is None


class _FailingClient:
    model = "down"

    def complete(self, messages):
        raise httpx.ConnectError("connection refused")


def test_a_failed_generator_call_is_written_with_its_cause_and_logged(tmp_path):
    # a connection error past its resends, as a refused call ends
    sub = FakeSubstrate({"w1": ("f1", {})})
    log = CallLog(tmp_path / "calls.jsonl")
    summary = run(substrate=sub, strategy=ZeroShot(), generator=Generator(_FailingClient(), CostLedger(), log, resends=0),
                  split_file=assign_splits(sub.list_worlds(), held_out_fraction=0, seed="s"), count=1,
                  out_dir=tmp_path / "run")  # fmt: skip
    assert summary["generator_error"] == 1 and summary["rejection_causes"] == {"generator_error": 1}
    [row] = _jsonl(tmp_path / "run" / "generator_error.jsonl")
    assert row["world_id"] == "w1" and row["error"] == "ConnectError: connection refused"
    [call] = read_calls(tmp_path / "calls.jsonl")
    assert call.reply is None and call.error == row["error"] and call.call_id == row["provenance"]["call_id"]
    assert call.messages and call.messages[-1]["role"] == "user"


class _ScriptedClient:
    model = "scripted"

    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0

    def complete(self, messages):
        self.calls += 1
        return Completion(text=self.replies.pop(0))


def _run(tmp_path, substrate, replies):
    client = _ScriptedClient(replies)
    summary = run(
        substrate=substrate,
        strategy=ZeroShot(),
        generator=Generator(client, CostLedger()),
        split_file=assign_splits(substrate.list_worlds(), held_out_fraction=0, seed="s"),
        count=len(replies),
        out_dir=tmp_path / "run",
    )
    return summary, client


@pytest.mark.parametrize(
    "pool",
    [[World(id="w1", family="f1")], [World(id="w1", family="f2"), World(id="w2", family="f2")]],
    ids=["uncovered", "refamilied"],
)
def test_run_refuses_a_pool_its_split_file_does_not_cover_before_generating(tmp_path, pool):
    split_file = assign_splits(pool, held_out_fraction=0.5, seed="s")
    client = _ScriptedClient([_candidate(GOOD_VERIFIER)])
    with pytest.raises(SplitError):
        run(substrate=FakeSubstrate({"w1": ("f1", {}), "w2": ("f2", {})}), strategy=ZeroShot(),
            generator=Generator(client, CostLedger()), split_file=split_file, count=1, out_dir=tmp_path / "run")  # fmt: skip
    assert client.calls == 0


def test_run_writes_its_own_call_log_when_the_generator_has_none(tmp_path):
    summary, client = _run(tmp_path, FakeSubstrate({"w1": ("f1", {})}), [_candidate(GOOD_VERIFIER)])
    [call] = read_calls(tmp_path / "run" / "calls.jsonl")
    [record] = _jsonl(tmp_path / "run" / "admitted.jsonl")
    assert record["provenance"]["call_id"] == call.call_id and call.reply == _candidate(GOOD_VERIFIER)


def test_a_rejected_candidate_does_not_block_its_corrected_retry(tmp_path):
    wrong_oracle = _candidate(GOOD_VERIFIER, oracle=set_ops((["flag"], 3)))
    replies = [wrong_oracle, wrong_oracle, _candidate(GOOD_VERIFIER), _candidate(GOOD_VERIFIER)]
    summary, _ = _run(tmp_path, FakeSubstrate({"w1": ("f1", {}), "w2": ("f2", {})}), replies)
    assert (summary["rejected"], summary["admitted"]) == (2, 2)
    assert "duplicate" not in summary["rejection_causes"]


def test_a_reply_with_a_lone_surrogate_is_logged_invalid_and_the_run_goes_on(tmp_path):
    bad = _candidate(GOOD_VERIFIER)[:-1] + ', "reset": {"label": "\\ud800"}}'
    summary, _ = _run(tmp_path, FakeSubstrate({"w1": ("f1", {})}), [bad, _candidate(GOOD_VERIFIER)])
    assert (summary["invalid"], summary["admitted"]) == (1, 1)
    assert _jsonl(tmp_path / "run" / "invalid.jsonl")[0]["raw"] == bad


def test_a_failed_native_conversion_is_aborted_and_the_run_finishes(tmp_path):
    class BrokenNative(FakeSubstrate):
        def to_native(self, record):
            raise InfraError("converter down")

    summary, _ = _run(tmp_path, BrokenNative({"w1": ("f1", {})}), [_candidate(GOOD_VERIFIER)])
    assert (summary["admitted"], summary["aborted"]) == (0, 1)
    (row,) = _jsonl(tmp_path / "run" / "aborted.jsonl")
    assert row["gate"]["reason"].startswith("infra:to_native:InfraError") and row["native"] is None
    assert (tmp_path / "run" / "admitted.jsonl").read_text() == ""


def test_a_native_conversion_the_candidate_breaks_is_rejected_not_aborted(tmp_path):
    class BadRecord(FakeSubstrate):
        def to_native(self, record):
            raise CandidateError("reset step 0 has type 'googledrive'")

    summary, _ = _run(tmp_path, BadRecord({"w1": ("f1", {})}), [_candidate(GOOD_VERIFIER)])
    assert (summary["admitted"], summary["rejected"], summary["aborted"]) == (0, 1, 0)
    (row,) = _jsonl(tmp_path / "run" / "rejected.jsonl")
    assert row["gate"]["reason"] == "candidate_error:to_native: reset step 0 has type 'googledrive'"


def test_cli_makes_no_generator_call_on_a_split_file_with_an_unassigned_family(tmp_path, endpoint):
    base_url, seen = endpoint
    split_path = tmp_path / "splits.json"
    worlds = {w.id: w.family for w in FakeSubstrate().list_worlds()}
    split_path.write_text(json.dumps({"seed": "s", "held_out_fraction": 0.5, "families": {}, "worlds": worlds}))
    with pytest.raises(ValueError, match="families with no split"):
        main(["--substrate", "fake", "--count", "1", "--out", str(tmp_path / "run"), "--split-file", str(split_path),
              "--base-url", base_url, "--model", "m"])  # fmt: skip
    assert seen == []


def test_run_refuses_a_request_for_a_world_outside_the_pool_before_generating(tmp_path):
    class Stale:
        name = "stale"

        def requests(self, substrate, worlds, count, rng):
            yield Request(world_id="outside", messages=[{"role": "user", "content": "x"}], strategy=self.name)

    client = _ScriptedClient([_candidate(GOOD_VERIFIER)])
    sub = FakeSubstrate({"w1": ("f1", {})})
    with pytest.raises(SplitError, match="not in the pool"):
        run(substrate=sub, strategy=Stale(), generator=Generator(client, CostLedger()),
            split_file=assign_splits(sub.list_worlds(), held_out_fraction=0.5, seed="s"), count=1,
            out_dir=tmp_path / "run")  # fmt: skip
    assert client.calls == 0


def test_an_output_failure_after_conversion_is_not_reported_as_a_converter_abort(tmp_path):
    class Unserializable(FakeSubstrate):
        def to_native(self, record):
            return {"handle": object()}

    with pytest.raises(Exception, match="serialize"):
        _run(tmp_path, Unserializable({"w1": ("f1", {})}), [_candidate(GOOD_VERIFIER)])
    assert (tmp_path / "run" / "aborted.jsonl").read_text() == ""


def _wait_for(path, needle: str, timeout: float = 2.0) -> bool:
    """Poll an output file the runner flushes per record, so a worker can wait on work the books really recorded."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists() and needle in path.read_text():
            return True
        time.sleep(0.01)
    return False


class _SlowFast(FakeSubstrate):
    """The slow world's first check waits until the fast world's admission is in the output file."""

    def __init__(self, out: str):
        super().__init__({"slow": ("slow", {}), "fast": ("fast", {})})
        self.admitted, self.waited = Path(out) / "admitted.jsonl", False

    def verify(self, session, record):
        if session["world_id"] == "slow" and not self.waited:
            self.waited = True
            _wait_for(self.admitted, '"world_id":"fast"')
        return super().verify(session, record)


class _Fixed:
    """Yields one strategy-built candidate per (world_id, oracle) pair, in order."""

    name = "fixed"

    def __init__(self, items=(("slow", None), ("fast", None))):
        self.items = items

    def requests(self, substrate, worlds, count, rng):
        for world_id, oracle in self.items:
            body = _candidate(GOOD_VERIFIER, oracle=oracle or GOOD_ORACLE)
            yield Request(
                world_id=world_id, messages=[], strategy=self.name, candidate=Candidate.model_validate_json(body)
            )


def test_cli_concurrency_records_a_fast_candidate_before_a_slow_one(tmp_path, monkeypatch):
    for var in ("CUA_SYNTH_BASE_URL", "CUA_SYNTH_MODEL"):
        monkeypatch.delenv(var, raising=False)
    out = tmp_path / "run"
    summary = main(
        [
            "--substrate", f"{__name__}:_SlowFast", "--substrate-kwargs", json.dumps({"out": str(out)}),
            "--strategy", f"{__name__}:_Fixed", "--count", "2", "--out", str(out),
            "--split-file", str(tmp_path / "splits.json"), "--held-out-fraction", "0", "--concurrency", "2",
        ]
    )  # fmt: skip
    assert [r["world_id"] for r in _jsonl(out / "admitted.jsonl")] == ["fast", "slow"]
    assert (summary["admitted"], summary["rejected"], summary["aborted"]) == (2, 0, 0)


def test_default_concurrency_runs_everything_on_the_callers_thread(tmp_path):
    seen = set()

    class Recording(FakeSubstrate):
        def open(self, world_id):
            seen.add(threading.get_ident())
            return super().open(world_id)

    class Screened(_Fixed):
        def screen(self, request, candidate):
            seen.add(threading.get_ident())

    sub = Recording({"slow": ("slow", {}), "fast": ("fast", {})})
    summary = run(substrate=sub, strategy=Screened(), generator=None, out_dir=tmp_path / "run", count=2,
                  split_file=assign_splits(sub.list_worlds(), held_out_fraction=0, seed="s"))  # fmt: skip
    assert summary["admitted"] == 2 and seen == {threading.get_ident()}


class _SlowWrongOracle(FakeSubstrate):
    """A wrong oracle (flag 3) runs only once the corrected twin with the same task id has been admitted."""

    def __init__(self, out: Path, wait: bool):
        super().__init__({"w": ("f", {})})
        self.admitted, self.wait = out / "admitted.jsonl", wait

    def run_script(self, session, script):
        if self.wait and '"value": 3' in script.source:
            _wait_for(self.admitted, '"world_id":"w"')
        return super().run_script(session, script)


@pytest.mark.parametrize("concurrency", [1, 2])
def test_a_completed_rejection_is_logged_even_when_its_twin_is_admitted_first(tmp_path, concurrency):
    out = tmp_path / "run"
    sub = _SlowWrongOracle(out, wait=concurrency > 1)
    strategy = _Fixed((("w", set_ops((["flag"], 3))), ("w", None)))
    summary = run(substrate=sub, strategy=strategy, generator=None, out_dir=out, count=2, concurrency=concurrency,
                  split_file=assign_splits(sub.list_worlds(), held_out_fraction=0, seed="s"))  # fmt: skip
    assert (summary["admitted"], summary["rejected"], summary["rejection_causes"]) == (1, 1, {"oracle_not_one": 1})
    assert [r["gate"]["reason"] for r in _jsonl(out / "rejected.jsonl")] == ["oracle_not_one"]


def test_a_split_refusal_mid_run_still_records_submitted_work_and_a_summary(tmp_path):
    out = tmp_path / "run"
    sub = FakeSubstrate({"w": ("f", {})})
    strategy = _Fixed((("w", None), ("outside", None)))
    with pytest.raises(SplitError, match="not in the pool"):
        run(substrate=sub, strategy=strategy, generator=None, out_dir=out, count=2, concurrency=2,
            split_file=assign_splits(sub.list_worlds(), held_out_fraction=0, seed="s"))  # fmt: skip
    assert [r["world_id"] for r in _jsonl(out / "admitted.jsonl")] == ["w"]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["admitted"] == 1 and summary["error"].startswith("SplitError")


class _ByWorldClient:
    """Replies by the world named in the prompt, so outcomes do not depend on call order."""

    model = "by-world"

    def __init__(self, barrier: threading.Barrier | None = None):
        self.barrier, self.calls, self._lock = barrier, 0, threading.Lock()

    def complete(self, messages):
        with self._lock:
            self.calls += 1
        if self.barrier is not None:
            self.barrier.wait()
        world, i = messages[0]["content"].split(":")
        verifier = GOOD_VERIFIER if int(world[1:]) % 2 == 0 else checks()
        body = json.loads(_candidate(verifier))
        body["instruction"] = f"Set the flag to 1 ({i})."
        return Completion(text=json.dumps(body), prompt_tokens=100, completion_tokens=10)


class _EveryWorld:
    name = "every_world"

    def requests(self, substrate, worlds, count, rng):
        for i in range(count):
            world = worlds[i % len(worlds)].id
            yield Request(world_id=world, messages=[{"role": "user", "content": f"{world}:{i}"}], strategy=self.name)


def test_concurrent_run_overlaps_and_matches_a_serial_run(tmp_path):
    sub = FakeSubstrate({f"w{i}": (f"f{i}", {}) for i in range(4)})
    split_file = assign_splits(sub.list_worlds(), held_out_fraction=0, seed="s")
    results = {}
    for concurrency, barrier in ((1, None), (8, threading.Barrier(8, timeout=5))):
        client = _ByWorldClient(barrier)
        generator = Generator(client, CostLedger({"by-world": (1.0, 10.0)}))
        out = tmp_path / f"c{concurrency}"
        summary = run(substrate=sub, strategy=_EveryWorld(), generator=generator, split_file=split_file, count=24,
                      out_dir=out, concurrency=concurrency)  # fmt: skip
        admitted = sorted(r["id"] for r in _jsonl(out / "admitted.jsonl"))
        rejected = sorted((r["id"], r["gate"]["reason"]) for r in _jsonl(out / "rejected.jsonl"))
        del summary["wall_s"], summary["cost"]["by-world"]["wall_s"]
        results[concurrency] = (summary, admitted, rejected)
    assert results[1] == results[8]
    summary, admitted, rejected = results[8]
    assert (summary["admitted"], summary["rejected"], len(admitted), len(rejected)) == (12, 12, 12, 12)
    assert summary["cost"]["by-world"]["calls"] == 24
    assert summary["cost"]["by-world"]["prompt_tokens"] == 2400
    assert summary["total_usd"] == pytest.approx(24 * (100 * 1 + 10 * 10) / 1e6)


def test_pool_hands_outcomes_over_in_the_order_their_work_completed():
    taken, gates = [], [threading.Event() for _ in range(5)]
    pool = _Pool(8, taken.append)
    for i in reversed(range(5)):
        pool.submit(lambda i=i: (gates[i].wait(5), i)[1])
    for i in range(5):
        gates[i].set()
        assert _poll(lambda n=i + 1: pool.done.qsize() == n)
    pool.drain()
    assert taken == [0, 1, 2, 3, 4]


def _poll(condition, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.001)
    return False


def test_a_strategy_mutating_a_yielded_request_cannot_reach_a_held_out_world(tmp_path):
    sub = FakeSubstrate({"a": ("fa", {}), "b": ("fb", {})})
    split_file = assign_splits(sub.list_worlds(), held_out_fraction=0.5, seed="s")
    held = next(w for w, (_, split) in split_file.assignments(sub.list_worlds()).items() if split == "held_out")
    entered, mutated, prompts, opened = threading.Event(), threading.Event(), [], []

    class Client:
        model = "stub"

        def complete(self, messages):
            entered.set()
            mutated.wait(timeout=2)
            prompts.append(messages[0]["content"])
            return Completion(text=_candidate(GOOD_VERIFIER))

    class Recording(FakeSubstrate):
        def open(self, world_id):
            opened.append(world_id)
            return super().open(world_id)

    class Reusing:
        name = "reusing"

        def requests(self, substrate, worlds, count, rng):
            req = Request(world_id=worlds[0].id, messages=[{"role": "user", "content": "train"}], strategy=self.name)
            yield req
            entered.wait(timeout=2)
            req.world_id, req.messages[0]["content"] = held, "held"
            mutated.set()
            yield req

    sub = Recording({"a": ("fa", {}), "b": ("fb", {})})
    with pytest.raises(SplitError):
        run(substrate=sub, strategy=Reusing(), generator=Generator(Client(), CostLedger()), split_file=split_file,
            count=2, out_dir=tmp_path / "run", concurrency=2)  # fmt: skip
    assert prompts == ["train"] and held not in opened and opened


def test_a_failure_while_recording_submitted_work_does_not_replace_the_split_refusal(tmp_path):
    class Raising(_Fixed):
        def screen(self, request, candidate):
            raise RuntimeError("screen broke")

    out = tmp_path / "run"
    sub = FakeSubstrate({"w": ("f", {})})
    with pytest.raises(SplitError):
        run(substrate=sub, strategy=Raising((("w", None), ("outside", None))), generator=None, out_dir=out, count=2,
            concurrency=2, split_file=assign_splits(sub.list_worlds(), held_out_fraction=0, seed="s"))  # fmt: skip
    summary = json.loads((out / "summary.json").read_text())
    assert summary["error"].startswith("SplitError") and summary["drain_error"] == "RuntimeError: screen broke"


def test_cli_timeout_reaches_the_generator_call(tmp_path, monkeypatch):
    from examples.experimental.cua_synth import generator

    timeouts = []

    def post(url, json, headers, timeout):
        timeouts.append(timeout)
        raise httpx.ReadTimeout("slow")

    monkeypatch.setattr(generator.httpx, "post", post)
    main(["--substrate", "fake", "--count", "1", "--out", str(tmp_path / "run"), "--split-file", str(tmp_path / "s.json"),
          "--held-out-fraction", "0", "--base-url", "http://x/v1", "--model", "m", "--timeout-s", "1800"])  # fmt: skip
    assert timeouts == [1800]
