"""Each strategy end to end through run() on the fake substrate with a stub generator, and the train-only guard."""

import http.server
import json
import threading

import pytest
from examples.experimental.cua_synth.fake import checks, instruction_for, set_ops
from examples.experimental.cua_synth.generator import CostLedger, Generator
from examples.experimental.cua_synth.record import Candidate, GateResult, Provenance, TaskRecord
from examples.experimental.cua_synth.runner import main, run
from examples.experimental.cua_synth.splits import SplitError
from examples.experimental.cua_synth.strategies.common import PlannedRequest
from examples.experimental.cua_synth.strategies.failure_driven import FailureDriven
from examples.experimental.cua_synth.strategies.parameter_variation import ParameterVariation
from examples.experimental.cua_synth.strategies.trajectory import OutcomeCheck, Step, Trajectory
from examples.experimental.cua_synth.strategies.two_app_handoff import TwoAppHandoff
from examples.experimental.cua_synth.strategy import ZeroShot
from tests.fast.examples.experimental.cua_synth.strategies.stub import (
    HELD_OUT_SECRET,
    SPLITS,
    OfficeSubstrate,
    StubClient,
)


def parent_record(world_id, instruction=None, split="train", path=("crm", "contacts", "alice", "phone"), value="555"):
    """A gated parent; with no instruction it gets the fake's template, so the structural path can bind it."""
    path = list(path)
    cand = Candidate(
        instruction=instruction or instruction_for(json.loads(set_ops((path, value)).source)),
        verifier=checks({"path": path, "equals": value}, {"only_changed": [path]}),
        oracle=set_ops((path, value)),
    )
    rec = TaskRecord.from_candidate(
        cand, substrate="fake", world_id=world_id, world_family=SPLITS.worlds.get(world_id, "crm"), split=split,
        provenance=Provenance(strategy="zero_shot"),
    )  # fmt: skip
    return rec.model_copy(update={"gate": GateResult(status="admitted")})


def write_jsonl(path, rows):
    path.write_text("".join(r.model_dump_json() + "\n" for r in rows))
    return str(path)


def trajectories(tmp_path):
    def traj(i, world, task, success, checks=(), steps=(), instruction=None):
        return Trajectory(
            id=f"t{i}", source="test", world_id=world, task_id=task, success=success, instruction=instruction,
            checks=[OutcomeCheck(name=n, passed=p) for n, p in checks], steps=[Step(action=a) for a in steps],
        )  # fmt: skip

    rows = [
        traj(
            0, "office-a", "call_and_mail", False, [("phoned", True), ("mailed", False)], instruction="Call then mail."
        ),
        traj(1, "office-a", "set_city", True),
        traj(2, "office-a", "set_phone", True),
        traj(3, "shop-a", "restock", False, steps=["open", "click pear", "type 0"]),
        traj(4, "shop-a", "restock", True, steps=["open", "click pear", "type 5"]),
        traj(5, "vault-a", "leak", False, [("found", True), ("sent", False)], instruction=HELD_OUT_SECRET),
        traj(6, "vault-a", "a", True, instruction=HELD_OUT_SECRET),
        traj(7, "vault-a", "b", True, instruction=HELD_OUT_SECRET),
    ]
    return write_jsonl(tmp_path / "traj.jsonl", rows)


def catalog(tmp_path, *, leave_out=()):
    """The train-task map for `trajectories`: every task listed in its world, unless left out."""
    rows = [
        (json.loads(line)["task_id"], json.loads(line)["world_id"])
        for line in (tmp_path / "traj.jsonl").read_text().splitlines()
    ]
    path = tmp_path / "catalog.jsonl"
    path.write_text(
        "".join(json.dumps({"task_id": t, "world_id": w}) + "\n" for t, w in dict(rows).items() if t not in leave_out)
    )
    return str(path)


DRAFT_BODY = ("mail", "drafts", "d1", "body")


def strategies(tmp_path):
    parents = [
        parent_record("office-a"),
        parent_record("office-a", path=DRAFT_BODY, value="meet at noon"),
        parent_record("vault-a", HELD_OUT_SECRET, split="held_out", path=("crm", "contacts", "zed", "phone")),
    ]
    path = write_jsonl(tmp_path / "parents.jsonl", parents)
    return {
        "parameter_variation": ParameterVariation(parents=path),
        "failure_driven": FailureDriven(trajectories=trajectories(tmp_path), catalog=catalog(tmp_path)),
        "two_app_handoff": TwoAppHandoff(parents=path),
        "two_app_handoff_model": TwoAppHandoff(),
    }


def _jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize(
    "name, count",
    [("parameter_variation", 3), ("failure_driven", 8), ("two_app_handoff", 3), ("two_app_handoff_model", 4)],
)
def test_stub_dry_run_admits_well_formed_candidates_on_train_worlds_only(tmp_path, name, count):
    sub = OfficeSubstrate()
    client = StubClient(sub)
    strategy = strategies(tmp_path)[name]
    out = tmp_path / "run"
    summary = run(substrate=sub, strategy=strategy, generator=Generator(client, CostLedger()), split_file=SPLITS,
                  count=count, out_dir=out)  # fmt: skip

    assert (summary["admitted"], summary["rejected"], summary["invalid"], summary["aborted"]) == (count, 0, 0, 0)
    assert (name in ("failure_driven", "two_app_handoff_model")) == (client.prompts != [])
    for row in _jsonl(out / "admitted.jsonl"):
        rec = TaskRecord.model_validate(row)
        assert rec.split == "train" and rec.world_id != "vault-a"
        assert rec.provenance.strategy == name.removesuffix("_model") and [c.name for c in rec.gate.checks][:2] == [
            "untouched",
            "oracle",
        ]
        assert name.startswith("two_app_handoff") or rec.provenance.parent_task
        assert rec.provenance.binding == {"failure_driven": None, "two_app_handoff_model": "model"}.get(
            name, "structural"
        )
    assert not any(HELD_OUT_SECRET in p or "zed" in p.lower() for p in client.prompts)


@pytest.mark.parametrize("name", ["parameter_variation", "failure_driven", "two_app_handoff"])
def test_a_request_for_a_held_out_world_is_refused_before_generating(tmp_path, name):
    sub, client = OfficeSubstrate(), StubClient(OfficeSubstrate())
    inner = strategies(tmp_path)[name]

    class Leaky:
        name = inner.name

        def requests(self, substrate, worlds, count, rng):
            for req in inner.requests(substrate, worlds, count, rng):
                yield PlannedRequest(**{**req.model_dump(), "world_id": "vault-a"})

    with pytest.raises(SplitError, match="not in the pool"):
        run(substrate=sub, strategy=Leaky(), generator=Generator(client, CostLedger()), split_file=SPLITS, count=1,
            out_dir=tmp_path / "run")  # fmt: skip
    assert client.prompts == []


def test_zero_shot_sees_only_train_worlds(tmp_path):
    sub, client = OfficeSubstrate(), StubClient(OfficeSubstrate())
    run(substrate=sub, strategy=ZeroShot(), generator=Generator(client, CostLedger()), split_file=SPLITS, count=6,
        out_dir=tmp_path / "run")  # fmt: skip
    assert len(client.prompts) == 6 and not any(HELD_OUT_SECRET in p or "vault" in p for p in client.prompts)


def test_parameter_variants_are_the_parent_with_the_record_swapped(tmp_path):
    parent = parent_record("office-a")
    strategy = ParameterVariation(parents=write_jsonl(tmp_path / "p.jsonl", [parent]))
    run(substrate=OfficeSubstrate(), strategy=strategy, generator=None, split_file=SPLITS, count=2,
        out_dir=tmp_path / "run")  # fmt: skip
    rows = _jsonl(tmp_path / "run" / "admitted.jsonl")
    assert sorted(r["instruction"] for r in rows) == [
        f'Set ["crm", "contacts", "{to}", "phone"] to "555".' for to in ("bob", "carol")
    ]
    for r in rows:
        to = r["instruction"].split('"')[5]
        assert r["oracle"]["source"] == parent.oracle.source.replace('"alice"', f'"{to}"')
        assert r["provenance"]["generator_model"] is None and r["provenance"]["parent_task"] == parent.id


def test_handoffs_write_a_real_value_of_app_a_where_the_parent_wrote_its_literal(tmp_path):
    sub = OfficeSubstrate()
    run(substrate=sub, strategy=strategies(tmp_path)["two_app_handoff"], generator=None, split_file=SPLITS, count=3,
        out_dir=tmp_path / "run")  # fmt: skip
    rows = _jsonl(tmp_path / "run" / "admitted.jsonl")
    contacts = sub.worlds["office-a"][1]["crm"]["contacts"]
    assert sorted(r["instruction"] for r in rows) == [
        f'Set ["mail", "drafts", "d1", "body"] to the city of {who} in crm.' for who in ("alice", "bob", "carol")
    ]
    for r in rows:
        who = r["instruction"].split(" of ")[1].split()[0]
        assert json.loads(r["oracle"]["source"]) == [
            {"op": "set", "path": list(DRAFT_BODY), "value": contacts[who]["city"]}
        ]
        probes = {p["name"]: json.loads(p["script"]["source"])[0] for p in r["probes"]}
        assert probes["wrong_value_from_a"]["path"] == list(DRAFT_BODY)
        assert probes["wrong_value_from_a"]["value"] in {c["city"] for c in contacts.values()} - {
            contacts[who]["city"]
        }
        assert probes["original_value"]["value"] == "meet at noon"
        assert [c["name"] for c in r["gate"]["checks"]] == [
            "untouched",
            "oracle",
            "probe:wrong_value_from_a",
            "probe:original_value",
        ]


def test_screen_rejections_are_counted_and_never_gated(tmp_path):
    sub = OfficeSubstrate()

    def drop_partial(cand):
        return {**cand, "probes": [{**p, "kind": "wrong_value"} for p in cand["probes"]]}

    resets_before = sub.resets
    strategy = FailureDriven(trajectories=trajectories(tmp_path), catalog=catalog(tmp_path), modes=["compose"])
    summary = run(substrate=sub, strategy=strategy, generator=Generator(StubClient(sub, drop_partial), CostLedger()),
                  split_file=SPLITS, count=3, out_dir=tmp_path / "run")  # fmt: skip
    assert (summary["admitted"], summary["rejected"]) == (0, 3)
    assert summary["rejection_causes"] == {"screen_no_partial_probe": 3}
    assert sub.resets == resets_before


def test_a_strategy_that_needs_a_model_without_one_stops_before_generating(tmp_path):
    with pytest.raises(ValueError, match="needs a generator"):
        run(substrate=OfficeSubstrate(), strategy=strategies(tmp_path)["failure_driven"], generator=None,
            split_file=SPLITS, count=1, out_dir=tmp_path / "run")  # fmt: skip


@pytest.fixture
def stub_endpoint():
    stub = StubClient(OfficeSubstrate())

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            data = json.dumps({"choices": [{"message": {"content": stub.complete(body["messages"]).text}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1", stub
    server.shutdown()


def test_cli_runs_a_registered_strategy_with_its_kwargs(tmp_path, stub_endpoint):
    base_url, stub = stub_endpoint
    path = trajectories(tmp_path)
    kwargs = json.dumps({"trajectories": path, "catalog": catalog(tmp_path), "modes": ["compose"]})
    summary = main(
        ["--substrate", f"{OfficeSubstrate.__module__}:OfficeSubstrate", "--strategy", "failure_driven",
         "--strategy-kwargs", kwargs, "--count", "2", "--out", str(tmp_path / "run"),
         "--split-file", str(tmp_path / "splits.json"), "--held-out-fraction", "0", "--base-url", base_url, "--model", "stub", "--no-near-misses"]
    )  # fmt: skip
    assert (summary["strategy"], summary["admitted"], summary["invalid"]) == ("failure_driven", 2, 0)
    assert all("compose" in p for p in stub.prompts)


def test_cli_runs_a_strategy_that_builds_its_own_candidates_without_a_model(tmp_path, monkeypatch):
    monkeypatch.delenv("CUA_SYNTH_BASE_URL", raising=False)
    monkeypatch.delenv("CUA_SYNTH_MODEL", raising=False)
    parents = write_jsonl(tmp_path / "p.jsonl", [parent_record("office-a")])
    summary = main(
        ["--substrate", f"{OfficeSubstrate.__module__}:OfficeSubstrate", "--strategy", "parameter_variation",
         "--strategy-kwargs", json.dumps({"parents": parents}), "--count", "2", "--out", str(tmp_path / "run"),
         "--split-file", str(tmp_path / "splits.json"), "--held-out-fraction", "0"]
    )  # fmt: skip
    assert (summary["admitted"], summary["total_usd"]) == (2, 0)
