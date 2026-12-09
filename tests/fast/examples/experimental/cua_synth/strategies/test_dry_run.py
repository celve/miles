"""Each strategy end to end through run() on the fake substrate with a stub generator, and the train-only guard."""

import http.server
import json
import threading

import pytest
from examples.experimental.cua_synth.fake import checks, set_ops
from examples.experimental.cua_synth.generator import CostLedger, Generator
from examples.experimental.cua_synth.record import Candidate, Provenance, TaskRecord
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


def parent_record(world_id, instruction, split="train", entity="alice", prefix=("crm",)):
    path = [*prefix, "contacts", entity, "phone"]
    cand = Candidate(
        instruction=instruction,
        verifier=checks({"path": path, "equals": "555"}, {"only_changed": [path]}),
        oracle=set_ops((path, "555")),
    )
    family = SPLITS.worlds.get(world_id, "crm")
    return TaskRecord.from_candidate(
        cand, substrate="fake", world_id=world_id, world_family=family, split=split,
        provenance=Provenance(strategy="zero_shot"),
    )  # fmt: skip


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


def strategies(tmp_path):
    parents = [
        parent_record("office-a", "Change Alice's phone to 555."),
        parent_record("vault-a", HELD_OUT_SECRET, split="held_out", entity="zed"),
    ]
    return {
        "parameter_variation": ParameterVariation(parents=write_jsonl(tmp_path / "parents.jsonl", parents)),
        "failure_driven": FailureDriven(trajectories=trajectories(tmp_path)),
        "two_app_handoff": TwoAppHandoff(),
    }


def _jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize("name", ["parameter_variation", "failure_driven", "two_app_handoff"])
def test_stub_dry_run_admits_well_formed_candidates_on_train_worlds_only(tmp_path, name):
    sub = OfficeSubstrate()
    client = StubClient(sub)
    strategy = strategies(tmp_path)[name]
    out = tmp_path / "run"
    summary = run(substrate=sub, strategy=strategy, generator=Generator(client, CostLedger()), split_file=SPLITS,
                  count=8, out_dir=out)  # fmt: skip

    assert (summary["admitted"], summary["rejected"], summary["invalid"], summary["aborted"]) == (8, 0, 0, 0)
    for row in _jsonl(out / "admitted.jsonl"):
        rec = TaskRecord.model_validate(row)
        assert rec.split == "train" and rec.world_id != "vault-a"
        assert rec.provenance.strategy == name and [c.name for c in rec.gate.checks][:2] == ["untouched", "oracle"]
        assert name == "two_app_handoff" or rec.provenance.parent_task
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


def _run_mutated(tmp_path, strategy, mutate):
    sub = OfficeSubstrate()
    return run(substrate=sub, strategy=strategy, generator=Generator(StubClient(sub, mutate), CostLedger()),
               split_file=SPLITS, count=4, out_dir=tmp_path / "run")  # fmt: skip


def test_a_variant_that_only_mentions_the_new_entity_elsewhere_is_not_a_variant(tmp_path):
    d1, d2 = ["mail", "drafts", "d1", "body"], ["mail", "drafts", "d2", "body"]
    unrelated = {
        "instruction": "Set draft d1's body to bob.",
        "verifier": checks({"path": d1, "equals": "bob"}, {"only_changed": [d1]}).model_dump(),
        "oracle": set_ops((d1, "bob")).model_dump(),
        "probes": [{"name": "d2", "kind": "wrong_entity", "script": set_ops((d2, "bob")).model_dump()}],
    }
    summary = _run_mutated(tmp_path, strategies(tmp_path)["parameter_variation"], lambda cand: unrelated)
    assert (summary["admitted"], summary["rejection_causes"]) == (0, {"screen_rebind_not_anchored": 4})


def test_a_handoff_whose_source_probe_skips_the_write_is_refused(tmp_path):
    def write_only_with_a_source_edit_only(cand):
        probes = [p for p in cand["probes"] if p["name"] != "a_source_changed"]
        a = ["crm", "contacts", "alice", "phone"] if "crm" in cand["instruction"].split(" into ")[0] else None
        a = a or ["mail", "drafts", "d1", "to"]
        edit = {"name": "a_source_changed", "kind": "unrelated_write", "script": set_ops((a, "x")).model_dump()}
        b = json.loads(cand["oracle"]["source"])[0]
        verifier = checks({"path": b["path"], "equals": b["value"]}).model_dump()
        return {**cand, "verifier": verifier, "probes": [*probes, edit]}

    summary = _run_mutated(tmp_path, TwoAppHandoff(), write_only_with_a_source_edit_only)
    assert (summary["admitted"], summary["rejection_causes"]) == (
        0,
        {"screen_a_source_changed_not_oracle_plus_edit": 4},
    )


def test_screen_rejections_are_counted_and_never_gated(tmp_path):
    sub = OfficeSubstrate()

    def drop_required_probes(cand):
        return {**cand, "probes": [p for p in cand["probes"] if p["name"] == "no_write"]}

    resets_before = sub.resets
    summary = run(substrate=sub, strategy=TwoAppHandoff(), generator=Generator(StubClient(sub, drop_required_probes), CostLedger()),
                  split_file=SPLITS, count=3, out_dir=tmp_path / "run")  # fmt: skip
    assert (summary["admitted"], summary["rejected"]) == (0, 3)
    assert summary["rejection_causes"] == {"screen_no_wrong_value_from_a_probe": 3}
    assert sub.resets == resets_before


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
    kwargs = json.dumps({"trajectories": trajectories(tmp_path), "modes": ["compose"]})
    summary = main(
        ["--substrate", f"{OfficeSubstrate.__module__}:OfficeSubstrate", "--strategy", "failure_driven",
         "--strategy-kwargs", kwargs, "--count", "2", "--out", str(tmp_path / "run"),
         "--split-file", str(tmp_path / "splits.json"), "--held-out-fraction", "0", "--base-url", base_url, "--model", "stub"]
    )  # fmt: skip
    assert (summary["strategy"], summary["admitted"], summary["invalid"]) == ("failure_driven", 2, 0)
    assert all("compose" in p for p in stub.prompts)
