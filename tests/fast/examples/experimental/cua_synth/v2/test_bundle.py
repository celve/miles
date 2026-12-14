import gzip
import json

import pytest
from examples.experimental.cua_synth.v2.bundle import SCHEMA, Bundle, BundleError, Episode, Trace, TraceWriter

SNAPSHOT = {
    "state": {"apps": {"notes": {"notes": [{"id": "n1", "title": "笔记"}]}}, "os": {"time": 1}},
    "route": {"app": "notes", "path": "/"},
    "frame": 3,
    "step": 2,
    "episode": {"stop_reason": "COMPLETE", "steps": 2, "answer": "done"},
}


def test_a_bundle_round_trips_through_its_versioned_file(tmp_path):
    bundle = Bundle.from_snapshot("mobilegym", "end", SNAPSHOT, {"task_id": "t"})
    bundle.save(tmp_path / "end.json.gz")
    body = json.loads(gzip.decompress((tmp_path / "end.json.gz").read_bytes()))
    assert body["schema"] == SCHEMA and body["sources"]["apps"]["notes"]["notes"][0]["title"] == "笔记"
    assert Bundle.load(tmp_path / "end.json.gz") == bundle
    assert bundle.episode == Episode("COMPLETE", 2, "done") and (bundle.step, bundle.frame) == (2, 3)


@pytest.mark.parametrize(
    "change,match",
    [
        ({"schema": "cua_synth.v2.bundle/0"}, "schema"),
        ({"family": "desktop"}, "family"),
        ({"kind": "middle"}, "kind"),
        ({"sources": {"apps": {}, "os": {}}}, "sources"),
        ({"step": -1}, "step"),
        ({"episode": {"stop_reason": "COMPLETE", "steps": "2"}}, "episode"),
    ],
)
def test_a_bundle_off_its_schema_is_refused(change, match):
    body = {**Bundle.from_snapshot("mobilegym", "end", SNAPSHOT).to_dict(), **change}
    with pytest.raises(BundleError, match=match):
        Bundle.from_dict(body)


def bundle(kind, step, notes=0, episode=None):
    snapshot = {"state": {"apps": {"notes": {"n": notes}}, "os": {}}, "route": {}, "frame": step, "step": step}
    return Bundle.from_snapshot("mobilegym", kind, {**snapshot, "episode": episode}, {"action": {"name": "click"}})


def test_a_trace_keeps_what_was_captured_before_an_early_exit(tmp_path):
    writer = TraceWriter(tmp_path, family="mobilegym", record={"task_id": "t"}, template="mobilegym-x11-abc")
    writer.add(bundle("start", 0))
    writer.add(bundle("step", 1, notes=1))
    writer.error("end capture after the episode raised InfraAbort: gone")
    trace = Trace.load(tmp_path)
    assert trace.end is None and trace.last.sources["apps"] == {"notes": {"n": 1}}
    assert trace.actions == [{"name": "click"}] and trace.errors and trace.template == "mobilegym-x11-abc"
    writer.add(bundle("end", 1, notes=1, episode={"stop_reason": "MAX_STEPS", "steps": 1}))
    assert Trace.load(tmp_path).last.episode == Episode("MAX_STEPS", 1)


def test_a_trace_takes_bundles_only_in_episode_order(tmp_path):
    writer = TraceWriter(tmp_path, family="mobilegym", record={"task_id": "t"})
    with pytest.raises(BundleError):
        writer.add(bundle("step", 1))
    writer.add(bundle("start", 0))
    writer.add(bundle("end", 0))
    with pytest.raises(BundleError):
        writer.add(bundle("step", 1))
