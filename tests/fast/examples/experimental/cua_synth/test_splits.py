"""D6: splits are fixed per world family before generation, and emit refuses a record that crosses them."""

import io
import json

import pytest

from examples.experimental.cua_synth.fake import FakeSubstrate, checks, set_ops
from examples.experimental.cua_synth.record import Candidate, Probe, Provenance, TaskRecord
from examples.experimental.cua_synth.runner import emit
from examples.experimental.cua_synth.splits import SplitError, assign_splits, load_or_create
from examples.experimental.cua_synth.substrate import World


def _record(world_id: str, family: str, split: str) -> TaskRecord:
    cand = Candidate(
        instruction="x",
        verifier=checks(),
        oracle=set_ops(),
        probes=[Probe(name="p", kind="other", script=set_ops())],
    )
    return TaskRecord.from_candidate(
        cand,
        substrate="fake",
        world_id=world_id,
        world_family=family,
        split=split,
        provenance=Provenance(strategy="t"),
    )


def test_whole_families_land_in_one_split_and_both_splits_are_used():
    worlds = FakeSubstrate().list_worlds()
    sf = assign_splits(worlds, held_out_fraction=0.25, seed="s")
    assert sf == assign_splits(list(reversed(worlds)), held_out_fraction=0.25, seed="s")
    assert set(sf.families.values()) == {"train", "held_out"}
    split = {w: s for w, (_, s) in sf.assignments(worlds).items()}
    assert split["crm-a"] == split["crm-b"] and split["shop-a"] == split["shop-b"]


def test_split_file_is_written_once_per_pool(tmp_path):
    path = tmp_path / "splits.json"
    worlds = FakeSubstrate().list_worlds()
    first = load_or_create(path, worlds, held_out_fraction=0.25)
    written = path.read_text()
    assert load_or_create(path, worlds, held_out_fraction=0.9, seed="other") == first
    assert path.read_text() == written
    with pytest.raises(SplitError, match="another pool"):
        load_or_create(path, worlds + [World(id="new-world", family="new")])
    with pytest.raises(SplitError, match="another pool"):
        load_or_create(path, [World(id="crm-a", family="shop")])


def test_a_world_under_two_families_is_refused():
    with pytest.raises(SplitError, match="two families"):
        assign_splits([World(id="w", family="a"), World(id="w", family="b")], held_out_fraction=0.5, seed="s")


def test_emit_refuses_a_record_that_crosses_splits(tmp_path):
    sub = FakeSubstrate()
    sf = load_or_create(tmp_path / "splits.json", sub.list_worlds(), held_out_fraction=0.25)
    split = sf.families["crm"]
    other = "held_out" if split == "train" else "train"
    other_family = next(f for f, s in sf.families.items() if s == other)

    out = io.StringIO()
    emit(_record("crm-a", "crm", split), sf, sub, out)
    assert json.loads(out.getvalue())["native"]["world"] == "crm-a"

    for bad in (
        _record("crm-a", "crm", other),
        _record("crm-a", other_family, other),
        _record("unknown", "crm", split),
    ):
        out = io.StringIO()
        with pytest.raises(SplitError):
            emit(bad, sf, sub, out)
        assert out.getvalue() == ""


def test_a_split_file_with_an_unassigned_family_does_not_load(tmp_path):
    path = tmp_path / "splits.json"
    path.write_text(json.dumps({"seed": "s", "held_out_fraction": 0.5, "families": {}, "worlds": {"w": "app"}}))
    with pytest.raises(ValueError, match="families with no split"):
        load_or_create(path, [World(id="w", family="app")])
