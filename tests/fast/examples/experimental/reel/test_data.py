"""LIN-3507's single-shot rows as REEL episodes."""

import json

import pytest

from examples.experimental.reel.paths import ROOT_ENV_VAR, reel_root

if reel_root() is None:
    pytest.skip(f"needs REEL's checkout: set {ROOT_ENV_VAR}", allow_module_level=True)

from examples.experimental.reel.prepare_data import convert, reel_row
from examples.experimental.reel.reel_bridge import canonical_json, decode_state_seed, default_state_seed

REQUEST = "A red fox runs through deep snow at dawn. No spoken dialogue."
ROW = {
    "messages": [{"role": "user", "content": REQUEST}],
    "metadata": {"story_id": "fox", "source": "aesop-townsend", "shot_index": 2, "split": "train", "request": REQUEST},
}


def test_a_row_keeps_its_request_and_gains_reels_episode_and_seed():
    row = reel_row(ROW, canonical_json(default_state_seed()))

    assert row["messages"] == ROW["messages"] and row["metadata"]["split"] == "train"
    reel = row["metadata"]["reel"]
    assert (reel["episode_id"], reel["story_id"], reel["shot_index"]) == ("fox/2", "fox", 2)
    assert decode_state_seed(reel) == default_state_seed()


def test_a_row_whose_turn_is_not_its_request_is_refused():
    with pytest.raises(ValueError, match="fox/2"):
        reel_row({**ROW, "messages": [{"role": "user", "content": "something else"}]}, "{}")


def test_only_lin3507s_published_rows_convert(tmp_path):
    for name in ("train.jsonl", "heldout.jsonl"):
        (tmp_path / name).write_text(json.dumps(ROW) + "\n")

    with pytest.raises(ValueError, match="is not LIN-3507's train.jsonl"):
        convert(tmp_path, tmp_path / "out")
