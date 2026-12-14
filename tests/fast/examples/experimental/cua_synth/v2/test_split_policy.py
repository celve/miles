"""D6/D7: v2 writes one split file over the inventory's families, with Calc and VS Code held out whatever the draw."""

import pytest

from examples.experimental.cua_synth.v2 import split_policy
from examples.experimental.cua_synth.v2.inventory import INVENTORY_DIR, Inventory
from examples.experimental.cua_synth.v2.planner import Planner
from examples.experimental.cua_synth.v2.stub_desktop import stub


def _committed() -> list[Inventory]:
    return [Inventory.load(INVENTORY_DIR / f"{s}.json") for s in ("mobilegym", "desktop")]


def test_calc_and_vscode_are_held_out_even_when_nothing_is_drawn():
    built = split_policy.build([stub()], held_out_fraction=0, seed="s")
    assert {f for f, s in built.families.items() if s == "held_out"} == {"calc", "vscode"}


def test_the_file_is_written_once_covers_every_family_and_opens_the_planner(tmp_path):
    path = tmp_path / "split.json"
    splits = split_policy.load_or_create(path, _committed(), seed="s")
    assert set(splits) == split_policy.families(_committed())
    assert split_policy.load_or_create(path, _committed(), seed="other") == splits
    Planner.open(tmp_path / "state.json", _committed(), splits, run_seed="r")


def test_a_file_missing_a_family_is_refused(tmp_path):
    path = tmp_path / "split.json"
    split_policy.load_or_create(path, [stub()], seed="s")
    with pytest.raises(split_policy.SplitPolicyError, match="no split"):
        split_policy.load_or_create(path, _committed())
