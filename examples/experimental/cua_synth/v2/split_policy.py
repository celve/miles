"""The v2 split policy: which inventory families are held out, written once before generation as v1's split file.

v1 split MobileGym by benchmark suite; v2's families are apps (an inventory cell's `family`), so v2 writes its own file
over the inventory's families with v1's `assign_splits`. Calc and VS Code stay held out whatever the draw (D7), and a
policy that puts either in train is refused wherever the planner opens.

    python -m examples.experimental.cua_synth.v2.split_policy <split.json> [--held-out-fraction 0.2] [--seed s]
"""

import argparse
from pathlib import Path

from examples.experimental.cua_synth.splits import SplitFile, assign_splits
from examples.experimental.cua_synth.substrate import World
from examples.experimental.cua_synth.v2.inventory import INVENTORY_DIR, Inventory

FIXED_HELD_OUT = frozenset({"calc", "vscode"})  # design D7
DEFAULT_SEED = "cua-synth-v2"


class SplitPolicyError(ValueError):
    pass


def families(inventories: list[Inventory]) -> set[str]:
    return {c.family for inv in inventories for c in inv.cells}


def check(splits: dict[str, str], inventories: list[Inventory]) -> None:
    """Refuse a policy that leaves an inventory family unsplit or puts a fixed holdout in train, inventory or not."""
    if missing := sorted(families(inventories) - set(splits)):
        raise SplitPolicyError(f"families with no split in the split policy: {missing[:10]}")
    if trained := sorted(f for f in FIXED_HELD_OUT if splits.get(f, "held_out") != "held_out"):
        raise SplitPolicyError(f"{trained} must stay held out (D7)")


def build(inventories: list[Inventory], *, held_out_fraction: float, seed: str) -> SplitFile:
    fams = families(inventories)
    drawn = assign_splits(
        [World(id=f, family=f) for f in sorted(fams - FIXED_HELD_OUT)], held_out_fraction=held_out_fraction, seed=seed
    )
    fixed = sorted(fams & FIXED_HELD_OUT)
    return drawn.model_copy(
        update={
            "families": {**drawn.families, **dict.fromkeys(fixed, "held_out")},
            "worlds": {**drawn.worlds, **{f: f for f in fixed}},
        }
    )


def load_or_create(
    path: Path, inventories: list[Inventory], *, held_out_fraction: float = 0.2, seed: str = DEFAULT_SEED
) -> dict[str, str]:
    """The family -> split map of the file at `path`, writing it first if it does not exist; never rewritten."""
    path = Path(path)
    if not path.exists():
        split_file = build(inventories, held_out_fraction=held_out_fraction, seed=seed)
        with path.open("x") as f:
            f.write(split_file.model_dump_json(indent=2))
    splits = dict(SplitFile.model_validate_json(path.read_text()).families)
    check(splits, inventories)
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path)
    parser.add_argument("--held-out-fraction", type=float, default=0.2)
    parser.add_argument("--seed", default=DEFAULT_SEED)
    args = parser.parse_args()
    inventories = [Inventory.load(p) for p in sorted(INVENTORY_DIR.glob("*.json")) if not p.stem.endswith("_audit")]
    splits = load_or_create(args.path, inventories, held_out_fraction=args.held_out_fraction, seed=args.seed)
    print({s: sorted(f for f, v in splits.items() if v == s) for s in ("train", "held_out")})


if __name__ == "__main__":
    main()
