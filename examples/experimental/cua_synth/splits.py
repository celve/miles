"""Train/held-out split by world family, fixed in a file before any task is generated."""

import hashlib
from pathlib import Path
from typing import Literal

from examples.experimental.cua_synth.record import TaskRecord
from examples.experimental.cua_synth.substrate import World
from pydantic import BaseModel, model_validator


class SplitError(ValueError):
    pass


class SplitFile(BaseModel):
    """A loaded or built split file is consistent: every world's family has a split."""

    version: int = 1
    seed: str
    held_out_fraction: float
    families: dict[str, Literal["train", "held_out"]]
    worlds: dict[str, str]

    @model_validator(mode="after")
    def _every_family_has_a_split(self) -> "SplitFile":
        unassigned = sorted({f for f in self.worlds.values() if f not in self.families})
        if unassigned:
            raise ValueError(f"families with no split: {unassigned[:5]}")
        return self

    def assignments(self, worlds: list[World]) -> dict[str, tuple[str, str]]:
        """Map each pool world to (family, split), refusing a pool the file does not hold under the same families."""
        changed = [w.id for w in worlds if self.worlds.get(w.id) != w.family]
        if changed:
            raise SplitError(
                f"the split file was written for another pool; worlds missing or refamilied: {changed[:5]}"
            )
        return {w.id: (w.family, self.families[w.family]) for w in worlds}

    def check(self, record: TaskRecord) -> None:
        """Refuse a record whose world, family or split disagrees with the file."""
        family = self.worlds.get(record.world_id)
        if family != record.world_family:
            raise SplitError(
                f"{record.id}: world {record.world_id!r} is family {family!r} in the split file, record says {record.world_family!r}"
            )
        if self.families[family] != record.split:
            raise SplitError(f"{record.id}: family {family!r} is {self.families[family]}, record says {record.split}")


def assign_splits(worlds: list[World], *, held_out_fraction: float, seed: str) -> SplitFile:
    world_family: dict[str, str] = {}
    for w in worlds:
        if world_family.setdefault(w.id, w.family) != w.family:
            raise SplitError(f"world {w.id!r} is listed under two families")
    families = sorted(set(world_family.values()), key=lambda f: hashlib.sha256(f"{seed}:{f}".encode()).hexdigest())
    n_held = min(len(families) - 1, max(1, round(len(families) * held_out_fraction))) if held_out_fraction > 0 else 0
    split = {f: "held_out" if i < n_held else "train" for i, f in enumerate(families)}
    return SplitFile(seed=seed, held_out_fraction=held_out_fraction, families=split, worlds=world_family)


def load_or_create(
    path: Path, worlds: list[World], *, held_out_fraction: float = 0.2, seed: str = "cua-synth-v1"
) -> SplitFile:
    """Write the pool's split file once; later runs load it and refuse a pool it does not cover."""
    path = Path(path)
    if path.exists():
        split_file = SplitFile.model_validate_json(path.read_text())
        split_file.assignments(worlds)
        return split_file
    split_file = assign_splits(worlds, held_out_fraction=held_out_fraction, seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(split_file.model_dump_json(indent=2))
    return split_file
