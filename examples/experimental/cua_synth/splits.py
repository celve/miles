"""Train/held-out split by world family, fixed in a file before any task is generated."""

import hashlib
from pathlib import Path
from typing import Literal

from examples.experimental.cua_synth.record import TaskRecord
from examples.experimental.cua_synth.substrate import World
from pydantic import BaseModel


class SplitError(ValueError):
    pass


class SplitFile(BaseModel):
    version: int = 1
    seed: str
    held_out_fraction: float
    families: dict[str, Literal["train", "held_out"]]
    worlds: dict[str, str]

    def split_of(self, world_id: str) -> str:
        if world_id not in self.worlds:
            raise SplitError(f"world {world_id!r} is not in the split file")
        return self.families[self.worlds[world_id]]

    def check_pool(self, worlds: list[World]) -> None:
        """Refuse a pool with a world the file does not hold under the same family."""
        changed = [w.id for w in worlds if self.worlds.get(w.id) != w.family]
        if changed:
            raise SplitError(
                f"the split file was written for another pool; worlds missing or refamilied: {changed[:5]}"
            )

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
        split_file.check_pool(worlds)
        return split_file
    split_file = assign_splits(worlds, held_out_fraction=held_out_fraction, seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(split_file.model_dump_json(indent=2))
    return split_file
