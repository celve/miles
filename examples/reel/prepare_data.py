"""Turn LIN-3507's REEL-style single-shot requests into rows for REEL's agent: single shots, and 4-shot windows.

LIN-3507 (https://github.com/softlash/LIN-3507, ``docs/data``) rebuilt REEL-style requests, since REEL's own RL requests
are not released: 421 training and 64 held-out single shots from public-domain fables and fairy tales, expanded by
REEL's story planner, whose plans (``expand/plans``) declare each story's materials: its characters, scenes, objects
and style. Each row keeps its request as the user turn and its metadata, and gains a ``reel`` entry: the episode and
shot identity, and REEL's state seed for the shot as REEL's RL rows carry it (canonical JSON with its SHA-256). The
seed's material registry is the one REEL builds (``_build_registry``) from the story's materials active by this shot;
the plans are text, so it starts with no memory and no uploaded images.

A window row (``<split>_window4.jsonl``) is REEL's multi-shot episode: REEL's ``episode_windows`` cuts each story's
shots, in order, into windows of 4 with stride 1, so only stories of at least 4 shots have any (LIN-3507's Grimm and
Andersen stories have 5: shots 1-4 and 2-5). Its ``reel`` entry lists the window's shot specs, each with the window's
state seed, whose registry holds the materials active by the window's last shot, as REEL's collector shows a story's
whole library from its first shot; a later shot's registry, memory and previous tail come from the shot before it.

    python -m examples.reel.prepare_data --source <LIN-3507 docs/data> --output <dir>
"""

import argparse
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from examples.reel.paths import WINDOW_SIZE
from examples.reel.reel_bridge import (
    canonical_json,
    episode_id,
    episode_windows,
    sha256_text,
    state_seed,
    story_registry,
)

ROWS_SHA256 = {
    "train.jsonl": "d2acef0337ce29bb6da6919f41c9af5af31f6550272bd625327ecc375732fae2",
    "heldout.jsonl": "b6047a45adfe82581863f53209a1ff296dc5f18d30a4783542b9f9bc06ef51f6",
}
# SHA-256 of the "<file> <sha256>" lines of the 121 plans, sorted by name (LIN-3507 6a7a8d4).
PLANS_SHA256 = "81b6bb432e70887dac97892c82929a4c1994db1a547868b94bf31fc582d67a58"
# REEL's preprocessor's stride default (``--window-stride 1``).
WINDOW_STRIDE = 1
# REEL's asset types for its planner's material categories; a character reference covers people and other beings.
ASSET_TYPES = {
    "person": "character_reference",
    "entity": "character_reference",
    "scene": "scene_plate",
    "object": "object_closeup",
    "style": "style_reference",
}


def story_source(plan: Mapping[str, Any], shot_index: int) -> dict:
    """The story source REEL's collector reads, with the materials the planner made active by ``shot_index``."""
    first_shot: dict[str, int] = {}
    for shot in plan["shots"]:
        for tag in shot["active_material_tags"]:
            first_shot.setdefault(tag, int(shot["shot_index"]))
    library = {
        material["tag"]: {
            "material_id": material["tag"],
            "tag": material["tag"],
            "tags": [material["tag"]],
            "name": (material["aliases"] or [material["tag"]])[0],
            "aliases": material["aliases"],
            "description": material["description"],
            "category": material["category"],
            "asset_type": ASSET_TYPES[material["category"]],
            "first_shot": first_shot[material["tag"]],
        }
        for material in plan["materials"]
        if first_shot.get(material["tag"], shot_index + 1) <= shot_index
    }
    return {"story_id": plan["story_id"], "material_library": library}


def _checked(row: dict, plan: Mapping[str, Any]) -> dict:
    """``row``'s one request turn, once it is one and ``plan`` is its story's."""
    (message,) = row["messages"]
    metadata = row["metadata"]
    if message["role"] != "user" or message["content"] != metadata["request"]:
        raise ValueError(f"row {metadata.get('story_id')}/{metadata.get('shot_index')} is not one request turn")
    if plan["story_id"] != metadata["story_id"]:
        raise ValueError(f"the plan of {plan['story_id']} is not row {metadata['story_id']}'s")
    return message


def _seed(plan: Mapping[str, Any], shot_index: int) -> str:
    return canonical_json(state_seed(story_registry(story_source(plan, shot_index))))


def reel_row(row: dict, plan: Mapping[str, Any]) -> dict:
    """``row`` with REEL's episode, shot and state seed in ``metadata["reel"]``."""
    message = _checked(row, plan)
    metadata = row["metadata"]
    seed = _seed(plan, int(metadata["shot_index"]))
    reel = {
        "episode_id": f"{metadata['story_id']}/{metadata['shot_index']}",
        "story_id": metadata["story_id"],
        "shot_index": metadata["shot_index"],
        "state_seed": seed,
        "state_seed_sha256": sha256_text(seed),
    }
    return {"messages": [message], "metadata": {**metadata, "reel": reel}}


def window_rows(rows: list[dict], plan: Mapping[str, Any]) -> list[dict]:
    """One story's rows as REEL's windows: the first shot's request turn, and in ``metadata["reel"]`` the window's
    shot specs as REEL's ``episode_windows`` gives them, each with the window's state seed."""
    rows = sorted(rows, key=lambda row: int(row["metadata"]["shot_index"]))
    specs = [
        {"shot_index": int(row["metadata"]["shot_index"]), "shot_requirement": _checked(row, plan)["content"]}
        for row in rows
    ]
    windows = []
    for start, window in episode_windows(specs, mode="multi", window_size=WINDOW_SIZE, window_stride=WINDOW_STRIDE):
        seed = _seed(plan, window[-1]["shot_index"])
        shot_specs = [{**spec, "state_seed": seed, "state_seed_sha256": sha256_text(seed)} for spec in window]
        first = rows[start]["metadata"]
        reel = {
            "episode_id": episode_id(plan["story_id"], mode="multi", start=start, size=len(window)),
            "story_id": plan["story_id"],
            "window_start": start,
            "shot_specs": shot_specs,
        }
        metadata = {
            "story_id": first["story_id"],
            "source": first["source"],
            "split": first["split"],
            "shot_indices": [spec["shot_index"] for spec in window],
            "reel": reel,
        }
        windows.append({"messages": rows[start]["messages"], "metadata": metadata})
    return windows


def load_plans(directory: Path) -> dict[str, dict]:
    files = sorted(directory.glob("*.json"))
    listing = "".join(f"{path.name} {hashlib.sha256(path.read_bytes()).hexdigest()}\n" for path in files)
    if hashlib.sha256(listing.encode()).hexdigest() != PLANS_SHA256:
        raise ValueError(f"{directory} is not LIN-3507's plans")
    plans = [json.loads(path.read_text(encoding="utf-8")) for path in files]
    return {plan["story_id"]: plan for plan in plans}


def convert(source: Path, output: Path) -> dict[str, int]:
    plans = load_plans(source / "expand" / "plans")
    output.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, expected in ROWS_SHA256.items():
        payload = (source / "rows" / name).read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"{source / 'rows' / name} is not LIN-3507's {name}")
        rows = [json.loads(line) for line in payload.decode("utf-8").splitlines() if line.strip()]
        stories: dict[str, list[dict]] = {}
        for row in rows:
            stories.setdefault(row["metadata"]["story_id"], []).append(row)
        outputs = {
            name: [reel_row(row, plans[row["metadata"]["story_id"]]) for row in rows],
            name.replace(".jsonl", f"_window{WINDOW_SIZE}.jsonl"): [
                window for story, story_rows in stories.items() for window in window_rows(story_rows, plans[story])
            ],
        }
        for output_name, converted in outputs.items():
            (output / output_name).write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in converted), encoding="utf-8"
            )
            counts[output_name] = len(converted)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="LIN-3507's docs/data")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(convert(args.source, args.output)))


if __name__ == "__main__":
    main()
