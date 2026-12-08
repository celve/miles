"""Turn LIN-3507's REEL-style single-shot requests into rows for REEL's agent.

LIN-3507 (https://github.com/softlash/LIN-3507, ``docs/data/rows``) rebuilt REEL-style requests, since REEL's own RL
requests are not released: 421 training and 64 held-out single shots from public-domain fables and fairy tales,
expanded by REEL's story planner. Each row keeps its request as the user turn and its metadata, and gains a ``reel``
entry: the episode and shot identity and REEL's state seed for a text-only shot (no registry, memory or uploads),
canonical JSON with its SHA-256, the form REEL's RL rows carry.

    python -m examples.experimental.reel.prepare_data --source <LIN-3507 rows dir> --output <dir>
"""

import argparse
import hashlib
import json
from pathlib import Path

from examples.experimental.reel.reel_bridge import canonical_json, default_state_seed, sha256_text

SOURCE_SHA256 = {
    "train.jsonl": "d2acef0337ce29bb6da6919f41c9af5af31f6550272bd625327ecc375732fae2",
    "heldout.jsonl": "b6047a45adfe82581863f53209a1ff296dc5f18d30a4783542b9f9bc06ef51f6",
}


def reel_row(row: dict, state_seed: str) -> dict:
    """``row`` with REEL's episode, shot and ``state_seed`` (canonical JSON) in ``metadata["reel"]``."""
    (message,) = row["messages"]
    metadata = row["metadata"]
    if message["role"] != "user" or message["content"] != metadata["request"]:
        raise ValueError(f"row {metadata.get('story_id')}/{metadata.get('shot_index')} is not one request turn")
    reel = {
        "episode_id": f"{metadata['story_id']}/{metadata['shot_index']}",
        "story_id": metadata["story_id"],
        "shot_index": metadata["shot_index"],
        "state_seed": state_seed,
        "state_seed_sha256": sha256_text(state_seed),
    }
    return {"messages": [message], "metadata": {**metadata, "reel": reel}}


def convert(source: Path, output: Path) -> dict[str, int]:
    output.mkdir(parents=True, exist_ok=True)
    seed = canonical_json(default_state_seed())
    counts = {}
    for name, expected in SOURCE_SHA256.items():
        payload = (source / name).read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"{source / name} is not LIN-3507's {name}")
        rows = [reel_row(json.loads(line), seed) for line in payload.decode("utf-8").splitlines() if line.strip()]
        (output / name).write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
        )
        counts[name] = len(rows)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="LIN-3507's docs/data/rows")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(convert(args.source, args.output)))


if __name__ == "__main__":
    main()
