"""Training utility of S4 labels (design §4, P4): a sample of labelled candidates rerun at the training group size, 8
policy rollouts each, outside the training loader (easy and reserve rows are never emitted to it).

S4's label screens on 4 attempts; training draws a group of 8 and LIN-3923's zero-std dropping keeps a group only when
its rewards differ, which a format penalty can do with no success at all. So per label this reports apart:

- ``mixed_success``: groups with some successes and some failures, over complete groups;
- ``non_constant_reward``: groups whose training rewards are not all equal, over complete groups;
- ``incomplete``: groups that lost a rollout to infra past the rerun budget, counted apart and in neither fraction.

Only labels S4 measured at the sampling policy's checkpoint, on the candidate's current record, are drawn; the rest are
listed as ``stale``.

Each group's rollouts go under ``<out>/candidates/<id>/utility/<n>/`` (the S4 rollout layout); the report is written to
``<out>/utility.json``.

    python -m examples.experimental.cua_synth.v2.utility <out> --per-label 5 --policy-url URL --policy-checkpoint ID \\
        [--seed s] [--concurrency 4]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from pathlib import Path

from examples.experimental.cua_synth.v2.export_manifest import record_digest
from examples.experimental.cua_synth.v2.tries import Budget, Candidate, Tries, actor_args, actor_from

GROUP = 8  # the launcher's --n-samples-per-prompt (run_pillar1_qwen3_8_27b.py)
SAMPLED = ("trainable", "reserve", "easy")
REPORT_SCHEMA = "cua_synth.v2.utility/1"


def pick(out: Path, per_label: int, seed: str, checkpoint: str) -> tuple[dict[str, list[str]], list[dict]]:
    """Up to ``per_label`` candidate ids per label, drawn by ``seed`` from those S4 labelled under ``out`` at
    ``checkpoint`` on the record their ``candidate.json`` holds now; and each labelled one left out as stale, and why.
    """
    labelled: dict[str, list[str]] = {name: [] for name in SAMPLED}
    stale = []
    for path in sorted((Path(out) / "candidates").glob("*/s4.json")):
        summary = json.loads(path.read_text())
        if summary["label"] not in labelled:
            continue
        if summary["checkpoint"] != checkpoint:
            stale.append({"candidate": summary["candidate"], "why": f"labelled at checkpoint {summary['checkpoint']}"})
        elif summary["record_digest"] != record_digest(Candidate.load(path.parent).record):
            stale.append({"candidate": summary["candidate"], "why": "its record changed since it was labelled"})
        else:
            labelled[summary["label"]].append(summary["candidate"])
    draw = random.Random(seed)
    return {name: sorted(draw.sample(ids, min(per_label, len(ids)))) for name, ids in labelled.items()}, stale


def group_row(candidate: str, label: str, rows: list[dict]) -> dict:
    complete = len(rows) == GROUP
    successes = sum(r["success"] for r in rows)
    rewards = sorted({r["reward"] for r in rows})
    return {
        "candidate": candidate,
        "label": label,
        "complete": complete,
        "valid": len(rows),
        "successes": successes,
        "rewards": rewards,
        "mixed_success": complete and 0 < successes < GROUP,
        "non_constant_reward": complete and len(rewards) > 1,
        "rollouts": sorted(int(r["rollout_id"]) for r in rows),
    }


def report(groups: list[dict], checkpoint: str, stale: list[dict]) -> dict:
    by_label = {}
    for name in SAMPLED:
        mine = [g for g in groups if g["label"] == name]
        complete = [g for g in mine if g["complete"]]
        by_label[name] = {
            "sampled": len(mine),
            "complete": len(complete),
            "incomplete": len(mine) - len(complete),
            "mixed_success": _share(complete, "mixed_success"),
            "non_constant_reward": _share(complete, "non_constant_reward"),
        }
    return {
        "schema": REPORT_SCHEMA,
        "group": GROUP,
        "checkpoint": checkpoint,
        "labels": by_label,
        "stale": stale,
        "groups": groups,
    }


def _share(groups: list[dict], key: str) -> float | None:
    return round(sum(g[key] for g in groups) / len(groups), 4) if groups else None


async def sample(tries: Tries, chosen: dict[str, list[str]], stale: list[dict] = ()) -> dict:
    """Group-of-8 policy rollouts for each ``chosen`` candidate at the policy's checkpoint, labels drawn by ``pick``."""

    async def one(name: str, candidate_id: str) -> dict:
        candidate = Candidate.load(tries.home(candidate_id))
        rows = await tries.rollouts(candidate, "policy", GROUP, Budget(), folder="utility")
        return group_row(candidate_id, name, rows)

    groups = await asyncio.gather(*(one(name, c) for name, ids in chosen.items() for c in ids))
    found = report(list(groups), tries.actors["policy"].checkpoint, list(stale))
    (tries.out / "utility.json").write_text(json.dumps(found, ensure_ascii=False, indent=1))
    return found


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="the S4 output directory, holding candidates/<id>/s4.json")
    parser.add_argument("--per-label", type=int, required=True, help="candidates sampled from each label")
    parser.add_argument("--seed", default="cua-synth-v2-utility")
    parser.add_argument("--concurrency", type=int, default=4, help="episodes at once")
    actor_args(parser, "policy")
    args = parser.parse_args(argv)
    if args.per_label < 1 or args.concurrency < 1:
        parser.error("--per-label and --concurrency must be at least 1")
    tries = Tries(args.out, actor_from(args, "policy"), concurrency=args.concurrency)
    chosen, stale = pick(args.out, args.per_label, args.seed, args.policy_checkpoint)
    found = asyncio.run(sample(tries, chosen, stale))
    print(json.dumps({k: v for k, v in found.items() if k != "groups"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
