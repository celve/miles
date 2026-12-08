"""A completion-only reward for smoke runs of REEL's agent: 1 for a shot that reached ``finish_memory_session``, else
0. REEL's own reward (protocol, video and memory terms from a judge) is a separate ``--custom-rm-path``; this one only
gives GRPO a signal while the harness itself is checked."""

import json


async def completion_reward(args, samples: list, **kwargs) -> list[float | None]:
    return [_completed(sample.metadata or {}) for sample in samples]


def _completed(metadata: dict) -> float | None:
    path = metadata.get("reel_trajectory_path")
    if path is None:
        return None
    with open(path, encoding="utf-8") as stream:
        trajectory = json.load(stream)
    if trajectory["infrastructure_failures"]:
        return None
    return float(trajectory["completed_shots"] == trajectory["expected_shots"])
