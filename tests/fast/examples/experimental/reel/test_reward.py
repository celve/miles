"""The completion reward, read from REEL's trajectories."""

import json
from types import SimpleNamespace

from examples.experimental.reel.reward import completion_reward


def _sample(tmp_path, name, *, completed, failures=()):
    path = tmp_path / f"{name}.json"
    path.write_text(
        json.dumps({"expected_shots": 1, "completed_shots": completed, "infrastructure_failures": list(failures)})
    )
    return SimpleNamespace(metadata={"reel_trajectory_path": str(path)})


async def test_the_completion_reward_scores_finished_shots_and_skips_broken_episodes(tmp_path):
    samples = [
        _sample(tmp_path, "done", completed=1),
        _sample(tmp_path, "stopped", completed=0),
        _sample(tmp_path, "broken", completed=0, failures=[{"tool": "host_runtime"}]),
        SimpleNamespace(metadata={}),
    ]

    assert await completion_reward(None, samples) == [1.0, 0.0, None, None]
