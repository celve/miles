---
title: "REEL: v1 single-shot reward on a self-hosted judge"
description: "REEL's video-generation planner; so far its v1 single-shot reward, judged by a self-hosted VLM."
# Generated from examples/reel/README.md by scripts/tools/sync_example_docs.py. Edit that README, not this file.
---
[REEL](https://arxiv.org/abs/2610.16632) trains a tool-using planner for multi-shot video generation. This directory holds its v1 single-shot GRPO reward (paper Eq. 2), ported from REEL's `gemini_reward.py` at [e9778ec](https://github.com/xuhang07/REEL/tree/e9778ec114af) so that a VLM the run serves judges in place of Gemini:

- **Protocol** (weight 0.20), scored in code exactly as REEL scores it: the shot must be complete, open with `view_material_registry`, submit an accepted evidence plan, end with a successful `finish_memory_session`, and use only REEL's nine tools. A rejected call costs 0.02 and a format rejection 0.05, together at most 0.20. An episode that fails any check gets 0 without a judge call.
- **Trajectory quality** (0.25) and **video quality** (0.55), each 0 to 10 from one judge call that sees the finished clip and the episode's trajectory as compacted JSON, with REEL's prompt.

`reward.py` reads the episode from `metadata["reel_trajectory_path"]`, REEL's single-shot trajectory file, which the REEL harness's agent function leaves. It writes `reward_review.json` beside it.

## Use

Serve the judge as a frozen model with `role: reward` in `--sglang-config` (named `judge` here), and pass:

```bash
--custom-rm-path examples.reel.reward.reward
--scorer-config examples/reel/scorer_config.yaml
```

The clip goes to the judge as a path, so the harness must write it where every judge engine's node can read it. A trajectory REEL would refuse, such as one recording an infrastructure failure, and a judge that fails every attempt both give None, which drops the group, where REEL retries the rollout.

## Departures from REEL

- The judge's payload carries no teacher source trajectory or reference-video hash: REEL's RL data is not released.
- The judge answers flat JSON (`trajectory_quality`, `video_quality`, plus `episode_position` and `memory_utility`, which must be 0), because the judge client reads top-level numbers. It is asked for `failure_tags` and `rationale` but not checked for them, and the clip comes before the text in its user turn.
- No 12 MB inline-video cap, which was a Gemini transport limit.
- Single-shot only: the memory-utility term and the per-shot credit of multi-shot GRPO are not here.

REEL's released code ties its `reel_joint_v1` prompt profile, the one its SFT checkpoint was trained on, to a different `reel_joint_v1` reward (`policy_profile.py:57-62`). That reward needs an unreleased calibration report to run, and the paper describes this v1 reward with these weights, so this port follows the paper.

## Tests

`tests/fast/examples/reel/fixtures.json` holds single-shot trajectories with what REEL's own `evaluate_episode` returned for them, with a stub in place of Gemini. `make_fixtures.py` beside it regenerates the file from a REEL checkout.
