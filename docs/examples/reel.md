---
title: "REEL: v1 single-shot reward on a self-hosted judge"
description: "REEL's video-generation planner: its nine-tool agent harness and its v1 single-shot reward, judged by a self-hosted VLM."
# Generated from examples/reel/README.md by scripts/tools/sync_example_docs.py. Edit that README, not this file.
---
[REEL](https://arxiv.org/abs/2610.16632) trains a tool-using planner for multi-shot video generation. This directory holds its v1 single-shot GRPO reward (paper Eq. 2), with a VLM the run serves as the judge in place of Gemini:

- **Protocol** (weight 0.20), scored in code: the shot must be complete, open with `view_material_registry`, have an evidence plan accepted, end on an accepted `finish_memory_session`, and use only REEL's nine tools. Each rejected tool call and each format rejection costs a fixed penalty, capped. An episode that fails any check gets 0 with no judge call.
- **Trajectory quality** (0.25) and **video quality** (0.55), each 0 to 10, from one judge call that sees the finished clip and the episode's trajectory as JSON, under REEL's judge prompt.

## REEL's checkout

REEL's release is under the LTX-2 Community License Agreement, so Miles carries none of its code or text. `reel_source.py` reads the judge prompt, the user text, the weights, the tool names, the penalties and the payload limits at import from a checkout of REEL at a pinned commit. It checks each file it reads by SHA-256 and parses them without importing anything. The checkout is the one REEL's harness imports (see [HARNESS.md](https://github.com/radixark/miles/blob/main/examples/reel/HARNESS.md)): the launcher's `prepare` clones it at `paths.REEL_COMMIT` and names it to the job in `REEL_DIR`. Elsewhere, make it once and set `REEL_DIR` in every process that imports the reward, rollout workers included:

```bash
git clone https://github.com/xuhang07/REEL.git /path/to/REEL && git -C /path/to/REEL checkout e9778ec114af
export REEL_DIR=/path/to/REEL
```

## Use

Serve the judge as a frozen model with `role: reward` in `--sglang-config` (named `judge` here), and pass:

```bash
--custom-rm-path examples.reel.reward.reward
--scorer-config examples/reel/scorer_config.yaml
```

The launcher does both when it is given a judge, run from the Miles root: `python -m examples.reel.run_reel_qwen35_9b --judge <model under --model-dir> --judge-gpus 1`. Its judge samples each clip at 8 fps, 16 to 32 frames (the policy's engine: 2 fps, 4 to 12), the settings this reward was checked with.

`reward.py` reads each episode from `metadata["reel_trajectory_path"]`, REEL's single-shot trajectory file, which the REEL harness's agent function leaves. It writes `<trajectory name>.reward_review.json` beside that file, since the harness keeps a run's trajectories in one directory. The judge gets the clip as a path, so the clip must be where every judge engine's node can read it. Two cases give None, which drops the group, where REEL retries the rollout instead: a trajectory REEL would refuse as an infrastructure fault, and a judge that fails every attempt.

## Departures from REEL

- The judge's payload holds no teacher source trajectory or reference-video hash, since REEL's RL data is not released. REEL's sentence telling the judge about those hashes is kept as written.
- The judge's prompt is REEL's, with one change: the `scores` object of its answer is unnested, because the judge client reads top-level numbers. `episode_position` and `memory_utility` must be 0. `failure_tags` and `rationale` are asked for but not checked, and the clip comes before the text in the user turn.
- No 12 MB inline-video cap, which was a Gemini upload limit.
- Single-shot only: the memory-utility term and the per-shot credit of multi-shot GRPO are not here.

REEL's released code ties the `reel_joint_v1` prompt profile, which its SFT checkpoint was trained on, to a different `reel_joint_v1` reward (`policy_profile.py:57-62`). That reward needs an unreleased calibration report to run. The paper describes this v1 reward and its weights, so this follows the paper.

## Tests

`tests/fast/examples/reel/test_reward.py` runs only when `REEL_DIR` names REEL's checkout. It runs REEL's own reward on each case in `cases.py`, in a separate process with Gemini stubbed (`reel_oracle.py`), and checks that this reward gives the same protocol detail, the same reward and the same judge payload.
