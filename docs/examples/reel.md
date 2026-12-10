---
title: "REEL: v1 reward on a self-hosted judge"
description: "REEL's video-generation planner: its nine-tool agent harness and its v1 reward, single-shot and multi-shot, judged by a self-hosted VLM."
# Generated from examples/reel/README.md by scripts/tools/sync_example_docs.py. Edit that README, not this file.
---
[REEL](https://arxiv.org/abs/2610.16632) trains a tool-using planner for multi-shot video generation. This directory holds its v1 GRPO reward (paper Eq. 2), single-shot and multi-shot, with a VLM the run serves as the judge in place of Gemini. A single shot is scored as follows:

- **Protocol** (weight 0.20), scored in code: the shot must be complete, open with `view_material_registry`, have an evidence plan accepted, end on an accepted `finish_memory_session`, and use only REEL's nine tools. Each rejected tool call and each format rejection costs a fixed penalty, capped. An episode that fails any check gets 0 with no judge call.
- **Trajectory quality** (0.25) and **video quality** (0.55), each 0 to 10, from one judge call that sees the finished clip and the episode's trajectory as JSON, under REEL's judge prompt.

A multi-shot window (a trajectory in `mode: "multi"`, K shots that carry memory from one to the next) is scored as REEL's multi-shot GRPO scores it:

- **Shape.** The window must hold its K shots at positions 0 to K-1. Each shot's starting memory must equal the previous shot's final memory. A window that fails either gives None, which drops the group, where REEL retries the rollout.
- **No reward without a full window.** If any shot is unfinished or fails its protocol check, the episode scores 0, every shot scores 0, and the judge is not called.
- **One judge call per shot.** Each call sees that shot's clip and the whole window's trajectory, for the shot's position. It adds **memory utility** (0 to 10).
- **Episode reward.** REEL's multi weights: protocol 0.15 (the mean over shots), trajectory 0.20, video 0.50 and memory utility 0.15 (each the mean over shots).
- **Each shot's own score.** The single-shot weights applied to that shot's protocol, trajectory and video.
- **Each shot's return.** 0.5 × its own score + 0.5 × the episode's. Each of the window's samples gets its shot's return. A sample is matched to its shot by its session leaf's chat response id, which the harness records in each shot's `miles.response_ids`. A window must give exactly one sample per shot, or its group is dropped and refilled. This happens when the session dropped a shot past `--max-seq-len`, or a shot's conversation branched.

`credit.py` standardizes each return within its prompt group and shot position, as REEL's GRPO groups shots. `--session-rollout-id-per-sample` makes each shot its own loss unit:

```bash
--session-rollout-id-per-sample --custom-reward-post-process-path examples.reel.credit.post_process
```

With that flag, `--global-batch-size` counts shots, so it is episodes × K for one optimizer step per rollout, and `--lr-decay-iters` must be `--num-rollout`, since Megatron derives its step count from the episodes. The launcher's `--window-size` sets all of this. It also refuses a window run unless its reward is `reward.py` with a scorer named `judge` that is an sglang scorer with `zero_on_failure: false`, and unless `--extra-args` leaves the reward, scorer and post-process paths alone; `reward.py` stops the rollout on such a judge. `reward.py` writes each window's review beside its trajectory, and `credit.py` writes `<trajectory name>.credit.json` beside it with each shot's position, its own score, the episode score, the judge's terms, its return and its advantage.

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
- The judge may answer in 8,192 tokens, where REEL allowed 4,096.
- Multi-shot: a window the judge fails on, or one without exactly one sample per shot, drops its group instead of being retried.

REEL's released code ties the `reel_joint_v1` prompt profile, which its SFT checkpoint was trained on, to a different `reel_joint_v1` reward (`policy_profile.py:57-62`). That reward needs an unreleased calibration report to run. The paper describes this v1 reward and its weights, so this follows the paper.

## Tests

`tests/fast/examples/reel/test_reward.py` and `test_window_reward.py` run only when `REEL_DIR` names REEL's checkout. They run REEL's own reward on each case in `cases.py`, single-shot and window, in a separate process with Gemini stubbed (`reel_oracle.py`). They check that this reward gives the same protocol detail, the same rewards and the same judge payloads.
