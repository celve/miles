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

## Training recipe

REEL trains in three stages: SFT, single-shot GRPO, then multi-shot GRPO. This directory runs the two GRPO stages from REEL's released SFT checkpoint (`redflash6/sft`, step 1034) on one 8-GPU H200 node. Every run below used the self-hosted judge Qwen3.8-27B, MiniMax-H3 at a 480 short edge with 10 steps for 5 s clips, and Z-Image-Turbo. Run the launcher from the Miles root with `REEL_DIR` set as above: it clones REEL at its pin, converts the checkpoint to Megatron unless that is done, then submits the job.

```bash
# Stage 1, single-shot GRPO from the SFT checkpoint: 4 requests x 8 episodes a step.
python -m examples.reel.run_reel_qwen35_9b --model-dir $MODELS --data-dir $DATA --output-dir $OUT --run-id ss \
  --judge Qwen3.8-27B --judge-gpus 1 --num-rollout 250

# Stage 2, multi-shot GRPO on 4-shot windows: 4 windows x 8 episodes, 128 shot samples a step.
python -m examples.reel.run_reel_qwen35_9b --model-dir $MODELS --data-dir $DATA --output-dir $OUT --run-id ms \
  --window-size 4 --judge Qwen3.8-27B --judge-gpus 1 --max-seq-len 28672 --num-rollout 100 --save-interval 10

# Held-out eval of a checkpoint: episodes only, 16 windows x 4 episodes, with the held-out rows as --data-dir.
python -m examples.reel.run_reel_qwen35_9b --model-dir $MODELS --data-dir $HELDOUT --output-dir $OUT --run-id ev \
  --window-size 4 --judge Qwen3.8-27B --judge-gpus 1 --max-seq-len 28672 \
  --rollout-only --num-rollout 1 --rollout-batch-size 16 --n-samples-per-prompt 4
```

`prepare_data.py` writes the rows: `train.jsonl` for single shots and `train_window4.jsonl` for windows. REEL's own RL data is not released, so these are REEL-style requests. A stage starts from the checkpoint at `<model-dir>/redflash6-sft` (HF) and `<model-dir>/redflash6-sft_torch_dist` (Megatron). To start stage 2 from stage 1, point the first at stage 1's last `hf/step_<n>` export, and the second at its last `iter_<n>` checkpoint as a `release` checkpoint with its conversion tracker, so the conversion is skipped and the trainer loads its weights with a fresh optimizer. An eval serves the checkpoint at `<model-dir>/redflash6-sft` the same way.

The default layout of a window run is training 2 GPUs, planner rollout 1, Z-Image 1, judge 1 and H3 3. A step takes about 28 minutes, about half of it rendering, a third waiting on the judge and a sixth training. `--h3-gpus` and `--judge-gpus` move GPUs between them; `--judge-gpus N` serves one engine over N GPUs. `--judge-payload-first` puts the shared window payload before each clip, which makes the judge 2.2× faster but changes per-shot scores (memory utility at the first shot by about 3 points), so it is off by default and is not for a run that continues one scored the other way.

## Results

Held-out reward is the window reward on 16 held-out 4-shot windows that no run trains on, paired by window, with 95% bootstrap intervals over windows. HPSv3 is an independent preference model the reward never sees. All numbers come from the runs above.

| Run | Start → end | Held-out reward | Finished windows | HPSv3 |
|---|---|---|---|---|
| Single-shot GRPO | SFT → step 250 | 0.751 → 0.870, +0.119 [+0.055, +0.188] (64 single shots) | 59 → 62 of 64 | −0.38 [−0.75, −0.03] |
| Multi-shot GRPO, ms1 | single-shot step 250 → step 100 | 0.462 → 0.594, +0.133 [+0.051, +0.213] (16 × 16) | 0.586 → 0.734 | −0.005 [−0.099, +0.082] |
| Multi-shot GRPO, ms2 | ms1 step 100 → step 200 | 0.608 → 0.646, +0.037 [−0.022, +0.089] (16 × 16) | 0.754 → 0.789 | +0.065 [−0.024, +0.152] |
| Multi-shot, ms1 + ms2 | single-shot step 250 → step 200 | 0.462 → 0.646, +0.184 [+0.101, +0.272] (16 × 16) | 0.586 → 0.789 | +0.072 [−0.053, +0.198] |
| REEL's released checkpoints | `singleshotgrpo` → `multishotgrpo` | +0.009 [−0.036, +0.057] (16 × 16) | | +0.03 |

- Single-shot GRPO raised the judge's score but HPSv3 fell, so part of that gain is what this judge rewards rather than better clips.
- Multi-shot GRPO gained at every shot position (+0.131 to +0.134) without losing HPSv3. Most of the gain is more windows finishing: a window with an unfinished shot scores 0. Shot failures fell from 118 to 72 of 1,024.
- ms2 continued ms1 for 100 more steps with H3's first frame fixed to the image the plan binds. Its reward gain is inside the eval's noise, though each judge term rose by 0.006 to 0.013 with intervals above 0. The fix alone changes held-out reward by +0.014 [−0.023, +0.049] at ms1's step 100. Step 0 was evaluated before the fix and step 200 after it.
- On our harness and judge, REEL's own multi-shot checkpoint scores no higher than its single-shot one. REEL's paper trained 400 + 600 updates, not the released step 100 and 50.

## Tests

`tests/fast/examples/reel/test_reward.py` and `test_window_reward.py` run only when `REEL_DIR` names REEL's checkout. They run REEL's own reward on each case in `cases.py`, single-shot and window, in a separate process with Gemini stubbed (`reel_oracle.py`). They check that this reward gives the same protocol detail, the same rewards and the same judge payloads.
