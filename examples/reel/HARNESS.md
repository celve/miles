# REEL's nine-tool memory policy on Miles

[REEL](https://arxiv.org/abs/2610.16632) trains a Qwen3.5-9B policy to make a story's shots with nine memory tools: it searches and inspects a memory registry, creates reference images, plans a clip from the references it has viewed, inspects the candidate clip, stages memories and finishes the shot. This example runs REEL's released runtime as a Miles agent function, with the run's frozen engines behind its host: Z-Image-Turbo makes the reference images and MiniMax-H3 (ref2va) renders the clip. The policy is REEL's SFT checkpoint (`redflash6/sft`, step 1,034), and the launcher runs REEL's single-shot GRPO stage on it.

REEL's code is under the LTX-2 Community License, so this example holds none of it: it imports REEL's runtime from a checkout of [REEL](https://github.com/xuhang07/REEL) at `e9778ec114af`, outside this repository, which `REEL_DIR` names wherever the agent runs. The launcher's `prepare` clones one and passes `REEL_DIR` to the job; REEL's reward reads the same checkout. Only `<REEL_DIR>/tools` joins `sys.path`, appended: REEL's root would shadow Miles' own `tools` package.

```bash
git clone https://github.com/xuhang07/REEL.git /root/datasets/reel/REEL && git -C /root/datasets/reel/REEL checkout e9778ec114af
export REEL_DIR=/root/datasets/reel/REEL
```

## Files

| File | What it does |
|---|---|
| `paths.py` | REEL's pin and the variables naming its checkout (`REEL_DIR`) and where trajectories are kept (`REEL_RECORD_DIR`). |
| `reel_bridge.py` | REEL's system prompt and tool schemas (checked against the SFT profile's SHA-256s at import), and what this example calls from REEL's veRL recipe, loaded from its source: the strict Qwen3.5 tool-call parser and repair contract, the format-retry and infrastructure-rejection rules, the state seed and the material registry REEL builds for it, the runtime's setup and the shot-to-shot carry. |
| `agent.py` | `run`, the agent function: one episode per call, a single shot or a window of a story's shots, through the session server's chat endpoint. `run_shot` is one shot, and returns the state the next shot inherits; `play_window` plays a window's shots on that carry. |
| `host.py` | REEL's host steps (`H3StoryCollector._generation_step`, `StoryCollector._final_evidence_step`) on the run's engines: `ZImageCreator` for `generate_image` (through the diffusion tools' `ImageTool`), `H3Compiler` for REEL's offline H3 check of the plan and the request to H3, and `H3Renderer` for the clip (through `VideoTool`). |
| `prepare_data.py` | Turns LIN-3507's single-shot requests (421 train, 64 held out) into rows with REEL's state seed, whose registry REEL's `_build_registry` makes from the story's planned materials, and into REEL's 4-shot windows (106 train, 16 held out). |
| `smoke_reward.py` | `completion_reward`: 1 for a finished shot, 0 for one that stopped, `None` for an infrastructure failure. A smoke reward for checking the harness, not REEL's. |
| `run_reel_qwen35_9b.py` | The launcher. |

## An episode

Each shot is one fresh conversation: REEL's system prompt with its tool block, then the shot's request. Every turn the policy answers with one Qwen3.5 XML tool call. REEL's parser reads it and REEL's `MemoryPolicyRuntime`, set up by REEL's own `_create_runtime` from the row's state seed, executes it, keeping its state in a file in the shot's directory, so the budgets, view-to-authorize and candidate obligations are REEL's own. A row without a seed starts from REEL's collector defaults. The observation goes back as a `tool` message (`trusted_tool_observation` JSON, then any images or clip REEL attaches). When the runtime waits on the host, the host renders the clip or derives the final frames and a `user` message carries its event (`trusted_runtime_observation`). The loop's limits are REEL's: 48 turns, 3 malformed calls (each answered with REEL's repair contract while a turn below the cap is left) and 6 rejected ones. As in veRL, a turn cut at its length or at the cap does not run its call.

The agent sends no `tools` to the session server: REEL's tool block is already in the system message, byte for byte as the SFT data rendered it, and the template would reorder the schema's keys.

A window row plays its shots in order in one call, as REEL's online loop does: each shot is still a fresh conversation, and each later shot starts from the previous one's carry through REEL's `_inherit_online_state`: its registry, its committed memory and its accepted clip's tail frame, which the registry lists as `sequence_context`. A shot the policy fails still passes its carry on and never shortens the window; an infrastructure failure ends it. The image a shot's plan binds as its opening frame (REEL's `first_frame` role), the carried tail or any other, also goes to H3 as its clip's frame-0 keyframe, in a window or a single shot alike. Each shot's conversation becomes its own training sample in the session; its record lists its turns' chat-completion ids (`miles.response_ids`), the session's `response_id`s.

The episode's trajectory is REEL's `storymem.memory-policy.rl-rollout.v2` record, `single` or `multi`,, whose path goes to the reward in `metadata["reel_trajectory_path"]`. Clips, frames and the trajectory live in the run's media directory, which Miles removes at exit; the launcher also keeps every trajectory under `<output-dir>/<run-id>/episodes` (`REEL_RECORD_DIR`), with each finished shot's clip beside it, and that copy is the one the reward gets.

## Where it departs from REEL

- **Prompt enhancement.** REEL's H3 path rewrites the policy's `generation_prompt` with Gemini, which must keep REEL's definition of each subject and image. Here H3 gets REEL's prepared prompt (the policy's prompt in REEL's `<Subject N>` labels) followed by those definitions, unrewritten except that REEL's `<Image k>` is named `<Picture k>`, H3's label for its k-th reference. As in REEL's H3 transport, every image goes to H3 as a reference in binding order, a frame's role reaches H3 through its definition in the prompt (an opening frame's also as a keyframe, below), and every binding is reported applied.
- **Opening keyframe.** The image a shot's plan binds as its opening frame goes to H3 as a frame-0 keyframe, which REEL's transport does not send; the compilation receipt names its binding (`first_frame_keyframe`). REEL carries the previous shot's tail as evidence the plan may bind, so the tail opens the next shot only when the plan binds it there. Every bound image still goes as a reference in its order, the opening frame too, since H3's ref2va refuses a keyframe without one.
- **Images.** Z-Image-Turbo is text-to-image, so `generate_image` ignores its input images (REEL used Seedream). The receipt says so.
- **Clip size.** H3 renders REEL's 5 s at a 480 short edge with 10 steps (REEL: 768, 30).
- **Failures.** An infrastructure failure drops the sample; REEL retries the episode up to 3 times.
- **Template.** Miles' Qwen3.5 template keeps the newline after each `<|im_end|>`, as REEL's SFT data does; REEL's RL loop drops it.
- **Data.** REEL's RL requests are not released; the rows are LIN-3507's REEL-style single shots from public-domain fables, and REEL's 4-shot windows of its 5-shot tales. A window's first shot sees the materials of the whole window, as REEL's collector shows a story's whole library. Each registry holds the planner's materials active by the shot, as text: REEL's RL rows may carry a source trajectory's images, so here the policy makes the images it needs with `generate_image`.
- **KL.** 0, since Miles refuses top-p/top-k sampling with a reference KL.

## Run

On one 8-GPU node the job holds 2 trainer GPUs, 1 policy engine, 1 Z-Image engine and 4 H3 engines. Put the SFT checkpoint at `<model-dir>/redflash6-sft`, `Z-Image-Turbo` and `MiniMax-H3` beside it, and the rows under `<data-dir>/reel`:

```bash
python -m examples.reel.prepare_data --source <LIN-3507>/docs/data --output /root/datasets/reel
python -m examples.reel.run_reel_qwen35_9b --rollout-only --num-rollout 1
```

`--window-size 4` plays the window rows instead, with the smoke reward: REEL's single-shot reward cannot judge a window.

`--rollout-only` runs episodes without training and gives the trainer's GPUs to H3; otherwise `prepare` also converts the checkpoint. REEL's own reward goes in with `--reward-path`, its judge with `--judge` and `--judge-gpus` and its scorers with `--scorer-config`.

## Tests

`tests/fast/examples/reel` drives the agent with a scripted policy against mock Z-Image and H3 engines: every tool, the budgets, view-to-authorize, H3's keyframes, fallback and compiler feedback, the loop's limits, the carry between shots, a 4-shot window whose trajectory REEL's own check accepts, the plan's opening frame as H3's keyframe, the first turn's tokens against the template and the launcher's parsed arguments. They need REEL's checkout in `REEL_DIR` and skip without it.
