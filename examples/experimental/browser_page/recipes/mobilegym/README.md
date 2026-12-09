# MobileGym on the browser-page backend

[MobileGym](https://github.com/Purewhiter/mobilegym) served inside a browser-page sandbox, with an adapter whose task reset and reward are MobileGym's own code: rewards through this backend are the ones MobileGym's RL cookbook computes. MobileGym's app data is CC BY-NC 4.0: research runs only.

| Path | What it is |
|---|---|
| `mobilegym_template.py` | derives the `mobilegym-<digest>` template from the browser-page template |
| `mobilegym_adapter.py` | the adapter: `reset_task` and `reward`, and `DEVICE`, the `/reset` fields of MobileGym's phone |
| `mobilegym_synth.py` | synthesized records (below): pinned params, start patches, assertion verifiers, reference states |
| `nginx.conf` | the app's site: `dist/` on port 80, the data archive under `/cdn/` |
| `tasks/{train,test}.jsonl` | the 160 train and 256 test task records |
| `c4/` | the C4 comparison against MobileGym's own runner, and its table, `c4/results.md` |
| `mobilegym_policy.py` | GenericAgentV2's prompt and reply parser, and MobileGymEnv's action resolution, without I/O |
| `mobilegym_agent.py` | the agent function: the episode as bench_env's `BaseRunner.run_episode` runs it, on the generic loop |
| `run_mobilegym_qwen3_vl_4b.py` | the training launcher: Qwen3-VL-4B-Instruct with the RL cookbook's settings |
| `evaluate.py` | scores an endpoint on the 256 test tasks through the same agent function |
| `parity/` | `make_golden.py` records MobileGym's own agent, environment and runner on `corpus.json` for the CPU tests |

Tests: `tests/fast/examples/experimental/browser_page/recipes/mobilegym/`.

## Build the template

With the SDK pointed at AgentENV as [the base template](../../README.md#build-the-template) says:

```bash
python examples/experimental/browser_page/recipes/mobilegym/mobilegym_template.py   # prints the alias, mobilegym-<digest>
```

On top of the browser-page image it installs MobileGym at commit `5fbd3f34be`, built with `npm run build`, its 1.9 GB data archive (`data-v0.1.0`, checked by sha256), bench_env's Python requirements, the nginx site and the adapter, in a 2 CPU / 4 GiB template. The build takes about five minutes on the cluster. MobileGym's API gateway, which proxies app requests to the live internet, is left out: `/api/gw/` answers 502.

## Episode

1. `POST /reset` with `{"url": "http://localhost/", **mobilegym_adapter.DEVICE}`: 360x800 CSS pixels at DPR 3 with touch and a mobile user agent, as MobileGym's `MobileGymEnv` sets up its browser context.
2. `POST /task/reset` with `{"task": <record>}`. The adapter runs bench_env's `Controller.setup`: it clears and reloads the simulator, opens the task's apps, prepares and samples the task from its seed, and in grounded mode puts the question in the answer sheet app. It answers `{"task_id", "instruction", "max_steps", "apps", "params"}`; `instruction` is what the agent is told (with the answer-sheet sentence MobileGym appends) and `max_steps` the cookbook's step limit.
3. Screenshots and actions through the page server.
4. `POST /task/reward` with `{"task": {<record>, "episode": {"stop_reason": ..., "steps": n, "answer": text | null}}}`, on the page the task was reset on. It answers `{"reward", "is_correct", "signals", "goal_checks", "unexpected_changes", "error"}`.

The episode fields are what only the agent loop knows, named as bench_env's `Controller.run` names them:

| `stop_reason` | when |
|---|---|
| `COMPLETE` | the agent declared the task done |
| `ABORT` | the agent gave up |
| `FORMAT_ERROR` | the agent's output was not a valid action |
| `MAX_STEPS` | the step limit ran out |
| `REPETITIVE_LOOP` | the same action 8 times running |

`steps` counts the agent's actions, the terminal one included, and `answer` is the text of its last ANSWER action, if any. bench_env's `ERROR` (the model or browser failed) is not a reward: abort the episode as an infrastructure failure instead.

The reward is the cookbook's `mobilegym_evaluator`: the progress over the task's goal checks, times 0.8 when the goal was reached with side effects, 0.5 when it was reached but the agent never declared completion, and 0.8 when the agent declared completion without reaching it. The evaluator also means to halve the reward of an agent that aborts after reaching the goal, but it compares `str(stop_reason)` with `"ABORT"`, and bench_env's stop reason there is an `ActionType` member, whose `str()` on Python 3.11 and later is `"ActionType.ABORT"`: in MobileGym's own runner that penalty never applies, and the adapter keeps its reward. A judge that crashes scores 0 with `error` set, as the cookbook does. A reward request whose record or episode is malformed, or that comes without a reset of that task on the same page, answers 500 `adapter_error`.

## Task records

One JSON object per line, as the cookbook's `load_mobilegym_tasks(task_split=...)` returns them (seed 42, one instance per task):

```json
{"task_id": "alipay.AnalyzeSpending", "task_seed": 2933093417, "suite": "alipay", "task_name": "AnalyzeSpending", "data_source": "alipay", "difficulty": "L3", "apps": ["alipay"]}
```

`task_id` and `task_seed` select the task and its parameters; the rest is for grouping and reporting. The instruction is not in the record: MobileGym samples a task's parameters from the simulator's state, so it exists only after `/task/reset`. To regenerate the records from a MobileGym checkout at the pinned commit:

```bash
MOBILEGYM_ROOT=<mobilegym> PYTHONPATH=examples/experimental/browser_page/recipes/mobilegym python -c '
import json, mobilegym_adapter
flow, _ = mobilegym_adapter._mobilegym()
for split in ("train", "test"):
    with open(f"examples/experimental/browser_page/recipes/mobilegym/tasks/{split}.jsonl", "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in flow.load_mobilegym_tasks(task_split=split))'
```

### Synthesized records

A record may also carry the fields `mobilegym_synth.py` reads, which is how the CUA synthesis core's tasks (`examples/experimental/cua_synth/adapters/browser_page.py`) load here: `params` pins template parameters, `instruction` replaces the rendered one, `patches` are `__SIM__.setState` writes applied after setup as start data, `synth: {"apps", "difficulty"}` sets up a task with no MobileGym class, and `verifier` judges either with the template's own checks under its `params` (`{"kind": "judge"}`) or with OpenMobile-2-style state assertions (`{"kind": "assert", "assertions", "expected_changes"}`). Such a record sets up and judges only its task's apps: its patches, assertions and expected changes may name no other app, and its assertions read a view holding only those apps, the foreground route while it is one of them, and device-level OS fields (`OS_FIELDS`); the side-effect diff still reads the whole state. The reward is computed as for any other record. `reference: true` makes `/task/reset` also return the task's reference oracle and probe states. A record these fields make invalid (an unknown template, params or verifier, or a start patch the page throws on) answers 500 `adapter_error` naming `InvalidRecord`; the synthesis adapter treats only that as the candidate's fault, and any other failure as infra. A record without these fields takes the path above unchanged.

## C4: the backend's reward is MobileGym's

```bash
python examples/experimental/browser_page/recipes/mobilegym/c4/compare.py --sandboxes 4   # exit 0 = pass
```

In each case one sandbox runs MobileGym's own `BaseRunner.run_episode` on its own Chromium with a scripted agent that writes a state (the oracle answer sheet or criteria targets, a partial or wrong one, nothing, or the goal plus a side effect) and ends with COMPLETE, ABORT, a repeated WAIT or the step limit. The same task, seed and state writes then go through the page server and this adapter, and both rewards and every reward signal must be equal. `c4/results.md` holds the table.

## Agent function

`mobilegym_agent.run` (`--custom-agent-function-path examples.experimental.browser_page.recipes.mobilegym.mobilegym_agent.run`) runs one episode in one sandbox, as MobileGym's `BaseRunner.run_episode` runs it with the RL cookbook's agent, `generic_v2`:

- The prompt is `[{"role": "system", "content": SYSTEM_PROMPT}]`, GenericAgentV2's prompt, and `metadata["task"]` is a task record; `mobilegym_agent.dataset_row` builds the row and `python -m examples.experimental.browser_page.recipes.mobilegym.mobilegym_agent --write-data <dir>` writes both splits, or with `--tasks <file>` any task file, such as the synthesis runner's `admitted.jsonl`, whose rows `dataset_row` reads by their `native` task record.
- Each user turn is the screenshot and `[任务]\n<instruction>` on the first step, `[Step n]` after it. Earlier turns keep their text and the model's replies and lose their screenshot, with nothing in its place, as GenericAgentV2's history does. On a v2 session every step is therefore a root of its own, and a sample: the rollout logs a warning that most episodes open one root per turn, which is expected here.
- A reply is parsed as GenericAgentV2 parses it: `<THINK>…</THINK><ANSWER>{json}</ANSWER>`, its action names and aliases, points on a 0–1000 grid. A reply with no JSON object is an ABORT and an unknown action a no-op, as there.
- Actions run through the page server's `/evaluate` with MobileGymEnv's own scripts on `window.__SIM_INPUT__` and `window.__OS__`, the points scaled to the 1080x2400 screen and then to CSS pixels, and each physical action waits `0.8 * U(0.5, 1.125)` s.
- The episode stops on COMPLETE or ABORT, on FORMAT_ERROR (a point MobileGymEnv cannot read), on the same action 8 times running (REPETITIVE_LOOP, the eighth not executed), or at the task's step limit from `/task/reset` (MAX_STEPS). `/task/reward` gets the stop reason, the step count and the last ANSWER, and its reward is the sample's.

`parity/make_golden.py` runs MobileGym's own `GenericAgentV2`, `MobileGymEnv` handlers and `Controller.run` on `parity/corpus.json` (every action and alias, malformed replies, and ten scripted episodes) and writes `generic_v2_golden.json` beside the tests, which check that the recipe produces the same prompt, parse, page calls, messages, stop reasons, step counts and answers.

## Train

Build the template (above), point the e2b SDK at AgentENV, and from a host near it (us-west):

```bash
export E2B_API_URL=... E2B_SANDBOX_URL=... E2B_API_KEY_FILE=~/.config/e2b/api_key   # the sandbox-service setup
python examples/experimental/browser_page/recipes/mobilegym/run_mobilegym_qwen3_vl_4b.py --num-gpus-per-node 8
```

Training needs an SGLang at or after sgl-project/sglang `1aa45c6617` (sgl-project/sglang#50126), which returns the flat sampling mask that top-p sampling-support replay has asked for since radixark/miles#4815; with an older one, such as the linpool-h200 image's `d260e15953`, every collect fails with a 422 and no sample reaches the trainer. LIN-3672 trained on that image with a port of the fix, [flat-sampling-mask-on-image.patch](https://github.com/softlash/LIN-3672/blob/main/docs/sglang-overlay/flat-sampling-mask-on-image.patch), built by its `scripts/build_sglang_overlay.sh` and checked by `scripts/test_flat_mask.sh`. Evaluation does not ask for the mask and runs on any SGLang. That run's [results](https://github.com/softlash/LIN-3672/blob/main/docs/results.md): base 10.8% success on the test tasks (the paper's 9.4), a 14-round epoch with no infrastructure aborts, and held-out success flat after it (11.3% and 10.5%, against the paper's 22.2%).

`prepare` downloads the model and writes the prompt data; `execute` submits the run. The launcher runs no validation of its own: Miles' evaluation would average the step samples, so an episode would weigh by its length, and would open a sandbox for every one of the 256 test tasks at once. Score the HF snapshot it saves every 10 rollouts with `evaluate.py` (below). Each episode is its own agent process, so the page clients spread over the host's cores. Sandbox creates are paced 0.5 s apart (`SandboxSpec.create_interval_s`): AgentENV failed some readiness checks when 160 creates landed in the same second. A run stopped by hand leaves its in-flight sandboxes running until their TTL; the launcher labels them with the run id, and

```bash
python -m examples.experimental.browser_page.sandbox --kill-run <run id>
```

kills them. At most 96 episodes hold a sandbox slot at once (`--max-sandboxes`, `MOBILEGYM_MAX_SANDBOXES`), held from before the create until the kill returns across the rollout's agent processes: when Miles drops a group and over-samples, the extra episodes wait for a slot. A create or kill AgentENV never confirmed can leave a sandbox running past its slot until its 15-minute TTL; `--kill-run` finds it by the run id. How the cookbook's settings map:

| MobileGym RL cookbook (`train_qwen3_vl_4b_verl.sh`) | Here |
|---|---|
| Qwen3-VL-4B-Instruct, FSDP, 2 GPUs | Qwen3-VL-4B-Instruct, Megatron (bridge), 8 GPUs colocated; Miles trains multimodal token-space samples on Megatron only |
| 12 tasks x 8 rollouts, mini batch 12 | `--rollout-batch-size 12 --n-samples-per-prompt 8 --global-batch-size 96`: one update per batch |
| GRPO, the trajectory's advantage on every step | GRPO: one reward per rollout, normalized in its group and given to each of its step samples |
| clip 0.2 / 0.28, entropy 0.01, lr 1e-6, grad clip 1.0, verl's AdamW defaults | the same |
| KL loss 0.001 (low_var_kl) | none: see the differences below |
| temperature 0.7, top-p 0.95 (validation 0.1) | the same, top-p with top-k 64 through sampling-support replay; `evaluate.py` 0.1 |
| 96 parallel tasks | 96 episodes at once, one sandbox each |
| `max_response_length` 1024, `max_model_len` 40960, 34000 tokens per GPU | `--rollout-max-response-len 1024 --max-seq-len 40960 --max-tokens-per-gpu 34000` |
| validation on the 256 test tasks every 10 steps, checkpoint every 10 | `--save-interval 10` with an HF snapshot each time (`--save-hf`), which `evaluate.py` scores |
| 1 epoch over 160 tasks | `--num-rollout 14` |

## Evaluate

```bash
python -m sglang.launch_server --model-path <run>/hf/iter_<n> --port 30000
python -m examples.experimental.browser_page.recipes.mobilegym.evaluate --base-url http://127.0.0.1:30000 --out test.jsonl
```

It runs the 256 test tasks through `mobilegym_agent.run` at MobileGym's evaluation sampling (temperature 0.1, top-p 0.95), 96 at a time over 4 processes that share one sandbox-create limit and its 0.5 s pacing, writes one line per episode and prints the mean reward and success rate, overall and per suite and difficulty. An episode the infrastructure aborted counts 0 and is counted apart, and a run in which every episode aborted exits 1. That includes any 4xx on an episode's first turn (a text-only model refusing the screenshot), any 4xx on a later one but a context-length 400 (auth, credit, rate limits, an adapter being published), and a model request the 1,800 s step budget outlasts. Only a later 400 whose message says the request is past the model's context, in SGLang's, vLLM's or OpenAI's wording, is the policy's and counted as refused; an endpoint that words it otherwise has its context refusals aborted rather than scored. `--api-key-file` and `--model` point it at an authenticated endpoint.

## Screenshot size

The model sees MobileGym's screenshot unchanged: 1080x2400, JPEG at quality 80. Qwen3-VL's processor (patch 16, merge 2, at most 16.7 M pixels) keeps it at 1088x2400: 10,200 vision patches and 2,550 tokens a screenshot, measured with Qwen3-VL-4B-Instruct's processor; a step of the smoke prefilled about 2,700 new tokens. There is one screenshot per request, so a step sample is 2,550 image tokens plus the text history, which grows with each step's reply over up to 70 steps (15 to 60 by difficulty, 10 more for answer-sheet tasks). `--max-tokens-per-gpu 34000` is the cookbook's packing target, not a measured bound: a later step past it trains in a micro-batch of its own, and `--max-seq-len 40960` truncates a sample beyond that. H200 memory at that length is not measured here; the GPU run (LIN-3672) measures it. A smaller screenshot would change what the model sees against the paper.

## Deliberate differences from MobileGym

- **Image tensors train.** The cookbook's trace converter drops the images from its training samples; Miles trains on them.
- **Matched sampling.** Top-p 0.95 trains through sampling-support replay, the trainer's distribution restricted to the tokens the sampler could pick, which needs a top-k bound (64) the cookbook does not set. Miles cannot combine replay with a reference KL, so the cookbook's 0.001 KL loss is left out.
- **Loss aggregation.** verl's `seq-mean-token-mean` averages each step sample's tokens, then the samples; Miles averages a rollout's tokens over all its step samples, then the rollouts.
- **Infrastructure failures.** The cookbook retries such an episode up to 3 times; here it is discarded (`InfraAbort`) and `check_no_aborted` drops its group.
- **A reply MobileGym's parser raises on** (a WAIT whose value is not a number) is bench_env's ERROR, an infrastructure failure there; here it is FORMAT_ERROR, scored, since the policy wrote it.
- **Limits the policy can hit.** A turn the session refuses (past the context) scores 0, where the cookbook's engine stops the episode at 32,768 prompt tokens; an episode past 1,800 s of steps scores 0 (the cookbook has no wall clock).
- **Screenshots** are the page server's PNG re-encoded as JPEG quality 80 with Pillow, where MobileGym takes Chromium's JPEG.
- **Fallbacks.** Where MobileGym's simulator API is missing, a swipe or drag falls back to a touch swipe, where MobileGym drags the mouse; the pinned build always has the API, and the parity tests cover the paths it takes.
- **One sandbox per episode,** a fresh browser, where the cookbook reuses a pool of pages reset in the background.
- **Validation runs out of the trainer.** The cookbook validates the 256 test tasks in-process every 10 steps; here `evaluate.py` scores the HF snapshot saved every 10 rollouts, at the same sampling, one reward per episode.
- **Per-turn length.** 1024 tokens, the cookbook's `max_response_length`; its agent asks for up to 8192, which its verl engine may let through.
- The abort penalty never applies, as in MobileGym's own runner (above).

