# Harbor in-process on cloud sandboxes

This example runs [Harbor](https://github.com/harbor-framework/harbor) trials
**inside the rollout worker**: the agent function builds a `TrialConfig` and
calls `Trial.run()` directly, with the task sandbox on a cloud
[sandbox provider](../../../docs/user-guide/sandbox-providers.md) the worker
reaches over the network. There is no agent server.

Compared with [`examples/swe-agent-harbor-docker`](../../swe-agent-harbor-docker/README.md):

| | agent server (`swe-agent-harbor-docker`) | in-process (this example) |
| --- | --- | --- |
| Where `Trial.run()` runs | a separate host with a Docker daemon | the rollout worker |
| Sandbox backends | `docker` (local), `daytona` via the server's env | any cloud sandbox provider the worker can reach |
| Moving parts | trainer → HTTP → agent server → Harbor | trainer → Harbor |
| Use it when | tasks must run on the local Docker daemon | sandboxes are cloud-hosted |

Everything on the trainer side is the same: TITO, the session server, GRPO, the
reward hook (`generate.py` from the agent-server example).

## 1. Install Harbor in the rollout environment

Harbor now runs where the rollout workers run, so it goes into the Miles
image / environment. Use the `harbor-miles-v0.28.0` branch of
`celve/harbor`, upstream v0.28.0 with Miles's fork merged in — the terminus-2
truncation policy it carries is required for TITO (see the agent function's
header for the full list) — with the extra for your backend:

```bash
# uv, not pip: the branch carries a uv-workspace dependency pip cannot resolve
uv pip install "harbor[e2b] @ git+https://github.com/celve/harbor@harbor-miles-v0.28.0"
# or harbor[daytona], harbor[modal], harbor[novita], ...
```

## 2. Provision the sandbox backend

Credentials and endpoints for every provider are in
[Sandbox Providers](../../../docs/user-guide/sandbox-providers.md). The launch
command below uses E2B:

```bash
mkdir -p ~/.config/e2b && echo e2b_... > ~/.config/e2b/api_key
```

The run fails at startup when the E2B API refuses this key or cannot be reached.

On an [AgentENV](https://github.com/kvcache-ai/AgentENV) deployment, launch
with `HARBOR_ENV_TYPE=agentenv` instead of `e2b` when task Dockerfiles `COPY`
or `ADD` files or have several `FROM`s: `e2b` cannot build those there, and
`agentenv` builds them with AgentENV's `aenv` CLI. It takes the same
`harbor[e2b]` install, E2B endpoint and key, and needs `aenv` 0.2.3 or later
on the `PATH` of every rollout worker. Pin `e2b<2.67` alongside: 2.67 cannot parse AgentENV's
sandbox info and retries each sandbox for about 4 s.

```bash
curl -fsSL https://github.com/kvcache-ai/AgentENV/releases/latest/download/install-cli.sh | bash
```

The script installs into `/usr/local/bin` when it can write there and into
`~/.local/bin` otherwise. When the workers' `PATH` has neither, give the script
a directory it does have, as `| INSTALL_DIR=<dir> bash`. The launcher refuses
to start without a new enough `aenv` on its own `PATH`, and the run fails at
startup when the node running the rollout lacks one.

Task directories: `HARBOR_TASKS_DIR` must contain one Harbor task dir per
`metadata.instance_id` in the training data (same as the agent-server example);
put it on a filesystem every worker can read. The launcher checks every row
before it starts the run and lists those without one; during a run, such a row
only drops its own samples.

**Network.** In-sandbox agents (mini-swe-agent, claude-code) call the model
from inside the sandbox, so the sandbox platform must reach the Miles session
server. `--session-server-external-host` is the address the sandboxes reach it
on: the driver builds the URL the agent gets from it and keeps the session
servers on the head node. On a multi-node job see the network note in
[the agent-server example](../../swe-agent-harbor-docker/README.md). Two port
ranges must route from the sandbox network: one
session-server port per worker starting at `--session-server-port` (30000-30031
for `run.py`'s 32 workers) and the SGLang router's 31000. Host-process agents
(terminus-2, computer-1) call the model from the worker and need no sandbox egress.

## 3. Prepare data

Same as the agent-server example:

```bash
python examples/swe-agent-harbor-docker/download_and_process_data.py \
    --input /path/to/terminal-bench.jsonl \
    --output /path/to/tb2_train.jsonl \
    --agent-name mini-swe-agent \
    --prompt-key instruction
```

## 4. Launch

```bash
HARBOR_ENV_TYPE=e2b python examples/experimental/harbor/run.py \
    --num-nodes 1 --num-gpus-per-node 8 --skip-prepare \
    --megatron-path /root/Megatron-LM \
    --hf-checkpoint /path/to/GLM-4.7-Flash \
    --ref-load /path/to/GLM-4.7-Flash_torch_dist \
    --save-dir /path/to/checkpoints \
    --prompt-data /path/to/tb2_train.jsonl \
    --harbor-tasks-dir /path/to/harbor_tasks \
    --session-server-external-host <trainer-address-reachable-from-the-sandboxes> \
    --rollout-batch-size 4 --n-samples-per-prompt 8 --global-batch-size 32 \
    --num-rollout 200 --save-interval 10
```

`--save-dir` needs real headroom: a GLM-4.7-Flash torch_dist checkpoint with
optimizer state is several hundred GB, and the end-of-run save will fill
whatever is there.

`HARBOR_ENV_TYPE` has no default: the backend decides whose quota a run spends.
Backend-specific settings go in `HARBOR_ENV_KWARGS` as a JSON object (Harbor's
`EnvironmentConfig.kwargs`), e.g. `'{"auto_snapshot": true}'` for Daytona.

`HARBOR_OVERRIDE_CPUS`, `HARBOR_OVERRIDE_MEMORY_MB`, and
`HARBOR_OVERRIDE_STORAGE_MB` replace a task's declared resource values. They do
not change how Harbor enforces CPU or memory. Set
`HARBOR_CPU_ENFORCEMENT_POLICY` or `HARBOR_MEMORY_ENFORCEMENT_POLICY` to one of
Harbor's `auto`, `request`, `limit`, `guarantee`, or `ignore` modes when the
provider default is not the desired contract. For example, Modal CPU `auto` is
a hard request-and-limit pair; use `HARBOR_CPU_ENFORCEMENT_POLICY=request` to
keep the requested CPU guarantee while allowing burst capacity.

Every remaining knob — timeouts and their layering, failure semantics, the
full env-var reference — is documented in `harbor_agent_function.py`'s header,
next to the code that reads it.

Harbor's `computer-1` screenshot agent trains with Qwen3-VL when the launcher
passes `agentic_train_args(..., tito_model="qwen3_vl", session_media_dir=<dir every engine reads>)`,
which selects `--use-session-server v2 --multimodal-token-space-processing` with the
`--sglang-enable-token-space-processor`, `--shared-media-dir` and
`--use-miles-router` that session images require. Qwen3-VL clicks on a 0-999 grid while
computer-1's generic provider reads pixels, so set `HARBOR_CUA_COORDINATE_SPACE=normalized_0_999`,
which patches that provider to prompt for and rescale a 0-999 grid. Other computer-1 settings,
such as the desktop size, go in `HARBOR_AGENT_KWARGS`. computer-1 starts its own Xvfb, XFCE
and Chromium; to drive a desktop the task image already runs on `:1` instead, set
`HARBOR_CUA_DESKTOP=existing`, with `HARBOR_CUA_SETTLE_SEC`, `HARBOR_CUA_SCREENSHOT_SIZE`,
`HARBOR_CUA_CAPTURE_COMMAND` and `HARBOR_CUA_KEEP_SCREENSHOTS` as `harbor_agent_function.py`'s
header describes. The image needs `xdotool` on its PATH, and ImageMagick's `import` and `convert`
unless `HARBOR_CUA_CAPTURE_COMMAND` takes the screenshot.

On B300, also pass `--sglang-mm-feature-transport cuda_ipc`. SGLang picks it by default only on Hopper, and
without it every call's pixels are copied through host memory on the engine's tokenizer event loop, the loop
that also answers `/health`; under desktop load the Miles router can then stop routing to the engine. For the
same reason, run desktop trials in worker mode (section 5) so the harness's CPU load stays off the GPU host.

## WebHarbor and WildAWM tasks

[WebHarbor](https://github.com/aiming-lab/WebHarbor) (`ChilleD/WebHarbor-Tasks` on Hugging Face) and
WildAWM (`ChilleD/WildAWM`) publish Harbor task dirs. Both are for research use only: WebHarbor has
no top-level license and marks 14 sites noncommercial, and WildAWM has none.

Their images start the site, browser and services in their ENTRYPOINT, which the E2B and AgentENV
backends run only when asked to: each template then boots the world at build, waits for the task's
healthcheck and snapshots it, so every sandbox resumes with the world up. Set, for WildAWM,
`HARBOR_ENV_KWARGS='{"run_entrypoint": true}'`, and for WebHarbor
`HARBOR_ENV_KWARGS='{"run_entrypoint": true, "entrypoint_env": ["WH_SITE", "WH_PORT", "WH_DB_NAME"]}'`,
which keeps one template per site rather than one per task. `prepare_web_tasks.py` copies the task dirs into one
`HARBOR_TASKS_DIR` and writes the prompt rows. For WebHarbor it moves the task question,
`WH_TASK_QUES`, from the sandbox env to the verifier's, since the sandbox service refuses to create
a sandbox whose env holds `<...>`, and stops the verifier copying the site DB (up to 98 MB) into
the logs Harbor downloads. It skips the WildAWM tasks whose world never restores its seed
(`WILDAWM_UNRESTORABLE`):

```bash
hf download ChilleD/WebHarbor-Tasks --repo-type dataset --include 'tasks/4shared--0/*' --local-dir wh
python examples/experimental/harbor/prepare_web_tasks.py --kind webharbor --agent-name openwebrl \
    --out /data/harbor_tasks --rows /data/webharbor.jsonl wh/tasks/4shared--0

hf download ChilleD/WildAWM --repo-type dataset --include 'dataset/train-rl-208-set/*' \
    --include 'tools/contracts/*' --local-dir wa
python examples/experimental/harbor/prepare_web_tasks.py --kind wildawm --agent-name opencode \
    --contract wa/tools/contracts/completion_contract.md \
    --out /data/harbor_tasks --rows /data/wildawm.jsonl wa/dataset/train-rl-208-set/*
```

**WebHarbor's agents** run inside the task container, so the sandboxes must reach the session
servers (see Network above). They were written for Harbor 0.24; `webharbor_compat.py` loads them,
unchanged, from a WebHarbor checkout:

```bash
git clone https://github.com/aiming-lab/WebHarbor && export WEBHARBOR_DIR=$PWD/WebHarbor
export PYTHONPATH=$PWD/examples/experimental/harbor:$PYTHONPATH
export HARBOR_AGENT_IMPORT_PATH=webharbor_compat:OpenWebRLWebHarbor   # rows' agent_name: openwebrl
export HARBOR_AGENT_KWARGS='{"checkpoint": "/path/to/the/policy/hf/checkpoint"}'
```

`OpenWebRLWebHarbor` (rows' `agent_name` `openwebrl`) and `BrowserUseWebHarbor`
(`browseruse-webharbor`) have bindings. OpenWebRL takes the request's temperature, top-p, top-k and
max tokens. Its prompt limit is `HARBOR_MAX_SEQ_LEN`, or, under the sample's `max_seq_len` that Miles caps a
turn's prompt and reply with, that cap less its reply limit (the request's max tokens, else `max_response_len` in
`HARBOR_AGENT_KWARGS`; a trial with neither is refused), so every turn it accepts keeps its whole reply. It reads the policy's chat template to decide its `<think>` prefill, so pass the
checkpoint, or `"assistant_prefill": "none"`. The prefill is a trailing assistant message sent with
`continue_final_message`, which the session server refuses because it renders every request with a new
generation prompt, so a session-server run needs `"assistant_prefill": "none"`; a WebHarbor RL checkpoint's
template opens `<think>` itself, so only the Instruct base model loses it. `OpenCodeWebHarbor`
loads but has no binding: it names the provider `openai`, which OpenCode serves through the
Responses API that the session server does not answer (see the `opencode` binding).
WebHarbor tasks name a prebuilt image, so `HARBOR_ENV_TYPE=e2b` builds them; the anonymous Docker
Hub pull limit (about 100 per 6 hours per IP) applies to the first build of each site's image.

`run_webharbor_qwen3_vl_4b.py` trains Qwen3-VL-4B-Instruct on WebHarbor tasks with OpenWebRL, with
`"assistant_prefill": "none"` and WebHarbor RL's decoding; its top-p needs an SGLang that returns flat sampling
masks (sglang `1aa45c6617`). Screenshots
need the tree session server with images (`agentic_train_args(session_media_dir=...)`: `--use-session-server v2
--multimodal-token-space-processing --use-miles-router --sglang-enable-token-space-processor --shared-media-dir`);
the default server (v1) refuses media. OpenWebRL keeps only its latest screenshot, so each turn rewrites the
observation before it. v1 would roll the session back past that rewrite and keep only the last turn; on v2 each
turn opens a root of its own, and the default picker keeps every root, so each turn becomes a sample with its one
screenshot, trained on its own reply and carrying the trajectory's reward, as OpenWebRL's turn-level training has
it. Raising OpenWebRL's `context_num_screenshots` through `HARBOR_AGENT_KWARGS` to at least its step budget
keeps every screenshot instead, so no turn rewrites an earlier one and the trajectory becomes one sample.
Handed a plain OpenAI-compatible endpoint as its session URL, the agent function runs WebHarbor
tasks end to end, for evaluation or smoke runs.

**WildAWM** runs through the `opencode` binding with the OpenCode version its tasks were validated
with, on `HARBOR_ENV_TYPE=agentenv`, since its Dockerfiles `COPY`:

```bash
unset HARBOR_AGENT_IMPORT_PATH   # native OpenCode, not a WebHarbor agent
export HARBOR_ENV_TYPE=agentenv HARBOR_ENV_KWARGS='{"run_entrypoint": true}' HARBOR_AGENT_KWARGS='{"version": "1.17.7"}'
# the describe_image tool's model, read by each task's environment.env
export WILDAWM_VISION_LLM_ENDPOINT=http://vision-server:8000/v1 WILDAWM_VISION_LLM_MODEL_NAME=vision-model
```

The launcher forwards `WEBHARBOR_DIR` and every `WILDAWM_*` variable to the rollout processes, and
the agent function forwards `WILDAWM_*` (and `webharbor_compat` `WEBHARBOR_*`) to an agent worker,
where Harbor resolves the task env; a worker host needs its own WebHarbor checkout at that path.

To train through the session server, keep OpenCode's side conversations off the session URL. OpenCode
sends its title, summary and compaction agents and its subagents to the same endpoint as the agent, and
each of those requests rewrites the session's history, so collection finds no trajectory. Send them to
another served model with `HARBOR_OPENCODE_CONFIG`, which the binding merges into its OpenCode config,
turn compaction off, and launch with `--session-message-matcher loose_tool_call`, since OpenCode
re-serializes tool-call arguments:

```bash
export HARBOR_OPENCODE_CONFIG='{"provider": {"aux": {"npm": "@ai-sdk/openai-compatible",
    "options": {"baseURL": "http://vision-server:8000/v1", "apiKey": "dummy"}, "models": {"vision-model": {}}}},
  "agent": {"title": {"model": "aux/vision-model"}, "summary": {"model": "aux/vision-model"},
            "compaction": {"model": "aux/vision-model"}, "explore": {"disable": true}, "general": {"disable": true}},
  "permission": {"task": "deny"}, "compaction": {"auto": false, "prune": false}}'
```

With compaction off a trajectory runs until the agent stops, times out or the engine refuses its context.
WildAWM turns carry 30k-40k prompt tokens, so give the run a `--max-seq-len` of at least 65536.

A round starts every free slot at once. On AgentENV, 160 creates in the same second left some
sandboxes failing `WaitReady` ("timed out waiting for envd"); `HARBOR_TRIAL_START_INTERVAL_SEC=0.5`,
which spaces trial starts across every process sharing `HARBOR_TRIALS_DIR`, held 160 concurrent
WildAWM environments with no sandbox-start failure over 1,024 trials.

Each task builds its own template on the 3.46 GB runtime image. The training reward is the binary
`reward` its verifier writes; the per-check results in `reward.json` reach the sample's
`eval_report`. A world or verifier defect writes no reward file, which Harbor reports as an error
and this function scores 0.

## 5. Optional: run the trials on a CPU box

Host-process harnesses (`computer-1`, `terminus-2`) and their verifiers use the rollout host's CPUs, one Python
process per trial. To move that work off the GPU box, run an agent worker on a CPU machine:

```bash
python -m miles.rollout.agentic.worker --host 0.0.0.0 --port 11100 --keep-env HARBOR_TASKS_DIR E2B_API_KEY_FILE
```

Then launch with `--agent-worker http://<cpu-box>:11100`, which passes `--custom-agent-function-mode worker` and
`--custom-agent-function-worker`.
Each trial still runs this example's agent function through the `subproc` path, now as a child of the worker. Its
reports and verdict come back to the rollout, and cancelling the rollout's call cancels the trial.

- **Environment.** Each call carries the sandbox providers' key-file and address vars, this example's `HARBOR_*` and
  `AGENT_*`, and the `WORKER_ENV` tuple of each module `HARBOR_AGENT_IMPORT_PATH` and `HARBOR_VERIFIER_IMPORT_PATH`
  name. A recipe whose agent or verifier reads its own vars, such as `LITE_*`, declares them there:
  `WORKER_ENV = ("LITE_*",)` beside its verifier class. Name the vars whose value differs on the worker host, such as
  the task dir and key file paths, in the worker's `--keep-env`.
- **Imports.** The worker host needs this checkout and the agent and verifier modules on its `PYTHONPATH`. It needs no
  torch, sglang or ray. The rollout host needs harbor and the modules those two vars name as well: it imports them to
  read their `WORKER_ENV`, and a module that does not import there stops the rollout with an error naming it.
- **Network.** A host-process harness calls the session servers at `--session-server-external-host` from the worker
  host, so that host needs the route. An installed agent (mini-swe-agent, claude-code) still calls them from its
  sandbox, so the sandbox needs it, as without a worker.

## Validation

This README's command has been run end to end: 8×H200, real training mode with
the batch dials reduced, both trials scoring reward 1.0 and one GRPO step
completed. Which sandbox providers this path has been run on is the table in
[Sandbox Providers](../../../docs/user-guide/sandbox-providers.md).
