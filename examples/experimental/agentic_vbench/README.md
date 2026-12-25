# AgenticVBench v1: Isolated Multimodal Evaluation & GRPO in Miles

This example runs the 64 programmatic-reward [AgenticVBench v1](https://github.com/PhiloLabs/agentic-vbench/tree/e9519fb76bff77e5eba934355151448792ae0cd1) video/audio editing tasks (Assembly 18, Sequencing 28, Repair 18) on Miles's Harbor 0.28 + AgentENV + SGLang token-space multimodal stack (`Qwen/Qwen3.8-27B` or `Qwen/Qwen4-35B-A3B`).

## Design

- **Pinned inputs & local cache (`manifest.py`, `prepare.py`, `media_pins.json`):** Pins `PhiloLabs/agentic-vbench` at `e9519fb` and all 64 Hugging Face media zips by exact repo commit SHA and LFS SHA256. Splits Repair zips strictly into policy-visible `materials/` and verifier-only `golden/`.
- **Single shared no-network AgentENV template (`build_template.py`, `inspect_media.py`):** Installs the union of upstream apt/pip deps plus `/opt/vbench/inspect_media.py` once. Policy sandboxes run with `network_mode = "no-network"` (`allow_internet_access=False`).
- **Host-side multimodal shell agent (`agent.py`):** Runs in the rollout worker as a Harbor `BaseAgent`, calling Miles's session server v2 directly with append-only tool history (`run_bash`, `inspect_video`, `inspect_image`, `inspect_audio`, `finish`). Frame contact sheets and audio spectrograms return as base64 `image_url` blocks through Miles token-space multimodal replay; `--no-vision-enabled` runs the matched metadata-only ablation.
- **Claude Code as the agent (`claude_agent.py`, `session_bridge.py`, `sandbox_bridge.py`):** A JSONL row with `agent_name: claude-code` runs the pinned Claude Code CLI inside the policy sandbox instead, with `Bash`, `Read`, `Write` and `Edit` only, and no compaction, memory or background tasks. The sandbox has no network: the CLI calls a bridge on `127.0.0.1` whose requests leave on stdout and whose replies arrive on stdin, and the host forwards only `POST .../v1/messages` of the episode's own session. Frames reach the model when the CLI opens a rendered image with `Read`; the session server's Messages route records them as token-space `image_url` parts.
- **Isolated grading (`verifier.py`):** Exports only `/workspace/output/` from the policy sandbox (omitting symlinks) and grades it inside a fresh no-network verifier sandbox against pristine cached `materials/`, cached Repair `golden/`, and pinned `e9519fb` `judge.py`. Verifier infrastructure errors raise `VerifierInfraError` -> Miles `InfraAbort` rather than scoring 0.

## Quickstart

1. Build the shared AgentENV template once:
```bash
E2B_API_URL=https://sandbox-service-control-plane.tail134ba0.ts.net \
    python examples/experimental/agentic_vbench/build_template.py
```

2. Cache verified media + Repair gold and stage flat Harbor task directories + JSONL files:
```bash
python examples/experimental/agentic_vbench/prepare.py \
    --upstream-repo /path/to/agentic-vbench \
    --cache-dir /scratch/lin4112/cache \
    --tasks-dir /scratch/lin4112/tasks \
    --data-dir /scratch/lin4112/data \
    --subset all64
```

3. For Claude Code, bake the CLI into its own template, write rows that name it, and point `VBENCH_TEMPLATE_ID` at the template:
```bash
python examples/experimental/agentic_vbench/build_template.py --claude-code
python examples/experimental/agentic_vbench/prepare.py --subset pilot2 --agent-name claude-code \
    --upstream-repo /path/to/agentic-vbench --cache-dir ... --tasks-dir ... --data-dir ...
```

4. For Claude Code, launch with `--extra-args "--session-message-matcher session_matcher.claude_code_message_matches"`: it rewrites tool inputs before replaying them, and the default strict matcher would then split one episode into several training samples.

5. Run isolated evaluation (`--mode debug_rollout_only`) or 12-task GRPO (`--mode train`):
```bash
python examples/experimental/agentic_vbench/run_qwen3_8_27b_agentic_vbench.py \
    --mode debug_rollout_only \
    --prompt-data /scratch/lin4112/data/smoke6.jsonl \
    --num-rollout 1 --rollout-batch-size 6 --n-samples-per-prompt 2
```

6. To run Qwen4-35B-A3B instead, add `--model-name Qwen4-35B-A3B`. On an 8-GPU node, 4 GPUs train (TP 2, EP 4) and 4 serve (two engines of 2 GPUs) without sharing memory, so rollout and training do not take turns loading. Routing replay is on, as in Miles's [Qwen4 recipe](../../../docs/models/qwen/qwen4.md), and so is the prefix cache, which that recipe turns off: Claude Code resends its whole history on every call. `--no-skip-prepare` converts the checkpoint first. Reasoning takes `--enable-thinking --reasoning-effort xhigh` (or `high`, `low`).
