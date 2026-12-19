# AgenticVBench v1: Isolated Multimodal Evaluation & GRPO in Miles

This example runs the 64 programmatic-reward [AgenticVBench v1](https://github.com/PhiloLabs/agentic-vbench/tree/e9519fb76bff77e5eba934355151448792ae0cd1) video/audio editing tasks (Assembly 18, Sequencing 28, Repair 18) on Miles's Harbor 0.28 + AgentENV + SGLang token-space multimodal stack (`Qwen/Qwen3.8-27B`).

## Design

- **Pinned inputs & local cache (`manifest.py`, `prepare.py`, `media_pins.json`):** Pins `PhiloLabs/agentic-vbench` at `e9519fb` and all 64 Hugging Face media zips by exact repo commit SHA and LFS SHA256. Splits Repair zips strictly into policy-visible `materials/` and verifier-only `golden/`.
- **Single shared no-network AgentENV template (`build_template.py`, `inspect_media.py`):** Installs the union of upstream apt/pip deps plus `/opt/vbench/inspect_media.py` once. Policy sandboxes run with `network_mode = "no-network"` (`allow_internet_access=False`).
- **Host-side multimodal shell agent (`agent.py`):** Runs in the rollout worker as a Harbor `BaseAgent`, calling Miles's session server v2 directly with append-only tool history (`run_bash`, `inspect_video`, `inspect_image`, `inspect_audio`, `finish`). Frame contact sheets and audio spectrograms return as base64 `image_url` blocks through Miles token-space multimodal replay; `--no-vision-enabled` runs the matched metadata-only ablation.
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

3. Run isolated evaluation (`--mode debug_rollout_only`) or 12-task GRPO (`--mode train`):
```bash
python examples/experimental/agentic_vbench/run_qwen3_8_27b_agentic_vbench.py \
    --mode debug_rollout_only \
    --prompt-data /scratch/lin4112/data/smoke6.jsonl \
    --num-rollout 1 --rollout-batch-size 6 --n-samples-per-prompt 2
```
