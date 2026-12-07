---
title: Flow-GRPO in Miles
---

The rest of these pages describe the standalone [miles_diffusion](https://github.com/radixark/miles_diffusion)
repository. One recipe also runs from Miles itself: Flow-GRPO on SD3.5-medium with the OCR reward, ported from
miles_diffusion at `221f965f`.

```bash
export HF_TOKEN=...  # SD3.5 is gated; the launcher installs CPU PaddleOCR when missing
python scripts/run_sd35_medium_flow_grpo_ocr.py --num-rollout 600
```

`--model-kind diffusion` selects the diffusion path inside Miles' own driver and control plane, and sets the rollout
function, data source and converter hooks; Miles' default rollout and perf panels log the rest, without token metrics:

| Piece | Where |
| --- | --- |
| Engine | `sglang.multimodal_gen`, launched like a frozen diffusion model's engine (`miles/backends/sglang_utils/sglang_engine.py`) plus the LoRA-merge server args a trained DiT needs, and served through the Miles router. The trained model is the run's policy |
| Rollout | `miles.rollout.diffusion_rollout.rollout_fn.DiffusionRolloutFn`: SDE-sampled trajectories from `/rollout/generate`, scored through `rm_hub` by `--rm-type ocr` or a `--custom-rm-path`, per microgroup or per group under `--group-rm` |
| Reward | `--rm-type ocr` scores each image with CPU PaddleOCR on the reward pool named `ocr` (`--reward-pool-config`, scorer `miles.rollout.rm_hub.ocr.OcrBatchScorer`); the recipe declares it. A CPU pool holds no GPU, so it runs beside `--colocate` |
| Train data | `miles.rollout.diffusion_rollout.conversion`: rewards through the text runs' post-process boundary (`--reward-key`, `--custom-reward-post-process-path`, `--disable-rewards-normalization`), Flow-GRPO advantages, one train pair per SDE step, one row per image in the DP split |
| Trainer | `miles.backends.fsdp_utils.diffusion.actor.DiffusionFSDPTrainRayActor`: the FSDP2 DiT with a PEFT LoRA adapter, Flow-GRPO loss, KL to the LoRA base |
| Weight sync | LoRA A/B pairs over CUDA IPC, merged by the engine (`lora_merge`) |

Supported today: the SD3 family, LoRA, colocated GPUs, FSDP, the `sde` sampler and the OCR reward. Under
`--deterministic-mode` a 2-rollout run reproduces miles_diffusion's metric series bit for bit on the same image.
`tests/e2e/fsdp/test_sd35_medium_flow_grpo_ocr_2xGPU.py` checks that series against a recorded standard, with
tolerances that absorb engine, torch and PaddleOCR differences between images; `MILES_DIFFUSION_PARITY_EXACT=1`
makes it exact, the parity check on the recording image. An SGLang whose fp16 LoRA merge is one fused `addmm_`
(`d260e15` on) rounds the synced weights differently, so the test checks it against a second standard recorded on
such an SGLang.
