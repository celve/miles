# LLM-I: interleaved text and images with tools, trained with GRPO

[LLM-I](https://arxiv.org/abs/2509.13642) ([code](https://github.com/ByteDance-BandAI/LLM-I), [data](https://huggingface.co/datasets/ByteDance-BandAI/LLM-I)) trains an LLM to write answers with `<imgen>{'source': ..., 'description': ..., 'params': {...}}</imgen>` tags where images belong. Its reward runs each tag's tool (search, diffusion, code or edit), puts the images in place, counts them against the prompt's requested number, and asks an LLM judge (text and tag quality) and an MLLM judge (image quality and relevance). This recipe ports LLM-I's reward, tools and `recipe/llmi/llmi_grpo.sh` (Qwen3-4B-Instruct-2507, the paper's LLM-I-4B) to Miles at LLM-I commit `a20e409`. It is experimental until a run lays its curves over the paper's.

## Files

| File | What it does |
|---|---|
| `make_data.py` | Turns LLM-I's `train.parquet` / `test.parquet` into Miles prompt data: LLM-I's training system prompt and the row's prompt as chat messages, and the row's `data_source` and `extra_info` as metadata. |
| `reward.py` | `llmi_rm`, the reward; `log_rollout_data` and `log_eval_rollout_data`, the per-step metrics. |
| `tags.py`, `scoring.py` | Tag parsing and validation, the image-count rules, r_tool, the judges' score parsers and the composed reward, line for line from LLM-I. |
| `interleaved.py` | Runs a response's tags: edits after the images they edit, each tag replaced by `<image>` or `<fail_to_generate_image>`, per-tool counts. |
| `tools.py`, `judges.py` | The four tools and the two judges. |
| `system_prompts/` | LLM-I's `llmi.txt`, `llmjudge.txt` and `mllmjudge.txt`, unchanged. |
| `run_qwen3_4b_llmi.py` | The launcher. |

`tests/fast/examples/experimental/llmi/golden.json` holds what LLM-I's own code returns on the tests' fixtures (`make_golden.py` there regenerates it from an LLM-I checkout), and `test_golden.py` checks the port returns the same.

## The reward

For one response, as LLM-I's `LLMIRewardManager` scores it:

1. Drop any `<think>...</think>` block, then run the tags' tools and replace the tags.
2. Rule: the image count against `extra_info["image_num"]` (-1 none, 0 any, 99 at least one, n exactly n). Training rows (`split == "train"`) score `n_made / n` and lose 0.3 per image past n; test rows score 1 for the exact count, else 0.
3. LLM judge on the raw response: text and tag scores, 1-5. MLLM judge on the text with its images: quality, task relevance and text-image relevance, 1-5; 5/5/5 without asking when the response has no image, 1/1/1 when it has more than 10.
4. R = 0.2·rule + 0.5·llm + 0.3·mllm·rule, with llm = (1.4·text + 0.6·tag)/2 and mllm the mean of the three, each mapped by (x−1)/4.

A judge call that fails scores 1s, a score missing from an answer scores 1, text that is empty once images are removed scores text 1, and a tool or scoring stage that raises scores the response 0. The reward is never `None`.

### Logged metrics

Per rollout under `rollout/llmi/`, per eval dataset under `eval/<name>/llmi/`:

- `score/*`: LLM-I's training metrics, with its names: `img_num_score` (the rule, the paper's Fig. 7), `llm_score`, `llm_text_score`, `llm_image_score`, `r_tool`, `overall_score`, and `mllm_score`, `img_quality_score`, `ti_rel_score` (task relevance: image-question), `tq_rel_score` (text-image relevance) averaged only over responses with an image, as LLM-I averages them.
- `val/*` (eval only): veRL's validation means of the same components, zeros included.
- `stats/<tool>_total`, `_success`, `_success_rate`: tool calls and images back, summed over the batch.
- `tool_f1`, `tool_precision`, `tool_recall`: tools the response attempted against the prompt's `extra_info["tools"]`. No released code computes the paper's Fig. 6 tool F1, so it is defined here per response as F1 = 2|attempted ∩ listed| / (|attempted| + |listed|), 1 when both are empty, averaged over responses; a tool counts as attempted when LLM-I's per-tool `total` is above 0, that is when a parsed tag named it, whether or not the tag could run (an edit of an image that does not exist, malformed parameters) or an image came back.
- `failed_samples`, `llm_judge_failures`, `mllm_judge_failures`, `images`, `tags`, and tool and judge latencies.

`--llmi-sample-log` writes every scored response with its components; `--llmi-image-dir` keeps every image a tool returned.

## Run

The launcher's default fills 3 nodes of 8 GPUs, in this order: 2 trainer GPUs, 2 policy engines, the MLLM judge (Qwen2.5-VL-72B-Instruct, TP 4), the LLM judge (Qwen3-235B-A22B-Instruct-2507, TP 8), 7 Qwen-Image engines and 1 Qwen-Image-Edit engine. Miles numbers nodes by their IPv4 addresses, compared numerically (10.0.0.9 before 10.0.0.10), so node 0, the lowest address, holds the trainer, policy and MLLM judge, node 1 the LLM judge and node 2 the image engines.

1. Join a Ray cluster across the 3 nodes with its head on node 0. `--model-dir`, `--data-dir` and `--output-dir` must exist on every node; node-local disks are fine.
2. On node 1 and node 2, download the models their engines load into `--model-dir`:

```bash
hf download Qwen/Qwen3-235B-A22B-Instruct-2507 --local-dir /scratch/models/Qwen3-235B-A22B-Instruct-2507   # node 1
hf download Qwen/Qwen-Image --local-dir /scratch/models/Qwen-Image                                          # node 2
hf download Qwen/Qwen-Image-Edit --local-dir /scratch/models/Qwen-Image-Edit                                # node 2
```

3. On the head:

```bash
export MILES_SCRIPT_EXTERNAL_RAY=1             # use the joined cluster; the launcher refuses to run without it
export RAY_ADDRESS=http://127.0.0.1:8265       # the head's dashboard address
export SERP_API_KEY=...                        # unset, every search tag fails
python examples/experimental/llmi/run_qwen3_4b_llmi.py \
    --model-dir /scratch/models --data-dir /scratch/datasets --output-dir /scratch/out
```

`prepare` downloads, on the head, node 0's models (Qwen3-4B-Instruct-2507 and Qwen2.5-VL-72B-Instruct), LLM-I's data, the converted prompts, the policy's Megatron checkpoint and the code tool's venv (matplotlib, pandas, seaborn, numpy and scipy, pinned as the settings table says). `execute` submits the job through the Ray dashboard at `RAY_ADDRESS`; run it alone (`execute(ScriptArgs(...))`) when everything is in place. A layout other than the default moves engines between nodes; `ScriptArgs.models_by_node` lists what each node then needs. The rollout process, which runs the tools, stays on the head (`--pin-rollout-manager-to-head`), where that venv is. With `--graceful-ray-stop`, the launcher's default, and an external cluster, Miles neither stops that cluster nor sweeps the head for leftover `sglang` and `miles` processes, so a shared node's other work survives; the cluster stays up after the run.

## Settings against `llmi_grpo.sh`

Every setting of LLM-I's recipe, tools and judges, and what this recipe runs. Rows marked **differs** say why.

| LLM-I | This recipe |
|---|---|
| `train/train.parquet` (2,166 rows) and `train/test.parquet` (114 rows) | `make_data.py` converts both to JSONL with the row's `data_source` and `extra_info` as metadata |
| GRPO, std-normalized advantages (`norm_adv_by_std_in_grpo`, ε 1e-6) | `--advantage-estimator grpo`, Miles' default std normalization (unbiased std, ε 1e-6) |
| clip ratio 0.2 / 0.2, dual-clip `clip_ratio_c=10`, log-ratio clamped to ±20 | `--eps-clip 0.2` (high defaults to it), `--eps-clip-c 10`; Miles clamps at ±20 |
| no KL in reward or loss, entropy coefficient 0 | no `--use-kl-loss`, `--kl-coef 0`, `--entropy-coef 0` |
| `loss_agg_mode=token-mean`, over micro-batches of 4 sequences a GPU (`ppo_micro_batch_size_per_gpu=4`), on 16 ranks with `balance_batch` on | `--loss-token-mean-group-size 4 --loss-token-mean-partitions 16`: each token weighs 1/(64 × its group's tokens), as in veRL. veRL's `balance_batch` splits the step's 256 sequences into 16 partitions of equal size balanced by prompt+response length (Karmarkar–Karp, one per rank); Ulysses SP 2 all-gathers each pair of ranks' partitions, so a data-parallel group holds 32 sequences, and its 8 micro-batches of 4 never straddle the two partitions. Each micro-batch's loss is its token mean divided by 8 (gradient accumulation); Ulysses' gather multiplies the gradient by 2 and FSDP averages it over 16 ranks, so the step's gradient is the mean of 64 micro-batch token means. Miles cuts the same groups from the same partitions and gives each sample its group's mean token count as its loss denominator. `test_trainer.py` checks every token's weight against LLM-I's own veRL functions. |
| 32 prompts × 8 responses, mini-batch = batch, 1 PPO epoch; old log-probs recomputed by the actor in micro-batches of 8 sequences a GPU (`log_prob_micro_batch_size_per_gpu=8`, no dynamic batching) | `--rollout-batch-size 32 --n-samples-per-prompt 8 --global-batch-size 256` (one optimizer step a rollout); Miles recomputes them by default, in its token-budget micro-batches (below); the split does not change the values |
| reference model (`ref.*`: log-prob micro-batching, offload off, SP 2) | not built: veRL builds one only for KL in the reward or loss, and so does Miles; KL is off in both. `--ref-load` only names the initial checkpoint. |
| prompts ≤ 8,192 tokens, `truncation=error`, no overlong filter | `make_data.py` refuses a longer prompt; no `--rollout-max-prompt-len` |
| responses ≤ 24,576 tokens, in training and validation | `--rollout-max-response-len 24576 --eval-max-response-len 24576` |
| shuffled, 1 epoch: 2,166 // 32 = 67 steps | `--rollout-shuffle --num-epoch 1`: 67 steps. **Differs:** the order (seed 42, not veRL's sampler seed). |
| system prompt replaced by `llmi.txt`, chat template with a generation prompt | `make_data.py` writes it as the system message; `--input-key prompt --apply-chat-template` |
| sampling temperature 1, top-p 1, top-k −1 | the same, explicit |
| AdamW lr 1e-6, β (0.9, 0.999), ε 1e-8, weight decay 0.1, grad clip 1 | `--optimizer adam --lr 1e-6 --adam-beta1 0.9 --adam-beta2 0.999 --adam-eps 1e-8 --weight-decay 0.1 --apply-wd-to-all-params --clip-grad 1.0`: every parameter decays, norm weights included, as in veRL's single AdamW group (Megatron otherwise exempts biases and 1-D weights). |
| 5 warmup steps from 0, cosine (0.5 cycles) to `min_lr_ratio=0.01` over the 67 steps | `--lr-warmup-iters 5 --lr-decay-style cosine --min-lr 1e-8 --lr-decay-iters 67`: the same lr at every step, 0 on the first, also in a run `--num-rollout` stops early |
| validation before training, every 10 steps and after the last step, n = 1, greedy | `--eval-prompt-data llmi_test test.jsonl --eval-interval 10 --n-samples-per-eval-prompt 1 --eval-temperature 0`; Miles also evaluates before training (its default) and after the last step |
| checkpoint every 10 steps and after the last step, to `default_local_dir` | `--save-interval 10 --save <output-dir>/<run>/checkpoints`; Miles also saves after the last step |
| logging: console and W&B (project `LLMI`, run `Qwen3-4B-main`); 8 validation responses per validation, and 8 training responses every 20 steps (`log_val_generations=8`, `log_train_generations=8`, `log_train_freq=20`) | console, and W&B when `WANDB_API_KEY` is set (project `miles-run_qwen3_4b_llmi`); the metrics above per step; `--llmi-sample-log` writes every training and validation response of every step with its components. **Differs:** no W&B sample tables; the JSONL holds all responses instead of 8. |
| veRL FSDP (no parameter or optimizer offload, `fsdp_size=-1`), Ulysses SP 2, 2 nodes × 8 GPUs, gradient checkpointing, padding removed, micro-batches of 4 sequences a GPU (`use_dynamic_bsz=false`, so `ppo_max_token_len_per_gpu` is unused) | **Differs:** Miles' Megatron trainer on 2 GPUs (TP 1, no offload), packed sequences with no padding, token-budget micro-batches (`--use-dynamic-batch-size --max-tokens-per-gpu 32768`), full recompute (`--recompute-granularity full`); the job takes 3 nodes because the judges and image engines run in it |
| vLLM rollout, TP 2, 0.8 memory, `max_num_batched_tokens=32768` (its scheduler's tokens per step) | **Differs:** 2 SGLang engines (TP 1), `--sglang-mem-fraction-static 0.8`, SGLang's scheduler defaults (chunked prefill 8,192 tokens, 16,384 prefill tokens a batch, as the smoke resolved them); scheduling, not results |
| `max_num_gen_batches=-1` | set in the script but never passed to veRL; nothing to map |
| reward factors 1.4 / 0.6 / 1 / 1 / 1, 0.5 / 0.3 / 0.2 | `--llmi-*-factor` defaults |
| diffusion: Seedream 3.0 (or Qwen-Image on its diffusers server: 1024×1024, 25 steps, no negative prompt, so no CFG, a fresh seed, one attempt with a 120 s timeout) | **Differs:** Qwen-Image as frozen SGLang Diffusion engines, sent 1024×1024, 25 steps, `guidance_scale=1` (SGLang otherwise runs CFG with a blank negative prompt) and a random seed (otherwise always 42); one attempt, 120 s; one request in flight per engine |
| edit: SeedEdit 3.0 (or Qwen-Image-Edit: 50 steps, no CFG) | **Differs:** Qwen-Image-Edit on SGLang Diffusion: 50 steps, `guidance_scale=1`, the input's aspect ratio at about 1024×1024, one attempt, 120 s |
| search: SerpAPI `google_images`, top 15, first image that downloads (2 s) with 400×400 to 5120×5120 pixels of area; 3 tries for an empty result | the same. **Differs:** the released client cannot run (`.ok()` on parsed JSON, `.result` on a list, a `"url"` key SerpAPI does not return); this one checks the HTTP status and downloads each result's `original` URL. |
| code: model code between LLM-I's header and footer, `python -c` in a subprocess, 10 s, unsandboxed, in the trainer's interpreter | the same, in a venv. **Differs:** the venv holds what policy code imports from LLM-I's environment, at versions of its time: numpy<2 (its `requirements.txt`), pandas<3 (pandas 3 rejects the `"M"` and `"Y"` frequencies policy code uses), matplotlib<3.11, seaborn 0.13.2, and scipy, which vLLM installs there. |
| 6 responses' tools at once, 8 tool calls each, 8 responses judged at once | `--llmi-max-tool-samples 6 --llmi-max-tool-calls 8 --llmi-max-judged-samples 8` |
| LLM judge: Qwen3-235B-A22B-Instruct-2507 (vLLM, TP 8, 32k context), temperature 0.5 and a random seed sent; top-k 20 and top-p 0.8 from its generation config; `enable_thinking=False` in the body | **Differs:** on SGLang (TP 8, `context_length` 32768), sent all of them; `enable_thinking` is left out, since vLLM ignores the unknown field and the model does not think |
| MLLM judge: Qwen2.5-VL-72B-Instruct (vLLM, TP 8, 32k context, ≤ 20 images), JPEG images; temperature 1e-6 and repetition penalty 1.05 from its generation config; `max_pixels` 28·28·1000 in each `image_url` | **Differs:** on SGLang (TP 4, `context_length` 32768), sent the sampling explicitly. Images go as they are: vLLM reads only `image_url.url`, so LLM-I's `max_pixels` field did nothing and its judge's processor applied Qwen2.5-VL's own limit (12,845,056 pixels), as SGLang's does. `--llmi-mllm-max-pixels` would scale them first. |
| judge calls: OpenAI client, 3 attempts on connection errors, timeouts, 408, 409, 429 and 5xx; 100 s (LLM) and 150 s (MLLM) | the same |
