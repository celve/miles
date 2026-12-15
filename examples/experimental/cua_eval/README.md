# Baseline evals through upstream harnesses

Tools for scoring a base model, such as Qwen3.8-27B, on CUA and terminal benchmarks with each benchmark's own
harness and reference agent. Miles adds no agent here: it serves the model behind an OpenAI-compatible endpoint
that the upstream agent calls, and turns the harness's result files into one table.

| File | What it does |
|---|---|
| `serve.py` | One TP1 SGLang engine per GPU behind sgl-router, at `http://<host>:<port>/v1` |
| `results.py` | The per-attempt row, converters for Harbor jobs and OSWorld result directories, and the report |
| `smoke_osworld_qwen.py` | `run` replays recorded OSWorld screenshots through OSWorld's `mm_agents.qwen.QwenAgent` and classifies each reply with upstream's parser; `rescore` reclassifies stored replies |
| `bench_throughput.py` | Seconds and output tokens per turn for growing multi-image chats, swept over concurrency |

## Serve

```bash
hf download Qwen/Qwen3.8-27B --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --local-dir /scratch/models/Qwen3.8-27B
python serve.py --model /scratch/models/Qwen3.8-27B --gpus 0,1,2,3,4,5,6,7 --port 24100
```

Tested on 8×H200 in the `radixark/miles` image's own environment (`/opt/sglang/bin/python`, no overlay): SGLang
`1.0.1.dev96+g3e3f514`, sglang-kernel 0.4.11, sglang-router 0.3.2. Each TP1 engine at `--mem-fraction-static 0.85`
holds about 580k KV tokens and at most 44 running requests (capped by the mamba state cache). A 1920×1080
screenshot costs about 2.1k prompt tokens, so OSWorld's Qwen agent at its 20-screenshot cap sends about 46k tokens,
well inside the 131072-token context.

- Tool calls use SGLang's `qwen3_coder` parser, which reads the `<function=...><parameter=...>` format of the
  Qwen3.8 chat template, and reasoning is split into `reasoning_content` by the `qwen3` parser.
- Nothing pins thinking on the server. The Qwen3.8 template defaults to thinking on; a request turns it off with
  `chat_template_kwargs: {"enable_thinking": false}` or `reasoning_effort: "none"`. SGLang ignores a top-level
  `enable_thinking` field.
- Sampling fields a request leaves unset come from the model's `generation_config.json`
  (`--sampling-defaults model`); for Qwen3.8-27B that is temperature 1.0, top_p 0.95, top_k 20.
- The router is `cache_aware` with balancing from a gap of one request. On SGLang 1.0.1 a multi-turn chat with
  images reuses no prefix across turns, so every CUA turn pays full prefill; text-only chats do reuse it.

## Pass thinking through an upstream agent

| Agent | Thinking off |
|---|---|
| Harbor `terminus-2` | `--ak 'llm_call_kwargs={"extra_body":{"chat_template_kwargs":{"enable_thinking":false}}}'` |
| OSWorld `QwenAgent` | sends `enable_thinking` only to DashScope URLs, so `run_multienv_qwen.py --enable_thinking` changes nothing here; `smoke_osworld_qwen.py` subclasses `_build_payload` to send `chat_template_kwargs` |

Terminal-Bench 2.0 with Harbor's `terminus-2` on AgentENV, tested with celve/harbor `harbor-miles-v0.28.0`
(`7e8a352f`, installed with its `e2b` extra) from a Linux host on the tailnet:

```bash
# E2B_API_KEY, E2B_API_URL and E2B_SANDBOX_URL point at AgentENV; SERVE_HOST is where serve.py runs.
export OPENAI_API_KEY=EMPTY
harbor run -y -d terminal-bench@2.0 -i fix-git -a terminus-2 -m openai/qwen3.8-27b \
  --ak "api_base=http://$SERVE_HOST:24100/v1" \
  --ak 'model_info={"max_input_tokens":131072,"max_output_tokens":32768,"input_cost_per_token":0,"output_cost_per_token":0}' \
  --ak 'llm_call_kwargs={"extra_body":{"chat_template_kwargs":{"enable_thinking":false}}}' \
  -e e2b -n 5 -o jobs --job-name tb2-off
```

## Convert and report

```bash
python results.py harbor jobs/tb2-off --benchmark terminal-bench --release 2.0 --mode terminal --thinking off > tb2-off.jsonl
python results.py osworld results/pyautogui/screenshot/qwen3.8-27b --benchmark osworld-verified --release 824274da \
  --mode gui --thinking off --model qwen3.8-27b --task-list evaluation_examples/test_nogdrive.json > osworld-off.jsonl
python results.py report tb2-off.jsonl osworld-off.jsonl
```

Each row holds the task id, benchmark, release, mode (the tools enabled), model, thinking, attempt, success, the
suite's native score, steps, tokens, wall time and a failure flag. A Harbor reward counts only when Harbor marks it
valid (`reward_valid`), as its own job stats do; an agent timeout or a context or output length error then flags a
scored attempt. An infra, setup or grader failure, or a task or trial with no output, is excluded from the scored
count and named in the report, and a Harbor job's declared `n_total_trials` stays the denominator. Only the final
attempt each harness keeps is read: retries OSWorld archives or Harbor retires are outside the table. OSWorld
results carry no token counts, and their wall time spans the first to the last action. A new suite adds a converter
that yields `Attempt`s.
