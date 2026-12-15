# Baseline evals through upstream harnesses

Tools for scoring a base model, such as Qwen3.8-27B, on CUA and terminal benchmarks with each benchmark's own
harness and reference agent. Miles adds no agent here: it serves the model behind an OpenAI-compatible endpoint
that the upstream agent calls, and turns the harness's result files into one table.

| File | What it does |
|---|---|
| `serve.py` | One TP1 SGLang engine per GPU behind sgl-router, at `http://<host>:<port>/v1` |
| `results.py` | The per-attempt row, converters for Harbor jobs and OSWorld result directories, and the report |
| `smoke_osworld_qwen.py` | Replays recorded OSWorld screenshots through OSWorld's `mm_agents.qwen.QwenAgent` and checks its parser |
| `bench_throughput.py` | Seconds and output tokens per turn for growing multi-image chats, swept over concurrency |

## Serve

```bash
hf download Qwen/Qwen3.8-27B --local-dir /scratch/models/Qwen3.8-27B
python serve.py --model /scratch/models/Qwen3.8-27B --gpus 0,1,2,3,4,5,6,7 --port 24100
```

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
| OSWorld `QwenAgent` | sends `enable_thinking` only to DashScope URLs; `smoke_osworld_qwen.py` subclasses `_build_payload` to send `chat_template_kwargs` |

Terminal-Bench 2.0 with Harbor's `terminus-2` on AgentENV (from a Linux host on the tailnet; `E2B_API_KEY`,
`E2B_API_URL` and `E2B_SANDBOX_URL` set):

```bash
harbor run -y -d terminal-bench@2.0 -i fix-git -a terminus-2 -m openai/qwen3.8-27b \
  --ak api_base=http://<host>:24100/v1 \
  --ak 'model_info={"max_input_tokens":131072,"max_output_tokens":32768,"input_cost_per_token":0,"output_cost_per_token":0}' \
  --ak 'llm_call_kwargs={"extra_body":{"chat_template_kwargs":{"enable_thinking":false}}}' \
  -e e2b -n 5 -o jobs --job-name tb2-off
```

## Convert and report

```bash
python results.py harbor jobs/tb2-off --benchmark terminal-bench --release 2.0 --mode terminal --thinking off > tb2-off.jsonl
python results.py osworld results/pyautogui/screenshot/qwen3.8-27b --benchmark osworld-verified --release <osworld commit> \
  --mode gui --thinking off --model qwen3.8-27b --task-list evaluation_examples/test_nogdrive.json > osworld-off.jsonl
python results.py report tb2-off.jsonl osworld-off.jsonl
```

Each row holds the task id, benchmark, release, mode (the tools enabled), model, thinking, attempt, success, the
suite's native score, steps, tokens, wall time and a failure flag. An agent timeout or a model length or format
error is scored as a failure; an infra, setup or grader failure, or a task with no output, is excluded from the
scored count and named in the report. A new suite adds a converter that yields `Attempt`s.
