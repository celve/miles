# CUA task-and-verifier synthesis core

Substrate-neutral core for synthesizing computer-use tasks on existing frozen worlds: a generator proposes a task with an executable verifier, an oracle and negative probes; a 0/1/0 gate admits it only if the verifier scores 0 on the untouched start, 1 after the oracle, and 0 without success after every probe. Substrate adapters (Harbor worlds, desktop, browser-page) live under `adapters/`, generation strategies under `strategies/`.

## Pieces

| Module | What it holds |
| --- | --- |
| `record.py` | `TaskRecord` (versioned JSONL record), `Candidate` (the generator's JSON schema), `Script`, `Probe`, `Verdict`, `GateResult` |
| `substrate.py` | the `Substrate` protocol adapters implement, `World`, `WorldContext`, `ScriptResult`, `InfraError` |
| `gate.py` | `run_gate`: untouched → oracle → each probe, every check from a fresh reset, stopping at the first failure |
| `splits.py` | train/held-out split by world family, written once per pool; `SplitFile.check` refuses a crossing record |
| `generator.py` | `ChatClient` for any OpenAI-compatible endpoint, candidate parsing, `CostLedger` |
| `strategy.py` | `Strategy` protocol and the built-in `zero_shot` strategy |
| `fake.py` | in-memory key-value substrate whose scripts and verifiers are JSON data (no code runs), so live-model output is safe on it |
| `runner.py` | `run()` and the CLI |
| `adapters/browser_page*.py` | the browser-page (MobileGym) substrate, its catalog builder and its live checks |

## Adapters

### `browser_page`: MobileGym on the browser-page backend

`adapters/browser_page.py` runs each task in a `mobilegym` sandbox (`examples/experimental/browser_page/recipes/mobilegym/`) on AgentENV. A world is a MobileGym suite and its family is the suite. `world_context` reads the committed `adapters/browser_page_catalog.json`: each world's apps, their screens, their base-data state (real rows, first rows of each list), and the suite's templates with parameter schemas and MobileGym split. `adapters/browser_page_tasks.jsonl` maps each MobileGym template id to its world. Rebuild both with `python -m examples.experimental.cua_synth.adapters.browser_page_catalog` after a template change.

- `reset`: a MobileGym template with pinned `params`, or the `apps` of a new task, plus start-data `patches` (`BrowserPageReset`).
- Verifiers are data judged in the sandbox by MobileGym's own code: `mobilegym-judge` (the template's check under given params) or `mobilegym-assert` (OpenMobile-2-style state assertions plus declared expected changes; any other change is a side effect).
- Oracles and probes are `mobilegym-patch` (state patches and a final answer) or `mobilegym-js` (a function run in the sandbox page, never in the runner).
- `verify` reads MobileGym's reward as success only: 1 when every check passes with no side effect and the agent completes, else 0. The partial-progress reward stays the training reward and is in the verdict's details.
- A record the recipe cannot set up (bad template, params or patches) is a candidate fault: `verifier_error:untouched` with a `reset:` detail. Sandbox and transport faults are `InfraError`.
- `to_native` is a record of the recipe's task JSONL, so `mobilegym_agent.dataset_row` loads it.

`adapters/browser_page_live.py` lifts existing MobileGym tasks into records, gates them and corrupted-verifier copies, and replays admitted ones through the MobileGym agent function's episode loop.

## Gate outcomes

- `admitted`: every check passed; the record gets `native = substrate.to_native(record)` and goes to `admitted.jsonl`.
- `rejected`, with `gate.reason`: `no_probes`, `untouched_not_zero`, `oracle_not_one`, `probe_not_zero:<probe>` (a probe state scored above 0 or succeeded), `oracle_error`, `probe_error:<probe>`, `verifier_error:<check>`.
- `aborted`, with `gate.reason = infra:<check>:...` (the substrate raised on every attempt) or `infra:to_native:...` (native conversion failed). Infra failures are never rejects.

## Run

```bash
python -m examples.experimental.cua_synth.runner --substrate fake --strategy zero_shot --count 20 \
  --out /tmp/cua_synth/run1 --split-file /tmp/cua_synth/fake_splits.json \
  --base-url http://localhost:30000/v1 --model Qwen/Qwen3-32B
```

The key comes from `$CUA_SYNTH_API_KEY` (or `--api-key-env`); `--price MODEL=IN,OUT` sets USD per million tokens for a paid model, and unpriced models count $0 with tokens still recorded. The run writes `admitted.jsonl`, `rejected.jsonl`, `aborted.jsonl`, `invalid.jsonl` (replies that failed the candidate schema) and `summary.json` (yield, rejection causes, cost per admitted task).

## Tests

```bash
pytest tests/fast/examples/experimental/cua_synth
```
