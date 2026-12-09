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
| `strategies/` | the generation strategies on existing worlds, below, and the `Trajectory` format with its converters |
| `fake.py` | in-memory key-value substrate whose scripts and verifiers are JSON data (no code runs), so live-model output is safe on it |
| `runner.py` | `run()` and the CLI |

## Strategies

| `--strategy` | `--strategy-kwargs` | What it asks for |
| --- | --- | --- |
| `zero_shot` | none | a new task unlike the world's examples |
| `parameter_variation` | `{"parents": [admitted.jsonl, ...], "use_examples": true}` | a parent task rebound to another real record in the world's state (an entity sibling the parent does not name); records keep `parent_task` and report under their own strategy name |
| `failure_driven` | `{"trajectories": [t.jsonl, ...], "modes": ["intermediate", "compose"]}` | from a learner failure, its reached intermediate goal before the first deviation; from two successes in one world, one harder task needing both |
| `two_app_handoff` | none | a value read in app A decides the write in app B, for each ordered app pair a world's context lists |

The three strategies set `train_only`, so the runner hands them only train-split worlds and refuses any request for another world before generating; their inputs (parents, trajectories) are filtered to those worlds, so held-out tasks never reach a prompt. Each has a `screen` the runner applies before the gate, rejecting as `screen_<cause>`: a variant identical to its parent or without a `wrong_entity` probe, a composed task without a `partial` probe, and a handoff without the `wrong_value_from_a` (wrong_value) and `a_source_changed` (unrelated_write) probes that make a write-only or value-blind verifier fail the gate.

Trajectories are converted from rollout records first, with a catalog (`{task_id, world_id, instruction?, app?}` JSONL from the substrate's adapter) mapping task ids to that adapter's world ids:

```bash
python -m examples.experimental.cua_synth.strategies.trajectory --format mobilegym-eval \
  --catalog catalog.jsonl --out trajectories.jsonl train-i29.jsonl
```

`mobilegym-eval` reads MobileGym `evaluate.py` result rows (ordered `goal_checks`); `harbor-trials` reads Harbor `result.json` files or a JSONL of trial rows with `rewards`. Without a catalog the world defaults to the MobileGym suite or the Harbor task name.

## Gate outcomes

- `admitted`: every check passed; the record gets `native = substrate.to_native(record)` and goes to `admitted.jsonl`.
- `rejected`, with `gate.reason`: `screen_<cause>` (the strategy's screen, before any check), `no_probes`, `untouched_not_zero`, `oracle_not_one`, `probe_not_zero:<probe>` (a probe state scored above 0 or succeeded), `oracle_error`, `probe_error:<probe>`, `verifier_error:<check>`.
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
