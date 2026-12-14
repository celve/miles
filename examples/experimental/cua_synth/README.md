# CUA task-and-verifier synthesis core

Substrate-neutral core for synthesizing computer-use tasks on existing frozen worlds: a generator proposes a task with an executable verifier, an oracle and negative probes; a 0/1/0 gate admits it only if the verifier scores 0 on the untouched start, 1 after the oracle, and 0 without success after every probe. Substrate adapters (Harbor worlds, desktop, browser-page) live under `adapters/`, generation strategies under `strategies/`.

## Pieces

| Module | What it holds |
| --- | --- |
| `record.py` | `TaskRecord` (versioned JSONL record), `Candidate` (the generator's JSON schema), `Script`, `Probe`, `Verdict`, `GateResult` |
| `substrate.py` | the `Substrate` protocol adapters implement, `World`, `WorldContext`, `ScriptResult`, `InfraError` |
| `gate.py` | `run_gate`: untouched → oracle → each probe → each near miss, every check from a fresh reset, stopping at the first failure |
| `fidelity.py` | the instruction-fidelity stages: near misses from a separate adversarial call, and the fidelity judge (below) |
| `regate.py` | re-gates existing records with the fidelity stages, each measured on its own; its model calls go to `<rows stem>.calls.jsonl` beside the rows |
| `splits.py` | train/held-out split by world family, written once per pool; `SplitFile.check` refuses a crossing record |
| `generator.py` | `ChatClient` for any OpenAI-compatible endpoint, candidate parsing, `CostLedger` |
| `strategy.py` | `Strategy` protocol and the built-in `zero_shot` strategy |
| `strategies/` | the generation strategies on existing worlds, below, and the `Trajectory` format with its converters |
| `fake.py` | in-memory key-value substrate whose scripts and verifiers are JSON data (no code runs), so live-model output is safe on it |
| `runner.py` | `run()` and the CLI |
| `runtime_catalog.py` | Tier-1 pools (ScaleCUA with ScienceBoard, HybridCUA, WebHarbor, MobileGym) and admitted records as 9-field RL runtime records (`template`, `instruction`, `reset`, `verify`, `split`, `family`, `tools`), with per-source JSONL, a skip log and a summary; a train task using a held-out app or site is left out |
| `mobilegym_prompts.py` | renders each MobileGym train task's prompt at its seed on the recipe's template (live), into `adapters/mobilegym_train_prompts.jsonl` for `runtime_catalog` |
| `adapters/browser_page*.py` | the browser-page (MobileGym) substrate, its catalog builder and its live checks |
| `adapters/harbor_worlds*.py` | the Harbor-worlds (WildAWM, WebHarbor) substrate, its world index, its tools (catalog, import, corrupt, gate, emit, replay) and the WebHarbor oracle and verifier kits |
| `adapters/desktop*.py` | the no-KVM desktop (ScaleCUA, HybridCUA) substrate, its in-guest replayer, OSWorld judge, Harbor emit, upstream loader and hand oracles |

## Adapters

### `browser_page`: MobileGym on the browser-page backend

`adapters/browser_page.py` runs each task in a `mobilegym` sandbox (`examples/experimental/browser_page/recipes/mobilegym/`) on AgentENV. A world is a MobileGym suite and its family is the suite. `world_context` reads the committed `adapters/browser_page_catalog.json`: each world's apps, their screens, their base-data state (real rows, first rows of each list), and the suite's templates with parameter schemas and MobileGym split. `world_context` cuts the sample state's lists and strings, and the screens' descriptions, a rung at a time until the world fits `CONTEXT_BYTES` of UTF-8 (a bound on its byte-level BPE tokens; about 37k Qwen3.8 tokens at most on this catalog), and refuses a world that does not fit (`ContextTooLarge`). `adapters/browser_page_tasks.jsonl` maps each MobileGym template id to its world. Rebuild both with `python -m examples.experimental.cua_synth.adapters.browser_page_catalog` after a template change. `adapters/browser_page_fields.json` lists every field each app's state has, read from its TypeScript store type by `node adapters/browser_page_fields.mjs <MobileGym checkout at the template's commit, after npm ci>`; it reaches the generator as `state_fields`, one compact type per app with drafts left out, and a record whose patches, assertions, oracle or probes name a field outside it, or whose assertion reads a draft the UI types into, is rejected (`adapters/browser_page_fields.py`).

- `reset`: a MobileGym template with pinned `params`, or the `apps` of a new task, plus start-data `patches` (`BrowserPageReset`).
- Verifiers are data judged in the sandbox by MobileGym's own code: `mobilegym-judge` (the template's check under given params) or `mobilegym-assert` (OpenMobile-2-style state assertions plus declared expected changes; any other change is a side effect).
- Oracles and probes are `mobilegym-patch` (state patches and a final answer) or `mobilegym-js` (a function run in the sandbox page, never in the runner).
- `verify` reads MobileGym's reward as success only: 1 when every check passes with no side effect and the agent completes, else 0. The partial-progress reward stays the training reward and is in the verdict's details.
- A record is bound to its world: a template the generator sees there, or a new task over the world's apps. Its start patches, assertions and expected changes may name only the task's apps and device-level OS fields, and its assertions observe only those, with the foreground route only while it is in one of them (`mobilegym_synth.check_scope`, `scoped_roots`); `to_native` refuses any other record.
- A record the recipe refuses as `InvalidRecord` (bad template, params, verifier, or a start patch the page throws on) is a candidate fault: `verifier_error:untouched` with a `reset:` detail. Every other page-server failure, sandbox and transport fault is `InfraError`.
- `to_native` is a record of the recipe's task JSONL, and `mobilegym_agent.write_data(tasks=admitted.jsonl)` turns the runner's output into prompt data.

`adapters/browser_page_live.py` lifts existing MobileGym tasks into records, gates them and corrupted-verifier copies, emits the admitted ones with the runner's `emit`, and replays that file's prompt data through `mobilegym_agent.run`.

### Harbor worlds (`adapters/harbor_worlds*.py`)

WildAWM persona-day worlds (`wildawm.<persona>-d<day>`, family = persona) and WebHarbor site mirrors (`webharbor.<site>`, family = site), run through Harbor on any sandbox backend (AgentENV by default). Every gate check is one Harbor trial with Harbor's oracle agent: `solution/` holds the check's script, `tests/` the record's verifier, which Harbor uploads only after the script has run. Each world's context lists its apps (every MCP app, `web:<site>` and `files` in a WildAWM world), SQLite schemas with sample records, workspace files and upstream instructions, and its `script_api` gives the script languages: `wildawm-check`/`wildawm-golden` on WildAWM's verification SDK, `webharbor-verify`/`webharbor-oracle` on the kits in `adapters/harbor_worlds_kit/`. WebHarbor tasks whose verifier calls an LLM are left out.

```bash
# task dirs prepared by examples/experimental/harbor/prepare_web_tasks.py, all in one dir
python -m examples.experimental.cua_synth.adapters.harbor_worlds_index --tasks-dir /data/harbor_tasks \
    --webharbor-seeds /data/webharbor_seeds --contract wa/tools/contracts/completion_contract.md --out worlds.json
python -m examples.experimental.cua_synth.runner --substrate harbor_worlds \
    --substrate-kwargs '{"index": "worlds.json", "tasks_dir": "/data/harbor_tasks"}' ...
```

`harbor_worlds_tools.py` holds the rest: the strategies' train-task `catalog`, upstream tasks as records (`import`), corrupted-verifier copies (`corrupt`), a parallel `gate`, native `emit` to a `HARBOR_TASKS_DIR`, and `replay` through the Harbor example's agent function with the oracle agent; its docstring has the commands.

### `desktop`: ScaleCUA and HybridCUA on the no-KVM desktop templates

`adapters/desktop.py` runs each task in a fresh AgentENV sandbox from `scalecua-desktop-home-d6345b87a8` (ScaleCUA's OSWorld tasks, with SCALE-CUA's guest server) or `cuagym-desktop` (HybridCUA-8K bundles). A world is a source and an app domain (`scalecua-chrome`, `hybridcua-libreoffice_calc`, ...) and its family is the app, shared by both templates. Build it with `--substrate desktop --substrate-kwargs '{"scalecua_dir": <SCALE-CUA checkout>, "scalecua_data": <HF extreme1228/ScaleCUA>, "hybridcua_bundles": <extracted rlvr bundles>}'`; `world_context` then carries every app as a `<package>:<Name>` id, up to 20 real upstream tasks per world with their home files, and the script API with the evaluator vocabulary. `python -m examples.experimental.cua_synth.adapters.desktop_upstream catalog --split-file ...` writes the train-task catalog.

- `reset`: OSWorld setup steps plus bundle files, replayed in the guest by `desktop_guest/replay.py` (through the guest server on ScaleCUA, directly on cuagym-desktop); a failed step is `InfraError`. Each verdict's details carry the reset log with every download's sha256.
- Oracles and probes are `bash` or `python`, run in the guest as `user`.
- Verifiers: `python-reward` runs in the guest after the agent and prints `REWARD: x`; a nonzero exit is a verifier error. `osworld-evaluator` (ScaleCUA worlds) is judged host-side by SCALE-CUA's desktop_env through the sandbox bridge (`adapters/desktop_osworld.py`). Upstream evaluators run with ScaleCUA's VeriGen judges; a generated one is held to `VOCABULARY` (guest-reading getters, file metrics only over judge-cache paths) and bound to desktop_env's own functions. A generated verifier reads the guest without acting on it: its reward script, and each of its `vm_command_line` commands, runs under `desktop_guest/guard.sh` as `nobody` on host `cua-judge`, with no display, session bus, network or sight of guest processes, every mount read-only and only a throwaway /tmp writable. So it cannot save for the agent, and an expected value taken from its own identity fails the oracle check.
- Settings: around the oracle the substrate snapshots VLC's `vlcrc` and GIMP's `gimprc`. An oracle that adds or changes a key the installed app does not define (`vlc -H --advanced`, `gimp-console-2.10 --dump-gimprc`), writes a colon-prefixed `vlcrc` pseudo-key (`:sub-language=fr`, which VLC never reads), or sets a GIMP icon theme or theme with no folder (hicolor excluded), fails as `oracle_error` (`desktop_guest/settings.py`).
- A guest unreachable while judging, or any guest request that got no complete response, is `InfraError`; a malformed evaluator or any other evaluator exception is `Verdict.error`.
- `to_native` is a Harbor task dir for `harbor_agent_function.run`: the record's template as `prebuilt_template_id`, the replayer as the environment healthcheck, `solution/solve.sh`, `tests/`, and `agent_env` for computer-1 on the template's own desktop. An `osworld-evaluator` task needs `HARBOR_VERIFIER_IMPORT_PATH=examples.experimental.cua_synth.adapters.desktop_harbor:DesktopVerifier`.

`adapters/desktop_upstream.py` lifts upstream tasks with the hand oracles in `adapters/desktop_oracles.py` into records, gates them and their corrupted-verifier copies (`gate`), and replays admitted records through `harbor_agent_function.run` (`replay`).

## Strategies

| `--strategy` | `--strategy-kwargs` | What it asks for |
| --- | --- | --- |
| `zero_shot` | none | a new task unlike the world's examples |
| `parameter_variation` | `{"parents": [admitted.jsonl, ...]}` | an admitted train parent rebound to another real record: structurally through the substrate's `slots`/`fill` where it has them (`provenance.binding = "structural"`, plus the parent's oracle as a `wrong_entity` probe), otherwise model-written from the shown parent (`"model"`, screened against being identical to the parent) |
| `failure_driven` | `{"trajectories": [t.jsonl, ...], "catalog": tasks.jsonl, "modes": ["intermediate", "compose"]}` (only trajectories on tasks the adapter's train-task map lists, in their world) | from a learner failure, the goal it reached: before its first deviation from a success on the same world and task (step traces), or the sub-goals its end state met, bookkeeping checks such as `submitted` aside (outcome checks); from two successes in one world, one harder task needing both |
| `two_app_handoff` | `{"parents": [admitted.jsonl, ...]}` (optional) | a value read in app A decides the write in app B: structurally where a parent writes a value in one app, the substrate has `slots`/`fill`, and the context's `app_paths` says where app A's state is (the value slot filled from a record there; `wrong_value_from_a` is the same fill with a sibling's value), otherwise model-written per ordered app pair, screened for naming two apps and carrying a `wrong_value` probe |

The runner hands every strategy only train-split worlds and refuses a request for any other world before generating; the strategies filter their inputs (parents, trajectories) to those worlds, parents must be admitted records, and trajectories come only from tasks in the adapter's train-task map. A request may carry a `candidate` the strategy built itself, which the runner gates without a generator (the CLI needs `--base-url`/`--model` only when a request asks a model). A strategy's optional `screen(request, candidate) -> cause | None` rejects a candidate as `screen_<cause>` before the gate. The gate is the correctness check for every record, and `provenance.binding` records how a variant was made, so the D5 audit can stratify by it.

A substrate's `slots` offers entity and value slots only where it can rebind the instruction exactly, never by guessing which words name a token: the fake offers them only for an instruction rendered by its `instruction_for(ops)` template (each path written as a JSON array, so a key holding `/` stays distinct), which `fill` re-renders from the filled ops, so a free-text parent gets the model path.

Trajectories are converted from rollout records first, with a catalog (`{task_id, world_id, instruction?, app?}` JSONL from the substrate's adapter) mapping task ids to that adapter's world ids:

```bash
python -m examples.experimental.cua_synth.strategies.trajectory --format mobilegym-eval \
  --catalog catalog.jsonl --out trajectories.jsonl train-i29.jsonl
```

`mobilegym-eval` reads MobileGym `evaluate.py` result rows (ordered `goal_checks`); `harbor-trials` reads Harbor `result.json` files or a JSONL of trial rows with `rewards`. `--catalog` is required: rows whose task id it lacks are dropped and counted as `uncatalogued`, which keeps benchmark held-out tasks out.

## Fidelity stages

Two optional stages check that the verifier measures what the instruction asks, both on the generator's endpoint and model (`--fidelity-temperature`, default 0.6) and billed to its ledger:

- Near misses (on whenever a model is set; `--no-near-misses` for an ablation): once the base gate (untouched, oracle, probes) admits a candidate, a separate call that sees the world, instruction, reset, oracle and the candidate's `requirements`, never the verifier or probes, lists the instruction's requirements, each with an `id` (`A<n>` for the author's n-th listed requirement, which it must return, `R<n>` for its own) and the instruction's words stating it (`quote`). It writes near misses: for each requirement an end state that meets every other one and breaks it (kind `requirement`), plus `edit_not_create`, `other_entity`, `contains_expected` and `forbidden_format` where they apply, each naming the one `requirement_id` it breaks. An author id comes back with the author's text unchanged and either a quote from the instruction or `not_stated: true`, which sets it aside on the record (`near_miss_coverage` details); the adversary's own requirement whose quote is not in the instruction is dropped with its near misses. A reply that repeats an id, drops or rewrites an author id, quotes words not in the instruction for one, gives `not_stated` together with a quote or on an id it added, or leaves a requirement without its own near miss is retried. A requirement nobody lists, or one whose text misreads its quote, cannot be caught this way. The near misses land on `record.near_misses` and run as `near_miss:<name>` checks that must score exactly 0. A near miss whose script fails, or on which the verifier errors, never rejects but is no evidence either: admission needs every requirement to have its own near miss that ran and scored 0 (the `near_miss_coverage` check), and a record without that is aborted as `inconclusive:near_miss_coverage`.
- `--fidelity-judge`: after an admission, a call that reads the world, instruction, reset, verifier, oracle and probes answers `exact_completion_passes`, `wrong_completion_fails` and `oracle_fair`; any false rejects. On the D5 audit's 60 tasks it rejected too many tasks the audit agreed with on desktop and Harbor to be on by default.

Every strategy's prompt carries `strategy.FIDELITY_RULES` (list and check every stated requirement, scope to the acting user, compare exactly what is said to be exact, check that a new item is new, read a handed-off value from app A). Harbor's script API adds, for each WildAWM world, the sites the persona has its own account on and the user-owned tables of the sites it has none on, and asks every Harbor verifier to check that nothing else changed.

## Gate outcomes

- `admitted`: every check passed; the record gets `native = substrate.to_native(record)` and goes to `admitted.jsonl`.
- `rejected`, with `gate.reason`: `screen_<cause>` (the strategy's screen, before any check), `no_probes`, `untouched_not_zero`, `oracle_not_one`, `candidate_error:<check>: ...` (the substrate raised `CandidateError`: the record's own reset or verifier cannot be set up or run, rejected on the first attempt), `probe_not_zero:<probe>` (a probe state scored nonzero or succeeded), `near_miss_not_zero:<name>: <requirement>`, `fidelity:<questions answered false>: <reason>`, `oracle_error`, `probe_error:<probe>`, `verifier_error:<check>`.
- `aborted`, with `gate.reason = infra:<check>:...` (the substrate raised anything but `CandidateError` on every attempt), `infra:to_native:...` (native conversion failed), `infra:near_miss_writer:...` / `infra:fidelity_judge:...` (a fidelity call failed `--attempts` times), or `inconclusive:near_miss_coverage:...` (a stated requirement had no near miss that ran). None of these is a reject.

## Run

```bash
python -m examples.experimental.cua_synth.runner --substrate fake --strategy zero_shot --count 20 \
  --out /tmp/cua_synth/run1 --split-file /tmp/cua_synth/fake_splits.json \
  --base-url http://localhost:30000/v1 --model Qwen/Qwen3-32B
```

The key comes from `$CUA_SYNTH_API_KEY` (or `--api-key-env`); `--price MODEL=IN,OUT` sets USD per million tokens for a paid model, and `--gpus MODEL=N` books a self-hosted model in engine-busy GPU-hours: the time any of its calls is in flight times N, shared equally among the calls in flight at each moment. A model with neither is listed in `unbooked_models`, its `gpu_hours` null rather than $0. Every attempt counts in `calls`; a failed one is booked only if its body reports token usage, and one that may have reached the engine (a timeout, a dropped connection, a gateway's error) is counted in `unknown_usage`. A ledger is one engine pool, so generators sharing an engine share a ledger, as the CLI's do; the summary books every generator the run was given, summing GPU-hours across distinct ledgers (two ledgers for one engine double-count their overlap). The run writes `admitted.jsonl`, `rejected.jsonl`, `aborted.jsonl`, `invalid.jsonl` (replies that failed the candidate schema; a reply that echoes the schema and then writes the candidate's members without opening an object is read as that object), `generator_error.jsonl` (generator calls that raised, with the cause), `calls.jsonl` (every model call, fidelity calls included, whether `run()` is called from the CLI or from Python: its full messages, the reply's content, the whole HTTP body and status, tokens, wall time, stage and error, as `calls.ModelCall`; a record's `provenance.call_id` names its generating call) and `summary.json` (yield, rejection causes, cost and GPU-hours per admitted task).

`--concurrency N` (default 1, which runs everything on the caller's thread) generates and gates up to N candidates at once on worker threads, each gate on its own substrate session. With N > 1 the adapter, the generator client and a strategy's `screen` are called from several threads at once and must tolerate it. Records land in the output files, flushed one by one, in the order their work completes; all bookkeeping stays on one thread. Every completed rejection or abort is logged; only an admission whose id was already admitted counts as `duplicate`, and a candidate is not gated at all if its id was admitted before it started. If the run fails part-way (a split refusal, a strategy error), the work already submitted is still recorded and `summary.json` is written with an `error` field (the first failure, which is the one raised) and, if recording the submitted work also failed, a `drain_error`. The runner deep-copies each request as it is yielded, so a strategy may reuse and mutate a request object after yielding it.

## Tests

```bash
pytest tests/fast/examples/experimental/cua_synth
```
