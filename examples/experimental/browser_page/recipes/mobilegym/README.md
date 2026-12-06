# MobileGym on the browser-page backend

[MobileGym](https://github.com/Purewhiter/mobilegym) served inside a browser-page sandbox, with an adapter whose task reset and reward are MobileGym's own code: rewards through this backend are the ones MobileGym's RL cookbook computes. MobileGym's app data is CC BY-NC 4.0: research runs only.

| Path | What it is |
|---|---|
| `mobilegym_template.py` | derives the `mobilegym-<digest>` template from the browser-page template |
| `mobilegym_adapter.py` | the adapter: `reset_task` and `reward`, and `DEVICE`, the `/reset` fields of MobileGym's phone |
| `nginx.conf` | the app's site: `dist/` on port 80, the data archive under `/cdn/` |
| `tasks/{train,test}.jsonl` | the 160 train and 256 test task records |
| `c4/` | the C4 comparison against MobileGym's own runner, and its table, `c4/results.md` |

Tests: `tests/fast/examples/experimental/browser_page/recipes/mobilegym/`.

## Build the template

With the SDK pointed at AgentENV as [the base template](../../README.md#build-the-template) says:

```bash
python examples/experimental/browser_page/recipes/mobilegym/mobilegym_template.py   # prints the alias, mobilegym-<digest>
```

On top of the browser-page image it installs MobileGym at commit `5fbd3f34be`, built with `npm run build`, its 1.9 GB data archive (`data-v0.1.0`, checked by sha256), bench_env's Python requirements, the nginx site and the adapter, in a 2 CPU / 4 GiB template. The build takes about five minutes on the cluster. MobileGym's API gateway, which proxies app requests to the live internet, is left out: `/api/gw/` answers 502.

## Episode

1. `POST /reset` with `{"url": "http://localhost/", **mobilegym_adapter.DEVICE}`: 360x800 CSS pixels at DPR 3 with touch and a mobile user agent, as MobileGym's `MobileGymEnv` sets up its browser context.
2. `POST /task/reset` with `{"task": <record>}`. The adapter runs bench_env's `Controller.setup`: it clears and reloads the simulator, opens the task's apps, prepares and samples the task from its seed, and in grounded mode puts the question in the answer sheet app. It answers `{"task_id", "instruction", "max_steps", "apps", "params"}`; `instruction` is what the agent is told (with the answer-sheet sentence MobileGym appends) and `max_steps` the cookbook's step limit.
3. Screenshots and actions through the page server.
4. `POST /task/reward` with `{"task": {<record>, "episode": {"stop_reason": ..., "steps": n, "answer": text | null}}}`, on the page the task was reset on. It answers `{"reward", "is_correct", "signals", "goal_checks", "unexpected_changes", "error"}`.

The episode fields are what only the agent loop knows, named as bench_env's `Controller.run` names them:

| `stop_reason` | when |
|---|---|
| `COMPLETE` | the agent declared the task done |
| `ABORT` | the agent gave up |
| `FORMAT_ERROR` | the agent's output was not a valid action |
| `MAX_STEPS` | the step limit ran out |
| `REPETITIVE_LOOP` | the same action 8 times running |

`steps` counts the agent's actions, the terminal one included, and `answer` is the text of its last ANSWER action, if any. bench_env's `ERROR` (the model or browser failed) is not a reward: abort the episode as an infrastructure failure instead.

The reward is the cookbook's `mobilegym_evaluator`: the progress over the task's goal checks, times 0.8 when the goal was reached with side effects, 0.5 when it was reached but the agent never declared completion, and 0.8 when the agent declared completion without reaching it. The evaluator also means to halve the reward of an agent that aborts after reaching the goal, but it compares `str(stop_reason)` with `"ABORT"`, and bench_env's stop reason there is an `ActionType` member, whose `str()` on Python 3.11 and later is `"ActionType.ABORT"`: in MobileGym's own runner that penalty never applies, and the adapter keeps its reward. A judge that crashes scores 0 with `error` set, as the cookbook does. A reward request whose record or episode is malformed, or that comes without a reset of that task on the same page, answers 500 `adapter_error`.

## Task records

One JSON object per line, as the cookbook's `load_mobilegym_tasks(task_split=...)` returns them (seed 42, one instance per task):

```json
{"task_id": "alipay.AnalyzeSpending", "task_seed": 2933093417, "suite": "alipay", "task_name": "AnalyzeSpending", "data_source": "alipay", "difficulty": "L3", "apps": ["alipay"]}
```

`task_id` and `task_seed` select the task and its parameters; the rest is for grouping and reporting. The instruction is not in the record: MobileGym samples a task's parameters from the simulator's state, so it exists only after `/task/reset`. To regenerate the records from a MobileGym checkout at the pinned commit:

```bash
MOBILEGYM_ROOT=<mobilegym> PYTHONPATH=examples/experimental/browser_page/recipes/mobilegym python -c '
import json, mobilegym_adapter
flow, _ = mobilegym_adapter._mobilegym()
for split in ("train", "test"):
    with open(f"examples/experimental/browser_page/recipes/mobilegym/tasks/{split}.jsonl", "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in flow.load_mobilegym_tasks(task_split=split))'
```

## C4: the backend's reward is MobileGym's

```bash
python examples/experimental/browser_page/recipes/mobilegym/c4/compare.py --sandboxes 4   # exit 0 = pass
```

In each case one sandbox runs MobileGym's own `BaseRunner.run_episode` on its own Chromium with a scripted agent that writes a state (the oracle answer sheet or criteria targets, a partial or wrong one, nothing, or the goal plus a side effect) and ends with COMPLETE, ABORT, a repeated WAIT or the step limit. The same task, seed and state writes then go through the page server and this adapter, and both rewards and every reward signal must be equal. `c4/results.md` holds the table.
