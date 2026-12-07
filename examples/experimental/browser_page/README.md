# Browser-page sandbox: headless Chromium on AgentENV

The sandbox every browser-page CUA recipe drives: an [AgentENV](../agentenv/README.md) template (no KVM) that runs headless Chromium under Playwright, and a small HTTP page server inside it. A recipe's episode loop resets a page, takes screenshots, sends actions and reads page state over HTTP; a recipe's own task reset and reward run inside the sandbox through an adapter it adds in a derived template.

| Path | What it is |
|---|---|
| `server/page_server.py` | the page server (aiohttp + Playwright), one browser context per sandbox |
| `server/protocol.py` | the request contract and error kinds below, with no Playwright import |
| `server/actions.py` | the action vocabulary over a Playwright page |
| `template/Dockerfile` | the image: Python 3.12, Playwright's Chromium, Node 22, nginx, Noto CJK and colour-emoji fonts |
| `template/build_template.py` | builds the template on AgentENV and derives recipe templates |
| `fixtures/` | CJK, counter and touch pages, a glyph check, and `counter_adapter.py`, a minimal adapter |
| `smoke_agentenv.py` | the AgentENV smoke: template, screenshot size, CJK glyphs, state, reset, latencies, memory |
| `page_client.py` | the Miles-side client of the HTTP contract, sorting failures into `PageError` and `InfraAbort` |
| `sandbox.py` | where an episode's server runs: an AgentENV sandbox, or a local process |
| `episode.py` | the generic episode loop and the recipe interface |
| `fixtures/counter_recipe.py` | a model-free recipe on the counter fixture, for the tests and the C3 run |
| `recipes/mobilegym/` | MobileGym: its template, adapter, agent function, launcher and evaluation |
| `scripted_episode.py` | C3: scripted episodes through the agent function on AgentENV |

Tests: `tests/fast/examples/experimental/browser_page/`. `test_protocol.py` needs nothing beyond Miles; `test_page_server.py` and `test_episode_local.py` run the server against a local Chromium and skip without one (`pip install playwright && playwright install chromium-headless-shell`); `test_episode.py` drives the loop against a fake page server, session and e2b SDK.

## Build the template

Point the E2B SDK at AgentENV as the [sandbox-service setup](../agentenv/README.md#2-point-the-e2b-sdk-at-it) says, then:

```bash
pip install 'e2b>=2.12'   # on macOS: 'e2b==2.30.*' (below)
python examples/experimental/browser_page/template/build_template.py   # prints the alias, browser-page-<digest>
python examples/experimental/browser_page/smoke_agentenv.py             # C1 smoke; exit 0 = pass
```

The alias carries a digest of the Dockerfile, the server source, the start command and the build resources, so an edit builds a new template and an unchanged tree reuses the built one. The build runs on the cluster; AgentENV builds cannot `COPY`, so the server source goes in through a `RUN` layer. The template's start command starts nginx and the page server on port 8000, and the snapshot keeps them running: a sandbox created from it answers `/health` without launching a browser. The server's URL is the sandbox's gateway host for port 8000, `http://{sandbox.get_host(8000)}` on AgentENV, and every request through that gateway carries the header `e2b-traffic-access-token: {sandbox.traffic_access_token}`; without it the gateway answers 401.

On macOS, e2b releases from 2.40 resolve names with their own DNS client, which cannot see the tailnet's MagicDNS names; 2.39 already fails the same way, so pin `e2b==2.30.*` there, or run from a Linux host on the tailnet.

## HTTP contract

Bodies are JSON. Coordinates are CSS pixels; screenshots are device pixels, so a 360x800 viewport at `device_scale_factor` 3 screenshots at 1080x2400. Requests are served one at a time.

### `GET /health`

`200 {"status": "ok", "browser_version": "...", "adapter": "<module>" | null, "page": {"url": "..."} | null}`. `page` is null until the first reset. A disconnected browser answers 503 `browser_error`.

### `POST /reset`

Closes the current browser context and opens a fresh one, so cookies, storage and page state start empty, then loads `url`.

| Field | Default | |
|---|---|---|
| `url` | required | |
| `viewport` | `{"width": 1280, "height": 720}` | CSS pixels |
| `device_scale_factor` | 1 | |
| `is_mobile`, `has_touch` | false | `has_touch` turns on touch events and the touch gestures below |
| `locale` | `"en-US"` | |
| `timezone_id` | `"UTC"` | |
| `user_agent` | Chromium's | |
| `init_scripts` | `[]` | JavaScript sources run before each document's own scripts |
| `wait_until` | `"load"` | `load`, `domcontentloaded`, `networkidle` or `commit` |
| `timeout_ms` | 30000 | also bounds `navigate` and `back` until the next reset |

`200 {"url": "...", "title": "..."}`. An unknown field is a 400 `bad_request`. A reset that fails, such as a navigation error or a timezone Chromium rejects, closes the context it opened and leaves no page: later requests answer 409 `not_ready` until a reset succeeds.

### `GET /screenshot`

`200`, `image/png`: the viewport at device pixels.

### `POST /action`

`{"type": "<type>", ...fields}`, answered `200 {"url": "...", "title": "..."}` once the input has been dispatched; the server does not wait for the page to settle afterwards, which is what `wait` is for.

| `type` | Fields | |
|---|---|---|
| `click` | `x`, `y`, `button` (`left`) | mouse |
| `double_click` | `x`, `y` | mouse |
| `tap` | `x`, `y` | touch; needs `has_touch` |
| `long_press` | `x`, `y`, `duration_ms` (800) | touch with `has_touch`, else mouse down and up |
| `type` | `text` | inserts text into the focused element, CJK included |
| `key` | `key` | a Playwright key name or chord: `Enter`, `Backspace`, `Control+A` |
| `scroll` | `x`, `y`, `dx` (0), `dy` (0) | mouse wheel at `(x, y)` |
| `swipe` | `x1`, `y1`, `x2`, `y2`, `duration_ms` (300) | touch with `has_touch`, else a mouse drag |
| `navigate` | `url` | |
| `back` | | history back; a no-op when there is none |
| `wait` | `ms` | at most 60000 |

### `POST /evaluate`

`{"expression": "...", "arg": <JSON>, "timeout_ms": 30000}` runs JavaScript in the page and answers `200 {"result": <JSON>}`. An expression that evaluates to a function is called with `arg`; a promise is awaited. Use it for state reads such as `window.__ENV__.getState()` and for in-page tool calls such as OpenMobile-2's `window.__MOBILE_GYM_TOOLS__`. A result with no JSON form (`NaN`, an infinity, a cycle, a `Date`) is a 422 `page_error`; a function or `undefined` comes back as `null`, and a DOM node as the string `"ref: <Node>"`.

### `POST /task/reset` and `POST /task/reward`

`{"task": <JSON>}`, passed to the adapter's `reset_task` or `reward`, whose returned object is the response. A reward response always carries a finite numeric `"reward"`. Without an adapter both answer 501 `no_adapter`. A hook that raises, including a Playwright call of its own that fails, or returns something other than a JSON object, answers 500 `adapter_error`, except that a Playwright timeout stays 504 `timeout` and a crashed page 503 `browser_error`.

### Errors

Every failure is `{"error": {"kind": "...", "message": "..."}}` with the status below; a task's own outcome, such as a zero reward or an unchanged page, is a 200. A 4xx came from the request, the page or the agent's action; a 5xx means the sandbox or the recipe's adapter failed, and a training client should abort the episode as an infrastructure failure rather than score it.

| `kind` | Status | Meaning |
|---|---|---|
| `bad_request` | 400 | malformed body, unknown field or action type: a client bug |
| `not_ready` | 409 | no page yet: reset first |
| `invalid_action` | 422 | well formed, but the page cannot take it: outside the viewport, `tap` without touch, an unknown key |
| `page_error` | 422 | the page failed it: navigation to an unreachable URL, a script that threw, an `evaluate` result with no JSON form |
| `adapter_error` | 500 | the adapter raised, returned no JSON object, or returned no finite numeric reward |
| `internal` | 500 | a server bug |
| `no_adapter` | 501 | a task endpoint on a server with no adapter |
| `browser_error` | 503 | the browser disconnected or the page crashed; reset opens a new page if the browser lives |
| `timeout` | 504 | navigation or `evaluate` ran past its timeout |

## Derive a recipe template

A recipe adds its app and an adapter module on top of this template:

```python
from pathlib import Path

import build_template  # examples/experimental/browser_page/template on sys.path

commands = [
    "git clone --depth 1 https://github.com/<org>/<app> /opt/app && cd /opt/app && npm ci && npm run build",
    "ln -sfn /opt/app/dist /var/www/html/app",  # nginx serves /var/www/html on port 80
    build_template.file_layer_command(Path("my_recipe/adapter.py")),  # lands in /opt/browser_page/adapters
]
alias = build_template.ensure_template("my-recipe", commands, {"BROWSER_PAGE_ADAPTER": "adapter"})
```

An adapter is a module, importable from `/opt/browser_page/adapters` (on `PYTHONPATH`), with two coroutines that take the live Playwright `Page` and the request's `task`:

```python
async def reset_task(page, task) -> dict: ...  # put the app in the task's initial state
async def reward(page, task) -> dict: ...      # {"reward": float, ...anything else to report}
```

`fixtures/counter_adapter.py` is a complete one. The server imports the adapter at startup and refuses to start when either hook is missing. An exception from a hook answers 500 `adapter_error`, so a hook should return a zero reward, not raise, for a task the agent failed.

The usual episode: `POST /reset` with the app's URL and the recipe's device, `POST /task/reset`, then screenshot and action steps, then `POST /task/reward`.

## Run an episode from Miles

A recipe's agent function (`--custom-agent-function-path`, see [Agentic Rollout](../../../docs/user-guide/agentic-rollout.md)) opens one sandbox per call and runs the loop in `episode.py`:

```python
from examples.experimental.browser_page.episode import BrowserRecipe, Step, run_browser_episode
from examples.experimental.browser_page.sandbox import SandboxSpec

class MyRecipe(BrowserRecipe):
    max_steps = 20
    keep_images = 1  # image-history policy

    def reset_request(self, metadata): return {"url": "http://127.0.0.1/app/", "viewport": {"width": 360, "height": 800}, "has_touch": True}
    def parse(self, reply): ...  # -> Step(actions=({"type": "tap", "x": 10, "y": 20},), done=False, error=None)

async def run(base_url, prompt, request_kwargs, metadata, **kwargs):
    return await run_browser_episode(MyRecipe(), SandboxSpec(template="my-recipe-<digest>"), base_url, prompt, request_kwargs, metadata)
```

The loop resets the page with `reset_request`, sends `task(metadata)` (by default `metadata["task"]`; None skips it) to `/task/reset`, then per step takes a screenshot, appends `observation_message` (by default the screenshot, the page title and URL, and what went wrong last step) to the prompt, posts the messages to `{base_url}/v1/chat/completions` with `request_kwargs`, appends the assistant message, parses its content with `parse` and sends the step's actions. It stops at a `Step` with `done`, or at `max_steps`, and returns `{"reward", "exit_status", "browser_page": {steps, actions, action_errors, parse_errors, timings, reward_report}}`, the reward from `reward` (by default the adapter's `/task/reward`, given the `EpisodeLog` so a recipe can score a step-capped episode differently).

| Recipe member | Default | |
|---|---|---|
| `reset_request(metadata)` | none | the `POST /reset` body |
| `task(metadata)` | `metadata["task"]` | sent to the adapter's `reset_task` and `reward` |
| `start(task_info)` | nothing | called once the page and task are reset, with `/task/reset`'s answer (None without a task) |
| `observation_message(observation)` | screenshot + text | the user turn for an `Observation` (step, screenshot, url, title, previous `Step`, rejected actions) |
| `parse(reply)` | none | a `Step`: actions, `done`, or a parse `error`; it never raises for a reply it cannot read, and an action it emits with no JSON form (a NaN coordinate) is rejected like a `bad_request` |
| `execute(page, action)` | `POST /action` | sends one of a `Step`'s actions and returns the page's `{"url", "title"}`; a `PageError` it raises goes back to the recipe like a rejected action |
| `reward(page, task, log)` | `/task/reward` | `{"reward": float, ...}` |
| `max_steps` | 20 | |
| `keep_images` | 1 | screenshots sent per request: the last N, earlier ones replaced by a text part; None keeps all |
| `omitted_image_text` | `(earlier screenshot omitted)` | that text part; None drops the screenshot with nothing in its place |
| `step_budget_s` | 1800 | wall clock for the steps |

Any `keep_images` but None rewrites earlier turns, which a v1 session rejects as divergence: run those recipes on a v2 session, where each rewrite branches, or keep every image.

`run_browser_episode(..., headers=...)` adds headers to every chat request, such as an endpoint's `Authorization` when an evaluation drives a policy outside Miles; a Miles session needs none.

`SandboxSpec` picks the sandbox: `provider="e2b"` creates one from `template` on the service the SDK points at, with `browser-page-owner` (`BROWSER_PAGE_OWNER`, else the user), `miles-run` (the run's `--run-uuid`, see `miles.rollout.agentic.sandbox_run`) and the spec's own `metadata`, at most `create_concurrency` creates at once per rollout, their starts at least `create_interval_s` apart across the rollout (0.5 s by default: AgentENV failed some readiness checks when 160 creates landed in the same second, and 0.5 s apart held 160), each given `create_timeout_s` (60 s), at most `max_live` episode slots at once across the rollout when it is set (held from before the create until the kill returns, so episodes Miles' over-sampling submits wait for a slot; a create or kill the service never confirmed can leave a sandbox running past its slot until its TTL, and `--kill-run` below finds it), and a TTL of `ttl_s` that a keepalive re-arms until the episode closes it; `provider="local"` runs `server/page_server.py` on this host with `adapter` from `adapter_dir`. Every exit path closes the sandbox, cancellation included, a create cancelled before the service answered too. A process that is killed closes nothing, so a Ray run's driver that can read the service's key starts a sweeper (a Kubernetes launch starts none) that, once the driver has exited however the run stopped, kills every sandbox carrying the run's `miles-run` label; by hand, `python -m miles.rollout.agentic.sandbox_run --kill-run <run uuid>`.

What ends an episode, and who it is charged to:

| Outcome | Result |
|---|---|
| `done`, or `max_steps` | the recipe's reward |
| an action answered 4xx (`invalid_action`, `page_error`, `bad_request`) | none: the error goes back to the recipe in the next observation |
| a reply `parse` cannot read | none: the recipe's `Step.error` goes back in the next observation, and the reward scores the page |
| the session answers 200 without a chat message | `InfraAbort("ModelCallFailed")` |
| the session answers a later turn 400 whose body says the request is past the model's context (SGLang's, vLLM's or OpenAI's wording) | `reward` 0, `exit_status` `model_refused` |
| the session answers the episode's first turn 4xx: the policy has written nothing yet | `InfraAbort("ModelCallFailed")` |
| the endpoint answers any other 4xx, including a 400 for another reason (authentication, credit, a wrong path, a rate limit, an adapter being published) | `InfraAbort("ModelCallFailed")` |
| `step_budget_s` runs out while an action or the page is in flight | `reward` 0, `exit_status` `timeout` |
| `step_budget_s` runs out while a model request is in flight (a reply is bounded by `max_tokens`) | `InfraAbort("ModelCallFailed")` |
| the create fails, or the local server exits | `InfraAbort("BrowserSandboxCreateFailed")` |
| `/health` not 200 within `ready_timeout_s` | `InfraAbort("BrowserSandboxNotReady")` |
| any 5xx from the server (`adapter_error`, `internal`, `no_adapter`, `browser_error`, `timeout`) | `InfraAbort("BrowserPageServerError")` |
| an answer that is not the server's (a gateway 401, 404 or 502: the sandbox is gone; a 200 that is not its JSON) or no connection | `InfraAbort("BrowserPageUnreachable")` |
| no answer within `request_timeout_s` | `InfraAbort("BrowserPageTimeout")` |
| a 4xx on a request the loop or recipe makes, not an action (reset, task reset, screenshot, reward) | `InfraAbort("BrowserPageRejected")` |
| the session answers 5xx or cannot be reached | `InfraAbort("ModelCallFailed")` |

A recipe whose `reward` reads page state the policy can break (an `evaluate` the agent's navigation can make throw) catches `PageError` there and scores it, or the episode is discarded as `BrowserPageRejected`.

### C3: scripted episodes on AgentENV

```bash
pip install 'e2b==2.30.*' aiohttp httpx
export E2B_API_URL=... E2B_SANDBOX_URL=... E2B_API_KEY_FILE=~/.config/e2b/api_key   # the sandbox-service setup
python -m examples.experimental.browser_page.scripted_episode   # from the repository root; exit 0 = pass
```

It derives `browser-page-counter-<digest>` from this template with the counter fixture and `counter_adapter`, serves a scripted session on this host, and runs `fixtures/counter_recipe.run` through `call_agent_function` in an agent process of its own, one sandbox at a time: a full episode that returns the adapter's reward 1.0, a sandbox the session kills mid-episode (`BrowserPageUnreachable`), and a task the adapter cannot score (`BrowserPageServerError`). It prints a JSON report and fails if a sandbox of the run is left.
