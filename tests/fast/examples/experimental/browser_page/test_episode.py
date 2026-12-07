"""The episode loop and the e2b provider against a fake page server, session server and e2b SDK: no browser needed."""

import asyncio
import copy

import pytest
from aiohttp import web
from examples.experimental.browser_page import episode
from examples.experimental.browser_page.episode import OMITTED_IMAGE_TEXT, Step, run_browser_episode, trim_images
from examples.experimental.browser_page.fixtures.counter_recipe import CounterRecipe
from examples.experimental.browser_page.sandbox import CREATE_LABEL, SandboxSpec, open_sandbox, sandbox_metadata

from miles.rollout.agentic.errors import InfraAbort

from .fakes import FakePageServer, ScriptedSession, contract_error, image_parts, install_fake_e2b

TASK = {"start": 0, "target": 2}
METADATA = {"url": "http://app/", "task": TASK}
PROMPT = [{"role": "system", "content": "Tap the button twice."}, {"role": "user", "content": "Go."}]
# pacing has its own test (test_sandbox.py)
SPEC = SandboxSpec(
    template="browser-page-test",
    ready_timeout_s=2,
    request_timeout_s=2,
    create_interval_s=0,
    metadata={"recipe": "counter"},
)


@pytest.fixture
async def page():
    server = FakePageServer()
    await server.start()
    yield server
    await server.stop()


@pytest.fixture
def e2b(monkeypatch, page):
    return install_fake_e2b(monkeypatch, page.host)


async def _run(script, *, recipe=None, spec=SPEC, metadata=METADATA):
    session = ScriptedSession(script)
    await session.start()
    try:
        result = await run_browser_episode(recipe or CounterRecipe(), spec, session.base_url, PROMPT, {}, metadata)
        return result, session
    finally:
        await session.stop()


async def _abort(script, **kwargs) -> InfraAbort:
    with pytest.raises(InfraAbort) as caught:
        await _run(script, **kwargs)
    return caught.value


async def test_full_episode_returns_the_adapter_reward(page, e2b, monkeypatch):
    monkeypatch.setenv("BROWSER_PAGE_OWNER", "tester")
    page.require_token = "token-sbx-0"

    result, session = await _run(["tap 100 50", "tap 100 50", "done"])

    assert result["reward"] == 1.0 and result["exit_status"] == "done"
    assert result["browser_page"]["steps"] == 3 and result["browser_page"]["actions"] == 2
    assert result["browser_page"]["reward_report"] == {"reward": 1.0, "count": 2}
    assert [image_parts(r) for r in session.requests] == [1, 1, 1]
    assert session.requests[0]["messages"][:2] == PROMPT
    (sandbox,) = e2b.created
    assert sandbox.kwargs["template"] == "browser-page-test" and sandbox.kwargs["timeout"] == SPEC.ttl_s
    assert sandbox.kwargs["metadata"] == {
        "browser-page-owner": "tester",
        "recipe": "counter",
        CREATE_LABEL: sandbox.kwargs["metadata"][CREATE_LABEL],
    }
    assert sandbox.killed


@pytest.mark.parametrize(
    "keep, images, omitted",
    [(1, [1, 1, 1, 1], [0, 1, 2, 3]), (2, [1, 2, 2, 2], [0, 0, 1, 2]), (None, [1, 2, 3, 4], [0, 0, 0, 0])],
)
async def test_image_history_policy(page, e2b, keep, images, omitted):
    _, session = await _run(["tap 100 50"] * 3 + ["done"], recipe=CounterRecipe(keep_images=keep))

    assert [image_parts(r) for r in session.requests] == images
    assert [str(r["messages"]).count(OMITTED_IMAGE_TEXT) for r in session.requests] == omitted
    latest = session.requests[-1]["messages"][-1]["content"][0]
    assert latest["type"] == "image_url" and latest["image_url"]["url"].startswith("data:image/png;base64,")


def test_trim_images_leaves_its_input_alone():
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}
    messages = [
        {"role": "user", "content": [image, {"type": "text", "text": "a"}]},
        {"role": "user", "content": [image]},
    ]
    before = copy.deepcopy(messages)

    trimmed = trim_images(messages, keep=1)

    assert messages == before
    assert trimmed[0]["content"] == [{"type": "text", "text": OMITTED_IMAGE_TEXT}, {"type": "text", "text": "a"}]
    assert trimmed[1] is messages[1]
    with pytest.raises(ValueError):
        trim_images(messages, keep=0)


async def test_rejected_action_and_unparsable_reply_go_back_to_the_recipe(page, e2b):
    result, session = await _run(["tap 500 500", "jump", "tap 100 50", "tap 100 50", "done"])

    assert result["reward"] == 1.0
    assert result["browser_page"]["action_errors"] == 1 and result["browser_page"]["parse_errors"] == 1
    assert "invalid_action (422)" in str(session.requests[1]["messages"][-1])
    assert "could not be parsed" in str(session.requests[2]["messages"][-1])


async def test_step_cap_still_scores_the_page(page, e2b):
    result, session = await _run(["tap 100 50"] * 10)

    assert result["exit_status"] == "max_steps" and result["reward"] == 0.0
    assert len(session.requests) == CounterRecipe.max_steps and page.reward_calls == 1


async def test_step_budget_ends_the_episode_with_reward_zero(page, e2b):
    page.faults["/action"] = "hang"
    recipe = CounterRecipe()
    recipe.step_budget_s = 0.3
    result, _ = await _run(["tap 100 50"], recipe=recipe)

    assert result["exit_status"] == "timeout" and result["reward"] == 0.0 and page.reward_calls == 0


@pytest.mark.parametrize("script", [[], ["tap 100 50"]], ids=["first_turn", "later_turn"])
async def test_a_model_call_that_outlasts_the_step_budget_is_a_failed_model_call(page, e2b, script):
    async def stall():
        await asyncio.sleep(10)

    recipe = CounterRecipe()
    recipe.step_budget_s = 0.3
    error = await _abort([*script, stall], recipe=recipe)

    assert error.exit_status == "ModelCallFailed" and page.reward_calls == 0


@pytest.mark.parametrize(
    "path, fault, exit_status",
    [
        ("/reset", lambda: contract_error("internal", 500), "BrowserPageServerError"),
        ("/task/reset", lambda: contract_error("no_adapter", 501), "BrowserPageServerError"),
        ("/screenshot", lambda: contract_error("browser_error", 503), "BrowserPageServerError"),
        ("/action", lambda: contract_error("timeout", 504), "BrowserPageServerError"),
        ("/task/reward", lambda: contract_error("adapter_error", 500), "BrowserPageServerError"),
        ("/action", lambda: web.Response(status=502, text="Bad Gateway"), "BrowserPageUnreachable"),
        ("/screenshot", lambda: web.Response(status=404, text="sandbox not found"), "BrowserPageUnreachable"),
        ("/reset", lambda: contract_error("page_error", 422), "BrowserPageRejected"),
        ("/action", lambda: "hang", "BrowserPageTimeout"),
        ("/health", lambda: web.Response(status=503, text="starting"), "BrowserSandboxNotReady"),
    ],
)
async def test_page_server_failures_abort_and_kill_the_sandbox(page, e2b, path, fault, exit_status):
    page.faults[path] = fault()

    error = await _abort(["tap 100 50", "done"])

    assert error.exit_status == exit_status
    assert all(sandbox.killed for sandbox in e2b.created)


async def test_missing_traffic_token_is_infrastructure(page, e2b):
    page.require_token = "another sandbox's token"

    assert (await _abort(["done"])).exit_status == "BrowserSandboxNotReady"


async def test_sandbox_lost_mid_episode_aborts(page, e2b):
    async def lose_sandbox():
        await page.stop()
        return "tap 100 50"

    error = await _abort(["tap 100 50", lose_sandbox])

    assert error.exit_status == "BrowserPageUnreachable" and e2b.created[0].killed


async def test_create_failure_aborts(page, monkeypatch):
    install_fake_e2b(monkeypatch, page.host, create_error=RuntimeError("503 no capacity"))

    assert (await _abort(["done"])).exit_status == "BrowserSandboxCreateFailed"


@pytest.mark.parametrize("reply", [502, "unreachable"])
async def test_model_call_failure_aborts(page, e2b, reply):
    if reply == "unreachable":
        session = ScriptedSession([])
        await session.start()
        base_url = session.base_url
        await session.stop()
        with pytest.raises(InfraAbort) as caught:
            await run_browser_episode(CounterRecipe(), SPEC, base_url, PROMPT, {}, METADATA)
        error = caught.value
    else:
        error = await _abort(["tap 100 50", reply])

    assert error.exit_status == "ModelCallFailed" and e2b.created[0].killed


async def test_local_server_that_cannot_start_aborts():
    spec = SandboxSpec(provider="local", adapter="no_such_adapter_module", ready_timeout_s=60)

    error = await _abort(["done"], spec=spec)

    assert error.exit_status == "BrowserSandboxCreateFailed"


async def test_failed_kill_does_not_mask_the_result(page, monkeypatch):
    install_fake_e2b(monkeypatch, page.host, kill_error=RuntimeError("gone"))

    result, _ = await _run(["tap 100 50", "tap 100 50", "done"])

    assert result["reward"] == 1.0


async def test_keepalive_rearms_the_ttl_until_close(page, e2b):
    async def slow_reply():
        await asyncio.sleep(0.5)
        return "done"

    spec = SandboxSpec(template="t", ttl_s=1, ready_timeout_s=2)
    await _run([slow_reply], spec=spec)
    beats = list(e2b.created[0].timeouts)
    await asyncio.sleep(0.5)

    assert len(beats) >= 2 and set(beats) == {1}
    assert e2b.created[0].timeouts == beats


async def test_cancelled_episode_kills_its_sandbox(page, e2b):
    session = ScriptedSession([lambda: asyncio.sleep(3600)])
    await session.start()
    episode_task = asyncio.ensure_future(
        run_browser_episode(CounterRecipe(), SPEC, session.base_url, PROMPT, {}, METADATA)
    )
    while not session.requests:
        await asyncio.sleep(0.01)
    episode_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await episode_task
    await session.stop()
    assert e2b.created[0].killed


async def test_open_sandbox_refuses_an_unknown_provider():
    with pytest.raises(ValueError):
        async with open_sandbox(SandboxSpec(provider="docker")):
            pass


def test_sandbox_metadata_names_owner_and_run(monkeypatch):
    monkeypatch.setenv("BROWSER_PAGE_OWNER", "alice")
    monkeypatch.setenv("MILES_SANDBOX_RUN_ID", "run-7")

    assert sandbox_metadata(SandboxSpec(metadata={"task": "t1"})) == {
        "browser-page-owner": "alice",
        "miles-run": "run-7",
        "task": "t1",
    }


def test_default_observation_message_carries_the_screenshot_first():
    observation = episode.Observation(step=2, screenshot=b"png", url="http://app/", title="App")

    message = CounterRecipe().observation_message(observation)

    assert message["role"] == "user" and message["content"][0]["type"] == "image_url"
    assert "Step 2" in message["content"][1]["text"]


async def test_last_allowed_action_is_scored_without_another_screenshot(page, e2b):
    recipe = CounterRecipe()
    recipe.max_steps = 2

    result, _ = await _run(["tap 100 50", "tap 100 50"], recipe=recipe)

    assert result["exit_status"] == "max_steps" and result["reward"] == 1.0
    assert page.screenshots == 2


async def test_non_finite_coordinates_are_a_parse_error(page, e2b):
    result, _ = await _run(["tap nan 50", "tap 100 inf", "tap 100 50", "tap 100 50", "done"])

    assert result["reward"] == 1.0 and result["browser_page"]["parse_errors"] == 2


async def test_action_with_no_json_form_goes_back_to_the_recipe(page, e2b):
    class NoJsonRecipe(CounterRecipe):
        def parse(self, reply):
            if reply == "nan":
                return Step(actions=({"type": "tap", "x": float("nan"), "y": 50},))
            return super().parse(reply)

    result, session = await _run(["nan", "tap 100 50", "tap 100 50", "done"], recipe=NoJsonRecipe())

    assert result["reward"] == 1.0 and result["browser_page"]["action_errors"] == 1
    assert "bad_request" in str(session.requests[1]["messages"][-1])


async def test_health_answering_after_the_ready_deadline_is_not_ready(page, e2b):
    async def slow_health():
        await asyncio.sleep(0.5)
        return web.json_response({"status": "ok", "page": None})

    page.faults["/health"] = slow_health
    spec = SandboxSpec(template="t", ready_timeout_s=0.1, request_timeout_s=5)

    assert (await _abort(["done"], spec=spec)).exit_status == "BrowserSandboxNotReady"


@pytest.mark.parametrize("path", ["/health", "/action", "/task/reward"])
async def test_success_that_is_not_json_is_infrastructure(page, e2b, path):
    page.faults[path] = web.Response(text="<html>proxy</html>", content_type="text/html")

    error = await _abort(["tap 100 50", "done"])

    assert error.exit_status == ("BrowserSandboxNotReady" if path == "/health" else "BrowserPageUnreachable")


@pytest.mark.parametrize(
    "reply",
    [web.json_response({"choices": []}), web.Response(text="<html>proxy</html>", content_type="text/html")],
)
async def test_session_success_without_a_message_is_a_failed_model_call(page, e2b, reply):
    assert (await _abort([reply])).exit_status == "ModelCallFailed"


def test_trim_images_without_a_placeholder_drops_the_part():
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}
    messages = [
        {"role": "user", "content": [image, {"type": "text", "text": "a"}]},
        {"role": "user", "content": [image]},
    ]

    assert trim_images(messages, keep=1, placeholder=None)[0]["content"] == [{"type": "text", "text": "a"}]


class _HookedCounter(CounterRecipe):
    """The counter recipe, recording the task-reset answer and sending each action itself."""

    def __init__(self):
        super().__init__()
        self.task_info = None
        self.executed = []

    def start(self, task_info):
        self.task_info = task_info

    async def execute(self, page, action):
        self.executed.append(action)
        return await page.action(action)


async def test_recipe_hooks_see_the_task_reset_and_send_the_actions(page, e2b):
    recipe = _HookedCounter()

    result, _ = await _run(["tap 100 50", "tap 100 50", "done"], recipe=recipe)

    assert recipe.task_info == {"count": 0}
    assert recipe.executed == [{"type": "tap", "x": 100.0, "y": 50.0}] * 2 and result["reward"] == 1.0


async def test_headers_go_with_every_chat_request(page, e2b):
    session = ScriptedSession(["tap 100 50", "done"])
    await session.start()
    try:
        await run_browser_episode(
            CounterRecipe(), SPEC, session.base_url, PROMPT, {}, METADATA, headers={"Authorization": "Bearer k"}
        )
    finally:
        await session.stop()
    assert [headers.get("Authorization") for headers in session.headers] == ["Bearer k", "Bearer k"]


@pytest.mark.parametrize("status", [401, 403, 404, 408, 429])
async def test_an_endpoint_refusing_the_caller_is_a_failed_model_call(page, e2b, status):
    error = await _abort([status])

    assert error.exit_status == "ModelCallFailed" and e2b.created[0].killed


@pytest.mark.parametrize("status", [400, 413, 422])
async def test_a_refused_first_turn_is_a_failed_model_call(page, e2b, status):
    error = await _abort([status])

    assert error.exit_status == "ModelCallFailed" and page.reward_calls == 0 and e2b.created[0].killed


@pytest.mark.parametrize("status", [400, 402, 405, 409, 410, 413, 415, 422])
async def test_a_later_turn_refused_for_the_caller_is_a_failed_model_call(page, e2b, status):
    error = await _abort(["tap 100 50", status])

    assert error.exit_status == "ModelCallFailed" and page.reward_calls == 0


def _bad_request(message: str) -> web.Response:
    return web.json_response({"object": "error", "message": message, "type": "BadRequest", "code": 400}, status=400)


async def test_a_later_turn_refused_for_another_reason_is_a_failed_model_call(page, e2b):
    # SGLang's tokenizer_manager answers this 400 while a LoRA adapter is being published
    refusal = _bad_request("LoRA adapter 'policy' is awaiting publication and cannot be served or backfilled yet.")

    error = await _abort(["tap 100 50", refusal])

    assert error.exit_status == "ModelCallFailed" and page.reward_calls == 0


@pytest.mark.parametrize(
    "message",
    [
        "The input (40961 tokens) is longer than the model's context length (40960 tokens).",
        "Requested token count exceeds the model's maximum context length of 40960 tokens. You requested a total of 41000",
        "This model's maximum context length is 32768 tokens. However, you requested 33000 tokens.",
    ],
)
async def test_a_later_turn_past_the_context_is_the_policys(page, e2b, message):
    result, _ = await _run(["tap 100 50", _bad_request(message)])

    assert result == {**result, "reward": 0.0, "exit_status": "model_refused"}
    assert page.reward_calls == 0 and e2b.created[0].killed


async def test_a_first_turn_past_the_context_is_a_failed_model_call(page, e2b):
    error = await _abort(
        [_bad_request("The input (50000 tokens) is longer than the model's context length (40960 tokens).")]
    )

    assert error.exit_status == "ModelCallFailed"
