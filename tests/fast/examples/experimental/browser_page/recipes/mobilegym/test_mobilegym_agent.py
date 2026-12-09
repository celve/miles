"""The recipe against MobileGym's own GenericAgentV2, MobileGymEnv and Controller.run, as ``parity/make_golden.py``
recorded them in ``generic_v2_golden.json``, and its episode loop against a fake page server and session."""

import asyncio
import io
import json
import os
import random
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from examples.experimental.browser_page.page_client import PageError
from examples.experimental.browser_page.recipes.mobilegym import evaluate, mobilegym_agent, mobilegym_template
from examples.experimental.browser_page.recipes.mobilegym.mobilegym_agent import (
    MobileGymRecipe,
    dataset_row,
    jpeg_part,
    perform,
    run,
)
from examples.experimental.browser_page.recipes.mobilegym.mobilegym_policy import (
    APP_NAME_MAP,
    SYSTEM_PROMPT,
    FormatError,
    MobileAction,
    check_points,
    parse_reply,
)
from PIL import Image

from miles.rollout.agentic import rollout_limits

from ...fakes import ScriptedSession, install_fake_e2b, tiny_png

GOLDEN = json.loads((Path(__file__).parent / "generic_v2_golden.json").read_text())
OPEN_APP_MOBILEGYM = "({a}) => { window.__OS__.openApp(a); }"


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _comparable(calls: list) -> list:
    """Page calls with whitespace collapsed and an app launch reduced to its app id: MobileGym waits from Python."""
    out = []
    for call in calls:
        if call[0] == "wait_for_function":
            continue
        _, script, arg = call
        script = " ".join(script.split())
        if script in (OPEN_APP_MOBILEGYM, " ".join(mobilegym_agent.OPEN_APP_JS.split())):
            out.append(["open_app", arg["a"]])
        else:
            out.append([call[0], script, arg])
    return json.loads(_canonical(out))


class RecordingPage:
    """A ``PageClient`` whose every ``evaluate`` reports the simulator API present (*used*)."""

    def __init__(self, used=True, fail_scripts=()):
        self.calls: list = []
        self.used = used
        self.fail_scripts = fail_scripts

    async def evaluate(self, expression, arg=None, *, timeout_ms=None):
        self.calls.append(["evaluate", expression, arg])
        if expression in self.fail_scripts:
            raise PageError("page_error", 422, "script threw")
        return self.used

    async def action(self, action):
        self.calls.append(["action", action])
        return {}


@pytest.fixture(autouse=True)
def no_waits(monkeypatch):
    real_sleep = asyncio.sleep

    async def short_sleep(delay, result=None):
        return await real_sleep(min(delay, 0.001), result)

    monkeypatch.setattr(asyncio, "sleep", short_sleep)


def test_prompt_and_app_names_are_mobilegyms_at_the_template_pin():
    assert GOLDEN["mobilegym_commit"] == mobilegym_template.MOBILEGYM_COMMIT
    assert SYSTEM_PROMPT == GOLDEN["system_prompt"]
    assert APP_NAME_MAP == GOLDEN["app_name_map"]


@pytest.mark.parametrize("case", GOLDEN["replies"], ids=range(len(GOLDEN["replies"])))
def test_parse_matches_generic_v2(case):
    if "raises" in case["parsed"]:
        with pytest.raises(FormatError):
            parse_reply(case["reply"])
        return
    action = parse_reply(case["reply"])
    assert _canonical({"type": action.type, "data": action.data}) == _canonical(case["parsed"])


@pytest.mark.parametrize("case", GOLDEN["actions"], ids=range(len(GOLDEN["actions"])))
async def test_actions_make_mobilegym_env_page_calls(case):
    action = parse_reply(case["reply"])
    if "format_error" in case:
        with pytest.raises(FormatError):
            check_points(action)
        return
    check_points(action)
    page = RecordingPage()
    await perform(page, action)
    assert _comparable(page.calls) == _comparable(case["calls"])


def _no_image(messages: list) -> list:
    out = json.loads(json.dumps(messages))
    for message in out:
        if message["role"] == "system":
            message["content"] = "<system_prompt>"
        for part in message["content"] if isinstance(message["content"], list) else ():
            if part.get("type") == "image_url":
                assert part["image_url"]["url"].startswith("data:image/jpeg;base64,")
                part["image_url"]["url"] = "<image>"
    return out


class FakeMobileGymServer:
    """The page server's contract with the MobileGym adapter's task endpoints, recording what the episode sends."""

    def __init__(self, max_steps: int, used=True):
        self.max_steps = max_steps
        self.used = used
        self.calls: list = []
        self.resets: list = []
        self.rewards: list = []
        self.server = None

    async def start(self):
        app = web.Application()
        app.router.add_get("/health", lambda r: web.json_response({"status": "ok"}))
        app.router.add_post("/reset", self._reset)
        app.router.add_get(
            "/screenshot", lambda r: web.Response(body=tiny_png(len(self.calls)), content_type="image/png")
        )
        app.router.add_post("/evaluate", self._evaluate)
        app.router.add_post("/action", self._action)
        app.router.add_post("/task/reset", self._task_reset)
        app.router.add_post("/task/reward", self._task_reward)
        self.server = TestServer(app, host="127.0.0.1")
        await self.server.start_server()

    @property
    def host(self):
        return f"127.0.0.1:{self.server.port}"

    async def _reset(self, request):
        self.resets.append(await request.json())
        return web.json_response({"url": "http://localhost/", "title": "MobileGym"})

    async def _evaluate(self, request):
        body = await request.json()
        self.calls.append(["evaluate", body["expression"], body.get("arg")])
        return web.json_response({"result": self.used})

    async def _action(self, request):
        self.calls.append(["action", await request.json()])
        return web.json_response({"url": "http://localhost/", "title": "MobileGym"})

    async def _task_reset(self, request):
        task = (await request.json())["task"]
        return web.json_response(
            {"task_id": task["task_id"], "instruction": GOLDEN["task_description"], "max_steps": self.max_steps}
        )

    async def _task_reward(self, request):
        self.rewards.append((await request.json())["task"])
        return web.json_response({"reward": 0.25, "is_correct": False})


RECORD = {"task_id": "demo.Task", "task_seed": 7, "suite": "demo", "difficulty": "L1"}


async def _episode(monkeypatch, replies, max_steps, used=True):
    page = FakeMobileGymServer(max_steps, used=used)
    await page.start()
    install_fake_e2b(monkeypatch, page.host)
    session = ScriptedSession(replies)
    await session.start()
    row = dataset_row(RECORD)
    try:
        result = await run(session.base_url, row["prompt"], {"temperature": 0.7}, row["metadata"])
    finally:
        await session.stop()
        await page.server.close()
    return result, page, session


@pytest.mark.parametrize("case", GOLDEN["episodes"], ids=[case["name"] for case in GOLDEN["episodes"]])
async def test_episode_matches_controller_run(monkeypatch, case):
    result, page, session = await _episode(monkeypatch, case["replies"], case["max_steps"])

    episode = {"stop_reason": case["stop_reason"], "steps": case["steps"], "answer": case["answer"]}
    assert page.rewards == [{**RECORD, "episode": episode}]
    assert result["reward"] == 0.25 and result["browser_page"]["reward_report"]["episode"] == episode
    assert [_no_image(request["messages"]) for request in session.requests] == case["requests"]
    assert _comparable(page.calls) == _comparable(case["page_calls"])


async def test_episode_resets_mobilegyms_phone(monkeypatch):
    _, page, _ = await _episode(monkeypatch, [GOLDEN["episodes"][2]["replies"][0]], max_steps=5)
    assert page.resets == [{"url": "http://localhost/", **mobilegym_agent.mobilegym_adapter.DEVICE}]


async def test_unreadable_reply_counts_as_a_parse_error(monkeypatch):
    result, _, _ = await _episode(monkeypatch, ["garbage"], max_steps=5)
    assert result["browser_page"]["parse_errors"] == 1
    assert result["browser_page"]["reward_report"]["episode"]["stop_reason"] == "ABORT"


async def test_fallbacks_without_the_simulator_api():
    page = RecordingPage(used=False)
    await perform(page, MobileAction("CLICK", {"point": [500, 500]}))
    await perform(page, MobileAction("TYPE", {"value": "hi", "clear": True}))
    await perform(page, MobileAction("SWIPE", {"point1": [500, 800], "point2": [500, 200]}))
    await perform(page, MobileAction("HOME", {}))
    actions = [call[1] for call in page.calls if call[0] == "action"]
    assert actions == [
        {"type": "tap", "x": 180.0, "y": 400.0},
        {"type": "key", "key": "Control+a"},
        {"type": "key", "key": "Backspace"},
        {"type": "type", "text": "hi"},
        {"type": "swipe", "x1": 180.0, "y1": 640.0, "x2": 180.0, "y2": 160.0, "duration_ms": 400},
        {"type": "navigate", "url": "http://localhost/"},
    ]


async def test_a_long_press_script_that_throws_falls_back_to_pointer_events():
    page = RecordingPage(fail_scripts=(mobilegym_agent.LONG_PRESS_JS,))
    await perform(page, MobileAction("LONG_PRESS", {"point": [500, 500]}))
    assert [call[1] for call in page.calls] == [mobilegym_agent.LONG_PRESS_JS, mobilegym_agent.LONG_PRESS_FALLBACK_JS]


async def test_physical_actions_wait_mobilegyms_jittered_delay(monkeypatch):
    slept = []

    async def record(delay, result=None):
        slept.append(delay)

    monkeypatch.setattr(asyncio, "sleep", record)
    recipe = MobileGymRecipe(rng=random.Random(0))
    page = RecordingPage()
    await recipe.execute(page, {"type": "BACK", "data": {}})
    await recipe.execute(page, {"type": "ANSWER", "data": {"value": "x"}})
    assert len(slept) == 1 and 0.8 * 0.5 <= slept[0] <= 0.8 * 1.125


def test_screenshot_goes_to_the_model_as_jpeg_at_full_size():
    png = io.BytesIO()
    Image.new("RGB", (1080, 2400), (10, 200, 30)).save(png, format="PNG")
    url = jpeg_part(png.getvalue())["image_url"]["url"]
    image = Image.open(io.BytesIO(__import__("base64").b64decode(url.split(",", 1)[1])))
    assert (image.format, image.size) == ("JPEG", (1080, 2400))


def test_dataset_rows_carry_the_system_prompt_and_the_record(tmp_path):
    mobilegym_agent.write_data(str(tmp_path))
    rows = [json.loads(line) for line in (tmp_path / "test.jsonl").read_text().splitlines()]
    assert len(rows) == 256 and len((tmp_path / "train.jsonl").read_text().splitlines()) == 160
    assert rows[0]["prompt"] == [{"role": "system", "content": SYSTEM_PROMPT}]
    assert rows[0]["metadata"]["task"]["task_id"] and "task_seed" in rows[0]["metadata"]["task"]


def test_an_emitted_task_file_becomes_prompt_data(tmp_path):
    emitted = tmp_path / "synth.jsonl"
    record = {"task_id": "synth.x", "suite": "notes", "instruction": "Add a note", "synth": {"apps": ["notes"]}}
    record["verifier"] = {"kind": "assert", "assertions": [{"path": "notes.notes", "op": "nonempty"}]}
    emitted.write_text(json.dumps(record) + "\n")
    mobilegym_agent.write_data(str(tmp_path / "out"), tasks=emitted)
    (row,) = [json.loads(line) for line in (tmp_path / "out" / "synth.jsonl").read_text().splitlines()]
    assert row == mobilegym_agent.dataset_row(record) and row["metadata"]["task"] == record


def test_template_defaults_to_this_checkouts_alias(monkeypatch):
    monkeypatch.delenv(mobilegym_agent.TEMPLATE_ENV, raising=False)
    assert mobilegym_agent.sandbox_spec().template == mobilegym_template.alias()
    monkeypatch.setenv(mobilegym_agent.TEMPLATE_ENV, "mobilegym-other")
    assert mobilegym_agent.sandbox_spec().template == "mobilegym-other"


async def _evaluate(monkeypatch, tmp_path, replies, limit=1):
    # main sets both for its run; monkeypatch puts them back
    monkeypatch.setenv("BROWSER_PAGE_RUN_ID", "eval-7")
    monkeypatch.setenv(rollout_limits.SCOPE_ENV_VAR, "unset")
    page = FakeMobileGymServer(max_steps=5)
    await page.start()
    install_fake_e2b(monkeypatch, page.host)
    session = ScriptedSession(replies)
    await session.start()
    out = tmp_path / "rows.jsonl"
    argv = ["--base-url", session.base_url, "--limit", str(limit), "--processes", "1", "--out", str(out)]
    try:
        with pytest.raises(SystemExit) as code:
            await asyncio.to_thread(evaluate.main, argv)
    finally:
        await session.stop()
        await page.server.close()
    return code.value.code, [json.loads(line) for line in out.read_text().splitlines()]


async def test_evaluation_fails_when_the_endpoint_refuses_the_caller(monkeypatch, tmp_path):
    code, rows = await _evaluate(monkeypatch, tmp_path, [401])

    assert code == 1 and rows[0]["aborted"] == "ModelCallFailed" and rows[0]["reward"] == 0.0


async def test_evaluation_scores_an_episode_and_shares_the_rollout_limits(monkeypatch, tmp_path):
    code, rows = await _evaluate(monkeypatch, tmp_path, [GOLDEN["episodes"][2]["replies"][0]])

    assert code == 0 and rows[0]["reward"] == 0.25 and rows[0]["stop_reason"] == "ABORT"
    assert os.environ[rollout_limits.SCOPE_ENV_VAR] == "browser-page-eval-7"


async def test_evaluation_fails_when_the_endpoint_refuses_every_first_request(monkeypatch, tmp_path):
    code, rows = await _evaluate(monkeypatch, tmp_path, [400])

    assert code == 1 and rows[0]["aborted"] == "ModelCallFailed"


def test_mobilegym_sandboxes_are_capped_at_96_live(monkeypatch):
    monkeypatch.delenv("MOBILEGYM_MAX_SANDBOXES", raising=False)
    assert mobilegym_agent.sandbox_spec().max_live == 96
    monkeypatch.setenv("MOBILEGYM_MAX_SANDBOXES", "128")
    assert mobilegym_agent.sandbox_spec().max_live == 128


@pytest.mark.parametrize("value", ["0", "-3", "many"])
async def test_preflight_refuses_a_sandbox_cap_below_one(monkeypatch, value):
    install_fake_e2b(monkeypatch, "127.0.0.1:1")
    monkeypatch.setenv("MOBILEGYM_MAX_SANDBOXES", value)
    with pytest.raises(ValueError, match="MOBILEGYM_MAX_SANDBOXES"):
        await mobilegym_agent.preflight(None)


@pytest.mark.parametrize(
    "concurrency, processes, tasks, expected",
    [(1, 4, 256, [1]), (10, 4, 256, [3, 3, 2, 2]), (96, 4, 256, [24] * 4), (96, 4, 2, [48, 48]), (3, 1, 256, [3])],
)
def test_evaluation_splits_exactly_the_requested_concurrency(concurrency, processes, tasks, expected):
    assert evaluate.split_concurrency(concurrency, processes, tasks) == expected


def test_evaluation_refuses_a_concurrency_below_one():
    with pytest.raises(SystemExit):
        evaluate.parse_args(["--base-url", "http://127.0.0.1:1", "--out", "x.jsonl", "--concurrency", "0"])
