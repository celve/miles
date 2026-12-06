"""The page server over HTTP against a local headless Chromium and the example's fixture pages.

Skips where Playwright or its Chromium is not installed, which includes the hosted CPU CI; run it
with ``pip install playwright && playwright install chromium-headless-shell``.
"""

import io
import sys

import pytest

pytest.importorskip("playwright")

import page_server  # noqa: E402
from aiohttp.test_utils import TestClient, TestServer  # noqa: E402
from PIL import Image  # noqa: E402
from playwright.async_api import Error as PlaywrightError  # noqa: E402
from playwright.async_api import async_playwright  # noqa: E402

from . import EXAMPLE_DIR  # noqa: E402

FIXTURES = EXAMPLE_DIR / "fixtures"
GLYPH_CHECK = (FIXTURES / "glyph_check.js").read_text()
MOBILE = {"viewport": {"width": 360, "height": 800}, "device_scale_factor": 3, "is_mobile": True, "has_touch": True}


def _url(name: str) -> str:
    return (FIXTURES / name).as_uri()


@pytest.fixture
async def browser():
    async with async_playwright() as playwright:
        try:
            browser = await playwright.chromium.launch(headless=True)
        except PlaywrightError as e:
            pytest.skip(f"Playwright's Chromium is not installed: {e}")
        yield browser
        await browser.close()


async def _client(browser, adapter=None):
    client = TestClient(TestServer(page_server.build_app(page_server.PageServer(browser, adapter))))
    await client.start_server()
    return client


@pytest.fixture
async def client(browser):
    client = await _client(browser)
    yield client
    await client.close()


async def _post(client, path, body, status=200):
    response = await client.post(path, json=body)
    payload = await response.json()
    assert response.status == status, payload
    return payload


async def _state(client):
    return (await _post(client, "/evaluate", {"expression": "window.__ENV__.getState()"}))["result"]


async def test_requests_before_reset_are_not_ready(client):
    health = await (await client.get("/health")).json()
    assert health["status"] == "ok" and health["page"] is None and health["adapter"] is None
    response = await client.get("/screenshot")
    assert response.status == 409
    assert (await response.json())["error"]["kind"] == "not_ready"
    assert (await _post(client, "/action", {"type": "back"}, 409))["error"]["kind"] == "not_ready"


async def test_cjk_page_screenshots_at_device_pixels_without_missing_glyphs(client):
    reset = await _post(client, "/reset", {"url": _url("cjk.html"), "locale": "zh-CN", **MOBILE})
    assert reset["title"] == "CJK fixture"
    response = await client.get("/screenshot")
    assert response.content_type == "image/png"
    assert Image.open(io.BytesIO(await response.read())).size == (1080, 2400)
    text = (await _post(client, "/evaluate", {"expression": "document.body.innerText"}))["result"]
    assert "简体中文" in text
    missing = (await _post(client, "/evaluate", {"expression": GLYPH_CHECK, "arg": text}))["result"]
    assert missing == []


@pytest.mark.skipif(sys.platform != "linux", reason="the canvas check detects .notdef only where Chromium draws it")
async def test_glyph_check_flags_a_character_no_font_covers(client):
    await _post(client, "/reset", {"url": _url("cjk.html")})
    garay = "\U00010D40"  # Unicode 16: no font in the template covers it
    assert (await _post(client, "/evaluate", {"expression": GLYPH_CHECK, "arg": f"中{garay}"}))["result"] == [garay]


async def test_reset_restores_the_initial_state(client):
    await _post(client, "/reset", {"url": _url("counter.html")})
    for _ in range(2):
        await _post(client, "/action", {"type": "click", "x": 100, "y": 50})
    assert (await _state(client))["count"] == 2
    assert (await _post(client, "/evaluate", {"expression": "localStorage.getItem('count')"}))["result"] == "2"
    await _post(client, "/reset", {"url": _url("counter.html")})
    assert (await _state(client))["count"] == 0


async def test_type_and_key_reach_the_page(client):
    await _post(client, "/reset", {"url": _url("counter.html")})
    await _post(client, "/action", {"type": "click", "x": 100, "y": 140})
    await _post(client, "/action", {"type": "type", "text": "你好 abc"})
    await _post(client, "/action", {"type": "key", "key": "Enter"})
    state = await _state(client)
    assert state["name"] == state["submitted"] == "你好 abc"
    error = await _post(client, "/action", {"type": "key", "key": "NoSuchKey"}, 422)
    assert error["error"]["kind"] == "invalid_action"


async def test_touch_gestures_reach_the_page_as_touch_events(client):
    await _post(client, "/reset", {"url": _url("touch.html"), **MOBILE})
    await _post(client, "/action", {"type": "tap", "x": 100, "y": 100})
    await _post(client, "/action", {"type": "long_press", "x": 100, "y": 100, "duration_ms": 600})
    await _post(client, "/action", {"type": "swipe", "x1": 300, "y1": 400, "x2": 60, "y2": 400, "duration_ms": 200})
    state = await _state(client)
    assert (state["taps"], state["longPresses"], state["touchStarts"]) == (1, 1, 3)
    assert len(state["swipes"]) == 1 and state["swipes"][0]["dx"] < -200


async def test_actions_the_page_cannot_take_are_invalid(client):
    await _post(client, "/reset", {"url": _url("touch.html")})
    assert (await _post(client, "/action", {"type": "tap", "x": 1, "y": 1}, 422))["error"]["kind"] == "invalid_action"
    outside = await _post(client, "/action", {"type": "click", "x": 2000, "y": 1}, 422)
    assert outside["error"]["kind"] == "invalid_action"
    assert (await _post(client, "/action", {"type": "fly"}, 400))["error"]["kind"] == "bad_request"
    response = await client.post("/action", data=b"{not json")
    assert response.status == 400


async def test_navigate_back_and_scroll(client):
    await _post(client, "/reset", {"url": _url("counter.html")})
    moved = await _post(client, "/action", {"type": "navigate", "url": _url("cjk.html")})
    assert moved["title"] == "CJK fixture"
    back = await _post(client, "/action", {"type": "back"})
    assert back["url"].endswith("counter.html")
    await _post(client, "/action", {"type": "scroll", "x": 10, "y": 10, "dy": 100})
    await _post(client, "/action", {"type": "wait", "ms": 10})


async def test_evaluate_reports_page_errors_and_timeouts(client):
    await _post(client, "/reset", {"url": _url("counter.html")})
    assert (await _post(client, "/evaluate", {"expression": "(a) => a.x * 2", "arg": {"x": 21}}))["result"] == 42
    thrown = await _post(client, "/evaluate", {"expression": "() => { throw new Error('boom') }"}, 422)
    assert thrown["error"]["kind"] == "page_error" and "boom" in thrown["error"]["message"]
    slow = await _post(client, "/evaluate", {"expression": "new Promise(() => {})", "timeout_ms": 100}, 504)
    assert slow["error"]["kind"] == "timeout"


async def test_init_scripts_run_before_the_page(client):
    await _post(
        client, "/reset", {"url": _url("counter.html"), "init_scripts": ["localStorage.setItem('count', '7')"]}
    )
    assert (await _state(client))["count"] == 7


async def test_a_crashed_page_is_a_browser_error_until_reset(client):
    await _post(client, "/reset", {"url": _url("counter.html")})
    await client.post("/action", json={"type": "navigate", "url": "chrome://crash"})
    assert (await _post(client, "/evaluate", {"expression": "1"}, 503))["error"]["kind"] == "browser_error"
    await _post(client, "/reset", {"url": _url("counter.html")})
    assert (await _state(client))["count"] == 0


async def test_failed_navigation_is_a_page_error(client):
    reset = await _post(client, "/reset", {"url": "http://127.0.0.1:9/", "timeout_ms": 5000}, 422)
    assert reset["error"]["kind"] == "page_error"


async def test_task_endpoints_need_an_adapter(client):
    await _post(client, "/reset", {"url": _url("counter.html")})
    assert (await _post(client, "/task/reward", {"task": {}}, 501))["error"]["kind"] == "no_adapter"


async def test_adapter_resets_and_rewards_the_task(browser):
    client = await _client(browser, page_server.load_adapter("counter_adapter"))
    try:
        health = await (await client.get("/health")).json()
        assert health["adapter"] == "counter_adapter"
        await _post(client, "/reset", {"url": _url("counter.html")})
        task = {"task": {"start": 4, "target": 5}}
        assert await _post(client, "/task/reset", task) == {"count": 4}
        assert (await _post(client, "/task/reward", task))["reward"] == 0.0
        await _post(client, "/action", {"type": "click", "x": 100, "y": 50})
        assert await _post(client, "/task/reward", task) == {"reward": 1.0, "count": 5}
        broken = await _post(client, "/task/reset", {"task": {}}, 500)
        assert broken["error"]["kind"] == "adapter_error" and "KeyError" in broken["error"]["message"]
    finally:
        await client.close()


def test_an_adapter_without_its_hooks_is_refused():
    with pytest.raises(RuntimeError, match="reset_task, reward"):
        page_server.load_adapter("protocol")
