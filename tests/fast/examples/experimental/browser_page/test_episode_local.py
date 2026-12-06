"""A full episode on the local provider: the real page server, a local headless Chromium and counter_adapter.

Skips where Playwright's Chromium is not installed, which includes the hosted CPU CI, as ``test_page_server.py``.
"""

import base64
import struct

import psutil
import pytest

pytest.importorskip("playwright")

from examples.experimental.browser_page.fixtures import counter_recipe  # noqa: E402
from examples.experimental.browser_page.sandbox import SERVER_SCRIPT  # noqa: E402
from playwright.async_api import Error as PlaywrightError  # noqa: E402
from playwright.async_api import async_playwright  # noqa: E402

from miles.rollout.agentic.agent_function import call_agent_function  # noqa: E402
from miles.rollout.agentic.errors import InfraAbort  # noqa: E402

from . import EXAMPLE_DIR  # noqa: E402
from .fakes import ScriptedSession  # noqa: E402

FIXTURES = EXAMPLE_DIR / "fixtures"
PROMPT = [{"role": "user", "content": "Tap the +1 button until the counter reads 2, then reply done."}]


@pytest.fixture(autouse=True)
async def chromium():
    async with async_playwright() as playwright:
        try:
            browser = await playwright.chromium.launch(headless=True)
        except PlaywrightError as e:
            if "Executable doesn't exist" not in str(e):
                raise
            pytest.skip(f"Playwright's Chromium is not installed: {e}")
        await browser.close()


def _metadata(task: dict) -> dict:
    sandbox = {"provider": "local", "adapter": "counter_adapter", "adapter_dir": str(FIXTURES)}
    return {"url": (FIXTURES / "counter.html").as_uri(), "task": task, "sandbox": sandbox}


async def _episode(script, task, mode):
    session = ScriptedSession(script)
    await session.start()
    try:
        return (
            await call_agent_function(
                counter_recipe.run,
                mode=mode,
                base_url=session.base_url,
                prompt=PROMPT,
                request_kwargs={"temperature": 1.0},
                metadata=_metadata(task),
            ),
            session,
        )
    finally:
        await session.stop()


def _png_size(data_url: str) -> tuple[int, int]:
    png = base64.b64decode(data_url.split(",", 1)[1])
    return struct.unpack(">II", png[16:24])


async def test_full_episode_in_an_agent_process_returns_the_adapter_reward():
    result, session = await _episode(["tap 100 50", "tap 100 50", "done"], {"start": 0, "target": 2}, "subproc")

    assert result["reward"] == 1.0 and result["exit_status"] == "done"
    assert result["browser_page"]["reward_report"] == {"reward": 1.0, "count": 2}
    assert all(r["temperature"] == 1.0 for r in session.requests)
    latest = session.requests[-1]["messages"][-1]["content"][0]["image_url"]["url"]
    assert _png_size(latest) == (360, 800)
    assert not _page_servers()


async def test_adapter_error_aborts_across_the_agent_process():
    with pytest.raises(InfraAbort) as caught:
        await _episode(["tap 100 50", "done"], {"start": 0}, "subproc")

    assert caught.value.exit_status == "BrowserPageServerError" and "adapter_error" in str(caught.value)
    assert not _page_servers()


async def test_killed_page_server_aborts():
    async def kill_the_server():
        (server,) = _page_servers()
        server.kill()
        server.wait(10)
        return "tap 100 50"

    with pytest.raises(InfraAbort) as caught:
        await _episode(["tap 100 50", kill_the_server], {"start": 0, "target": 2}, "inline")

    assert caught.value.exit_status == "BrowserPageUnreachable"


def _page_servers() -> list[psutil.Process]:
    return [
        p
        for p in psutil.Process().children(recursive=True)
        if str(SERVER_SCRIPT) in " ".join(p.cmdline()) and p.status() != psutil.STATUS_ZOMBIE
    ]
