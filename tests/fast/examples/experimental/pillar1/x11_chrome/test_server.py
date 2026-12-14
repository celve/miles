"""The guest server against a stand-in for Chrome's DevTools port."""

import asyncio
import json

import cdp
import pytest
import server
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer
from examples.experimental.pillar1.x11_chrome.session import _Client

SITE = "http://localhost:40056"


class FakeChrome:
    """``tabs`` as DevTools lists them; a tab with a ``dialog`` never answers a script, as a real one does not."""

    def __init__(self):
        self.tabs: list[dict] = []
        self.app = TestServer(web.Application())
        self.app.app.router.add_get("/json/list", self._list)
        self.app.app.router.add_get("/tab/{n}", self._tab)

    def show(self, url, *, text="", visible=True, ready=True, dialog=False):
        self.tabs.insert(0, {"url": url, "text": text, "visible": visible, "ready": ready, "dialog": dialog})

    async def _list(self, _):
        targets = [
            {"type": "page", "title": "", "url": t["url"], "webSocketDebuggerUrl": str(self.app.make_url(f"/tab/{n}"))}
            for n, t in enumerate(self.tabs)
        ]
        return web.json_response(targets)

    async def _tab(self, request):
        tab = self.tabs[int(request.match_info["n"])]
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        async for message in ws:
            if not tab["dialog"]:
                value = {"title": "", **{k: tab[k] for k in ("url", "text", "visible", "ready")}}
                await ws.send_json({"id": json.loads(message.data)["id"], "result": {"result": {"value": value}}})
            tab["ready"] = True
        return ws


@pytest.fixture
async def chrome(monkeypatch):
    chrome = FakeChrome()
    await chrome.app.start_server()
    monkeypatch.setattr(cdp, "DEBUG_URL", str(chrome.app.make_url("")).rstrip("/"))
    yield chrome
    await chrome.app.close()


@pytest.fixture
async def site(chrome, monkeypatch, tmp_path):
    """The client of a WebHarbor server whose run evidence lands in ``tmp_path``."""
    access_log = tmp_path / "site_access.jsonl"
    access_log.write_text(json.dumps({"ts": 1.0, "path": "/", "query": ""}) + "\n")
    monkeypatch.setattr(server, "AGENT_DIR", tmp_path / "agent")
    monkeypatch.setattr(server, "ACCESS_LOG", access_log)
    monkeypatch.setattr(server, "SETTLE_S", 0)
    monkeypatch.setattr(server, "DIALOG_TIMEOUT_S", 0.1)
    monkeypatch.setattr(server, "x11_screenshot", _png)
    async with ClientSession() as http:
        app = TestServer(server.build_app(server.WebHarbor(http, f"{SITE}/")))
        await app.start_server()
        client = _Client(str(app.make_url("")))
        yield client
        await client.aclose()
        await app.close()


async def _png():
    return b"png"


def _contents(tmp_path):
    steps = json.loads((tmp_path / "agent/trajectory.json").read_text())["steps"]
    return [result["content"] for step in steps for result in step["observation"]["results"]]


async def test_an_observation_records_the_tab_on_screen_once_it_has_loaded(chrome, site, tmp_path):
    chrome.show(f"{SITE}/", text="home")
    assert await site.observe(None, {}) == b"png"
    chrome.show(f"{SITE}/", text="behind", visible=False)
    chrome.tabs[1]["ready"] = False
    await site.observe("key", {"key": "Return"})
    await site.finish("done")
    assert [c.rpartition("\n")[2] for c in _contents(tmp_path)] == ["home", "home"]


async def test_a_javascript_dialog_does_not_hang_the_observation(chrome, site, tmp_path):
    chrome.show(f"{SITE}/", dialog=True)
    async with asyncio.timeout(5):
        await site.observe("click", {"x": 1, "y": 2})
    await site.finish(None)
    assert _contents(tmp_path) == [f"Page URL: {SITE}/\nPage Title: \n- document [ref=e1]:\n"]


async def test_a_closed_browser_leaves_the_last_page_to_judge(chrome, site, tmp_path):
    chrome.show(f"{SITE}/", text="home")
    await site.observe(None, {})
    await chrome.app.close()
    assert await site.observe("key", {"key": "ctrl+w"}) == b"png"
    assert await site.finish("done") == {"steps": 2}
    assert _contents(tmp_path)[1].endswith("home")


async def test_a_failed_screenshot_is_an_error_not_an_image(chrome, site, monkeypatch):
    async def broken():
        raise server.ApiError("internal", "no X11 screenshot")

    chrome.show(f"{SITE}/")
    monkeypatch.setattr(server, "x11_screenshot", broken)
    with pytest.raises(Exception, match="no X11 screenshot"):
        await site.observe(None, {})


async def test_mobilegym_hooks_run_on_the_app_page_until_it_closes(chrome):
    class Adapter:
        async def reset_task(self, page, task):
            return {"task": task, "url": (await page.evaluate("state"))["url"]}

        async def reward(self, page, task):
            raise KeyError("missing state")

    chrome.show("http://localhost/")
    async with ClientSession() as http:
        family = server.MobileGym(http, "http://localhost/")
        family.page, family.adapter = cdp.Page(await cdp.connect(http, (await cdp.list_tabs(http))[0])), Adapter()
        app = TestServer(server.build_app(family))
        await app.start_server()
        client = _Client(str(app.make_url("")))
        assert await client.task_reset({"id": "t"}) == {"task": {"id": "t"}, "url": "http://localhost/"}
        with pytest.raises(Exception, match="missing state"):
            await client.task_reward({"id": "t"})
        await family.page.connection.close()
        with pytest.raises(Exception, match="window is closed"):
            await client.task_reward({"id": "t"})
        await client.aclose()
        await app.close()


async def test_mobilegym_snapshots_carry_the_frame_step_and_judged_episode(chrome, monkeypatch):
    class Adapter:
        async def reset_task(self, page, task):
            return {}

        async def reward(self, page, task):
            return {"reward": 1.0}

        async def snapshot(self, page, *, start=False):
            return {"state": {"apps": {}, "os": {"start": start}}, "route": {}}

    monkeypatch.setattr(server, "SETTLE_S", 0)
    monkeypatch.setattr(server, "x11_screenshot", _png)
    chrome.show("http://localhost/")
    async with ClientSession() as http:
        family = server.MobileGym(http, "http://localhost/")
        family.page, family.adapter = cdp.Page(await cdp.connect(http, (await cdp.list_tabs(http))[0])), Adapter()
        app = TestServer(server.build_app(family))
        await app.start_server()
        client = _Client(str(app.make_url("")))
        await client.task_reset({"task_id": "t"})
        await client.observe(None, {})
        await client.observe("click", {"x": 1, "y": 2})
        await client.observe("key", {"key": "Return"})
        now = await client.snapshot()
        assert (now["frame"], now["step"], now["episode"], now["state"]["os"]) == (2, 2, None, {"start": False})
        episode = {"stop_reason": "COMPLETE", "steps": 2, "answer": None}
        await client.task_reward({"task_id": "t", "episode": episode})
        assert (await client.snapshot())["episode"] == episode
        start = await client.snapshot(start=True)
        assert (start["frame"], start["step"], start["episode"], start["state"]["os"]) == (
            None,
            0,
            None,
            {"start": True},
        )
        await client.task_reset({"task_id": "t"})
        again = await client.snapshot()
        assert (again["frame"], again["step"], again["episode"]) == (None, 0, None)
        with pytest.raises(Exception, match="start must be a boolean"):
            await client._json("POST", "/snapshot", {"start": "yes"})
        await client.aclose()
        await app.close()
