"""The guest's adapter with the browser driver stood in for, as the X11 MobileGym template runs it (no Playwright).

A start patch runs on the guest's own DevTools page against scripted replies: the reply to the readiness check, then
the patch's."""

import importlib.util
import json
import sys

import cdp
import pytest
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer
from examples.experimental.browser_page.recipes.mobilegym import mobilegym_template

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("playwright") is not None, reason="the stand-in is installed only without Playwright"
)

READY = {"result": {"result": {"type": "boolean", "value": True}}}
THREW = {
    "result": {"result": {}, "exceptionDetails": {"text": "Uncaught", "exception": {"description": "TypeError: x"}}}
}
REFUSED = {"error": {"code": -32000, "message": "Execution context was destroyed."}}
APPLIED = {"result": {"result": {"type": "undefined"}}}
RECORD = {"task_id": "t", "patches": [{"apps": {"notes": {"pinned": True}}}]}


@pytest.fixture
def guest_adapter(monkeypatch):
    monkeypatch.syspath_prepend(str(mobilegym_template.HERE))
    names = ("playwright", "playwright.async_api", "mobilegym_adapter", "mobilegym_synth", "mobilegym_page")
    saved = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    import mobilegym_page

    yield mobilegym_page.load_adapter()
    for name in names:
        sys.modules.pop(name, None)
    sys.modules.update(saved)


async def patch_on_guest_page(adapter, *replies):
    """Run ``after_setup`` on a real ``cdp.Page`` whose DevTools socket answers with ``replies`` in turn."""

    async def tab(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        answers = iter(replies)
        async for message in ws:
            if (answer := next(answers)) is not None:  # None: the page never answers
                await ws.send_json({"id": json.loads(message.data)["id"], **answer})
        return ws

    app = web.Application()
    app.router.add_get("/tab", tab)
    server = TestServer(app)
    await server.start_server()

    class Env:
        async def get_observation(self):
            return "re-read"

    try:
        async with ClientSession() as http:
            env = Env()
            env.page = cdp.Page(
                await cdp.connect(http, {"url": "", "webSocketDebuggerUrl": str(server.make_url("/tab"))})
            )
            try:
                return await adapter.mobilegym_synth.after_setup(env, None, RECORD, "initial")
            finally:
                await env.page.connection.close()
    finally:
        await server.close()


async def test_a_start_patch_applies_through_the_guest_page(guest_adapter):
    assert await patch_on_guest_page(guest_adapter, READY, APPLIED) == ("re-read", {})


async def test_a_patch_that_throws_is_the_records_fault_and_a_refused_command_is_not(guest_adapter):
    with pytest.raises(guest_adapter.mobilegym_synth.InvalidRecord, match="start patch 0 threw"):
        await patch_on_guest_page(guest_adapter, READY, THREW)
    with pytest.raises(cdp.CdpError, match="Execution context was destroyed") as refused:
        await patch_on_guest_page(guest_adapter, READY, REFUSED)
    assert not isinstance(refused.value, guest_adapter.mobilegym_synth.InvalidRecord)


async def test_a_patch_the_page_never_answers_is_a_timeout_not_the_records_fault(guest_adapter, monkeypatch):
    real_call = cdp.Connection.call
    monkeypatch.setattr(
        cdp.Connection, "call", lambda self, method, timeout_s=30.0, **p: real_call(self, method, 0.2, **p)
    )
    with pytest.raises(TimeoutError) as unanswered:
        await patch_on_guest_page(guest_adapter, READY, None)
    assert not isinstance(unanswered.value, guest_adapter.mobilegym_synth.InvalidRecord)
