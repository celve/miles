"""The guest server of an X11 Chrome sandbox: screenshots of the X11 display, and what the family's verifier reads.

It sends Chrome no input: the agent acts through xdotool. Answers and errors follow the browser-page server's wire
contract (``protocol.py``), so ``page_client.PageClient`` speaks to it.

    python3 server.py <webharbor|mobilegym> --start-url http://localhost:40056/ [--port 8000]
"""

import argparse
import asyncio
import contextlib
import json
import logging
import os
import time
from pathlib import Path

import aiohttp
import cdp
from aiohttp import web
from evidence import Evidence
from protocol import ApiError, parse_task

logger = logging.getLogger("x11-chrome")

AGENT_DIR = Path("/logs/agent")
ACCESS_LOG = Path("/var/log/site_access.jsonl")
SETTLE_S = 0.8
LOAD_TIMEOUT_S = 15.0
# A page showing a JavaScript dialog answers no script until the agent closes the dialog.
DIALOG_TIMEOUT_S = 2.0
# Boxes are in X11 screen pixels, the space of the agent's clicks: the page starts below Chrome's toolbar.
TAB_STATE = """(() => {
  const top = screenY + outerHeight - innerHeight, focused = document.activeElement
  const selector = e => e.tagName.toLowerCase() + ['type', 'name', 'href']
    .filter(k => e.hasAttribute(k)).map(k => `[${k}="${e.getAttribute(k)}"]`).join('')
  const controls = document.querySelectorAll('a, button, input[type=submit], summary, [role=button]')
  return {
    visible: document.visibilityState === 'visible', ready: document.readyState === 'complete',
    url: location.href, title: document.title, text: document.body ? document.body.innerText : '',
    focus: focused && focused !== document.body ? selector(focused) : null,
    controls: [...controls].map(e => {
      const r = e.getBoundingClientRect()
      return {
        selector: selector(e),
        label: (e.innerText || e.value || e.getAttribute('aria-label') || '').trim().slice(0, 200),
        box: [screenX + r.left, top + r.top, screenX + r.right, top + r.bottom],
      }
    }),
  }
})()"""


async def x11_screenshot() -> bytes:
    process = await asyncio.create_subprocess_exec(
        *("import", "-silent", "-window", "root", "png:-"),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    png, stderr = await process.communicate()
    if process.returncode or not png:
        raise ApiError("internal", f"no X11 screenshot: {stderr.decode(errors='replace')[-500:]}")
    return png


class WebHarbor:
    """Records each observation as the evidence WebHarbor's ``test.sh`` judges."""

    def __init__(self, http: aiohttp.ClientSession, start_url: str):
        self.http, self.start_url = http, start_url
        self.evidence = Evidence(AGENT_DIR, ACCESS_LOG, start_url)
        self.last = {"url": start_url, "title": "", "text": ""}

    async def open(self) -> None:
        async with asyncio.timeout(120):
            while True:
                with contextlib.suppress(cdp.CdpClosed):
                    if (tab := await self.shown_tab()) and tab["ready"] and tab["url"] == self.start_url:
                        return
                await asyncio.sleep(0.2)

    async def health(self) -> dict:
        return {"page": {"url": (await self.shown_tab() or self.last)["url"]}}

    async def shown_tab(self) -> dict | None:
        """The tab the agent sees, None when every tab is closed or the browser has quit."""
        for tab in await cdp.list_tabs(self.http):
            try:
                async with cdp.open_tab(self.http, tab) as page:
                    state = await page.evaluate(TAB_STATE, DIALOG_TIMEOUT_S)
            except TimeoutError:
                return {"url": tab["url"], "title": tab["title"], "text": "", "ready": True}
            except (cdp.CdpClosed, cdp.CdpError):
                continue
            if state["visible"]:
                return state
        return None

    async def observe(self, name: str | None, args: dict) -> bytes:
        if name is not None:
            await asyncio.sleep(SETTLE_S)
        deadline = time.monotonic() + LOAD_TIMEOUT_S
        with contextlib.suppress(cdp.CdpClosed):  # the agent may close the browser; the site is still judged
            while True:
                if tab := await self.shown_tab():
                    self.last = tab
                if not tab or tab["ready"] or time.monotonic() > deadline:
                    break
                await asyncio.sleep(0.2)
        png = await x11_screenshot()
        self.evidence.record(name, args, tab=self.last, png=png, now=time.time())
        return png

    async def finish(self, answer: str | None) -> dict:
        self.evidence.finish(answer)
        return {"steps": len(self.evidence.steps)}


class MobileGym:
    """Emulates the phone on the page and runs MobileGym's own reset and judge on it.

    Since the last reset it counts ``frame``, the index of the last screenshot ``observe`` took, and ``step``, the
    actions observed; ``episode`` is the stop reason, steps and answer the last reward request was judged with."""

    def __init__(self, http: aiohttp.ClientSession, start_url: str):
        self.http, self.start_url = http, start_url
        self.page: cdp.Page | None = None
        self.frame: int | None = None
        self.step = 0
        self.episode: dict | None = None

    async def open(self) -> None:
        import mobilegym_page

        async with asyncio.timeout(120):
            while True:
                with contextlib.suppress(cdp.CdpClosed):
                    if tabs := await cdp.list_tabs(self.http):
                        break
                await asyncio.sleep(0.2)
            self.page = cdp.Page(await cdp.connect(self.http, tabs[0]))
            await mobilegym_page.emulate_phone(self.page)
            await self.page.goto(self.start_url)
        self.adapter = mobilegym_page.load_adapter()

    def _page(self) -> cdp.Page:
        if self.page is None or self.page.is_closed():
            raise ApiError("browser_error", "the app's window is closed")
        return self.page

    async def health(self) -> dict:
        return {"page": {"url": await self._page().evaluate("location.href")}}

    async def observe(self, name: str | None, args: dict) -> bytes:
        if name is not None:
            await asyncio.sleep(SETTLE_S)
        png = await x11_screenshot()
        self.frame = 0 if self.frame is None else self.frame + 1
        self.step += name is not None
        return png

    async def task(self, hook: str, task) -> dict:
        run = {"reset": self.adapter.reset_task, "reward": self.adapter.reward}[hook]
        if hook == "reset":
            self.frame, self.step, self.episode = None, 0, None
        result = await self._adapter_call(hook, run, task)
        if hook == "reward":
            self.episode = task["episode"]
        return result

    async def snapshot(self, start: bool) -> dict:
        """The state and route the judge reads (at reset for ``start``, else what it judged, else now), with the counters."""
        snap = await self._adapter_call("snapshot", lambda page: self.adapter.snapshot(page, start=start))
        if start:
            return {**snap, "frame": None, "step": 0, "episode": None}
        return {**snap, "frame": self.frame, "step": self.step, "episode": self.episode}

    async def _adapter_call(self, name: str, run, *args):
        page = self._page()
        try:
            return await run(page, *args)
        except Exception as e:
            logger.exception("%s failed", name)
            kind = "browser_error" if page.is_closed() else "adapter_error"
            raise ApiError(kind, f"{name} raised {type(e).__name__}: {e}") from e


FAMILIES = {"webharbor": WebHarbor, "mobilegym": MobileGym}


def build_app(family) -> web.Application:
    lock = asyncio.Lock()

    def endpoint(handler, *, compress: bool = False):
        async def wrapped(request: web.Request) -> web.Response:
            try:
                body = await request.json() if request.can_read_body else {}
                async with lock:
                    result = await handler(body)
                if isinstance(result, bytes):
                    return web.Response(body=result, content_type="image/png")
                response = web.Response(text=json.dumps(result, allow_nan=False), content_type="application/json")
                if compress:
                    response.enable_compression()
                return response
            except ApiError as e:
                return web.json_response(e.body(), status=e.status)
            except Exception as e:
                logger.exception("%s failed", request.path)
                error = ApiError("internal", f"{type(e).__name__}: {e}")
                return web.json_response(error.body(), status=error.status)

        return wrapped

    app = web.Application(client_max_size=16 * 1024**2)
    app.router.add_get("/health", endpoint(lambda _: family.health()))
    app.router.add_get("/screenshot", endpoint(lambda _: x11_screenshot()))
    app.router.add_post("/observe", endpoint(lambda body: family.observe(body.get("name"), body.get("args") or {})))
    if isinstance(family, WebHarbor):
        app.router.add_post("/finish", endpoint(lambda body: family.finish(body.get("answer"))))
    else:
        app.router.add_post("/task/reset", endpoint(lambda body: family.task("reset", parse_task(body))))
        app.router.add_post("/task/reward", endpoint(lambda body: family.task("reward", parse_task(body))))
        app.router.add_post("/snapshot", endpoint(lambda body: family.snapshot(_start(body)), compress=True))
    return app


def _start(body: dict) -> bool:
    start = body.get("start", False)
    if not isinstance(start, bool):
        raise ApiError("bad_request", f"start must be a boolean, not {start!r}")
    return start


async def serve(args: argparse.Namespace) -> None:
    async with aiohttp.ClientSession() as http:
        family = FAMILIES[args.family](http, args.start_url)
        await family.open()
        runner = web.AppRunner(build_app(family))
        await runner.setup()
        await web.TCPSite(runner, "0.0.0.0", args.port).start()
        await asyncio.Event().wait()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("family", choices=FAMILIES)
    parser.add_argument("--start-url", required=True)
    parser.add_argument("--port", type=int, default=8000)
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
    asyncio.run(serve(parser.parse_args()))


if __name__ == "__main__":
    main()
