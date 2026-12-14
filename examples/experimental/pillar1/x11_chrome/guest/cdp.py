"""Chrome's DevTools protocol over aiohttp, for the grader's reads; the agent's screenshots and input are X11's.

``open_tab`` attaches to one page for the length of a read. ``Page`` is the attached page with the few methods MobileGym's
reset and judge call on a browser page, under the names and calling conventions they use.
"""

import asyncio
import base64
import contextlib
import itertools
import json
import time
from collections.abc import AsyncIterator

import aiohttp

DEBUG_URL = "http://127.0.0.1:9222"
POLL_S = 0.05


class CdpError(Exception):
    """Chrome refused a command, or the script it ran threw."""


class ScriptError(CdpError):
    """The script the page ran threw; any other refusal is the browser's, not the script's."""


class CdpClosed(Exception):
    """The page or the browser is gone."""


class Connection:
    def __init__(self, ws: aiohttp.ClientWebSocketResponse):
        self._ws = ws
        self._ids = itertools.count(1)
        self._pending: dict[int, asyncio.Future] = {}
        self._reader = asyncio.create_task(self._read())

    @property
    def closed(self) -> bool:
        return self._reader.done()

    async def _read(self) -> None:
        try:
            async for message in self._ws:
                reply = json.loads(message.data)
                if reply.get("method") == "Inspector.targetCrashed":
                    break
                if (future := self._pending.pop(reply.get("id"), None)) and not future.done():
                    future.set_result(reply)
        finally:
            for future in self._pending.values():
                if not future.done():
                    future.set_exception(CdpClosed("the page's DevTools connection closed"))
            self._pending.clear()

    async def call(self, method: str, timeout_s: float = 30.0, **params) -> dict:
        if self.closed:
            raise CdpClosed("the page's DevTools connection closed")
        n = next(self._ids)
        future = self._pending[n] = asyncio.get_running_loop().create_future()
        try:
            await self._ws.send_json({"id": n, "method": method, "params": params})
            reply = await asyncio.wait_for(future, timeout_s)
        except ConnectionError as e:
            raise CdpClosed(str(e)) from e
        finally:
            self._pending.pop(n, None)
        if "error" in reply:
            raise CdpError(f"{method}: {reply['error'].get('message')}")
        return reply["result"]

    async def evaluate(self, expression: str, timeout_s: float = 30.0):
        result = await self.call(
            "Runtime.evaluate", timeout_s, expression=expression, returnByValue=True, awaitPromise=True
        )
        if details := result.get("exceptionDetails"):
            raise ScriptError((details.get("exception") or {}).get("description") or details.get("text"))
        return result["result"].get("value")

    async def close(self) -> None:
        await self._ws.close()
        self._reader.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._reader


async def list_tabs(http: aiohttp.ClientSession) -> list[dict]:
    """Chrome's pages, the most recently used first; raises ``CdpClosed`` when no browser answers."""
    try:
        async with http.get(f"{DEBUG_URL}/json/list", timeout=aiohttp.ClientTimeout(total=5)) as response:
            targets = await response.json(content_type=None)
    except (aiohttp.ClientError, TimeoutError) as e:
        raise CdpClosed(f"no browser answers on {DEBUG_URL}: {e!r}") from e
    return [
        t for t in targets if t["type"] == "page" and not t["url"].startswith(("devtools://", "chrome-extension://"))
    ]


async def connect(http: aiohttp.ClientSession, tab: dict) -> Connection:
    try:
        return Connection(await http.ws_connect(tab["webSocketDebuggerUrl"], max_msg_size=0))
    except aiohttp.ClientError as e:
        raise CdpClosed(f"cannot attach to {tab['url']}: {e!r}") from e


@contextlib.asynccontextmanager
async def open_tab(http: aiohttp.ClientSession, tab: dict) -> AsyncIterator[Connection]:
    connection = await connect(http, tab)
    try:
        yield connection
    finally:
        await connection.close()


class Context:
    """The page's browser context, as far as the recipe asks: granting the clipboard permissions."""

    _NAMES = {"clipboard-read": "clipboardReadWrite", "clipboard-write": "clipboardSanitizedWrite"}

    def __init__(self, connection: Connection):
        self._connection = connection

    async def grant_permissions(self, permissions: list[str]) -> None:
        await self._connection.call("Browser.grantPermissions", permissions=[self._NAMES[p] for p in permissions])


class Page:
    def __init__(self, connection: Connection):
        self.connection = connection
        self.context = Context(connection)

    def is_closed(self) -> bool:
        return self.connection.closed

    async def evaluate(self, expression: str, arg=None, *, timeout_s: float = 120.0):
        """``expression``'s value, or its result when it is a function, called with ``arg``; promises are awaited."""
        call = f"(async () => {{ const v = ({expression}\n); return typeof v === 'function' ? await v({json.dumps(arg)}) : v; }})()"
        return await self.connection.evaluate(call, timeout_s)

    async def wait_for_function(self, expression: str, *, timeout: float = 30000) -> None:
        deadline = time.monotonic() + timeout / 1000
        while True:
            with contextlib.suppress(CdpError):  # the document is being replaced
                if await self.evaluate(expression):
                    return
            if time.monotonic() > deadline:
                raise TimeoutError(f"not true within {timeout} ms: {expression[:200]}")
            await asyncio.sleep(POLL_S)

    async def wait_for_load_state(self, state: str = "load", *, timeout: float = 30000) -> None:
        ready = {"load": "document.readyState === 'complete'", "domcontentloaded": "document.readyState !== 'loading'"}
        await self.wait_for_function(f"() => {ready[state]}", timeout=timeout)

    async def goto(self, url: str, *, wait_until: str = "load", timeout: float = 30000) -> None:
        with contextlib.suppress(CdpError):
            await self.evaluate("() => { window.__leaving = true; }")
        result = await self.connection.call("Page.navigate", timeout / 1000, url=url)
        if error := result.get("errorText"):
            raise CdpError(f"{url}: {error}")
        await self.wait_for_function("() => !window.__leaving", timeout=timeout)
        await self.wait_for_load_state(wait_until, timeout=timeout)

    async def screenshot(self, *, type: str = "png", quality: int | None = None) -> bytes:
        options = {"format": type} if quality is None else {"format": type, "quality": quality}
        return base64.b64decode((await self.connection.call("Page.captureScreenshot", **options))["data"])
