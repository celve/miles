"""Browser-page server: one headless Chromium page per sandbox, driven over HTTP.

Runs inside the browser-page sandbox template (``../template``) and, for tests, on any host with
Playwright's Chromium. The HTTP contract is documented in ``../README.md``.

    python page_server.py --port 8000 [--adapter my_recipe.adapter]
"""

import argparse
import asyncio
import importlib
import json
import logging
import math
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from actions import run_action
from aiohttp import web
from playwright.async_api import Browser, BrowserContext, CDPSession
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page
from playwright.async_api import TimeoutError as PlaywrightTimeoutError
from playwright.async_api import async_playwright
from protocol import ApiError, ResetOptions, parse_action, parse_evaluate, parse_reset, parse_task

logger = logging.getLogger("page_server")

ADAPTER_ENV = "BROWSER_PAGE_ADAPTER"
# Chromium's default /dev/shm use can exhaust a small microVM's shm and crash the renderer
_CHROMIUM_ARGS = ["--disable-dev-shm-usage"]


@dataclass(frozen=True)
class Adapter:
    """A recipe's task hooks: ``async reset_task(page, task) -> dict`` and ``async reward(page, task) -> dict``."""

    name: str
    reset_task: Callable[[Page, Any], Awaitable[dict]]
    reward: Callable[[Page, Any], Awaitable[dict]]


def load_adapter(module_path: str | None) -> Adapter | None:
    if not module_path:
        return None
    module = importlib.import_module(module_path)
    missing = [name for name in ("reset_task", "reward") if not callable(vars(module).get(name))]
    if missing:
        raise RuntimeError(f"adapter {module_path} lacks {', '.join(missing)}")
    return Adapter(name=module_path, reset_task=module.reset_task, reward=module.reward)


@dataclass
class _Session:
    context: BrowserContext
    page: Page
    cdp: CDPSession
    options: ResetOptions
    crashed: bool = False


class PageServer:
    """Owns the browser and the one live context; every request runs under one lock."""

    def __init__(self, browser: Browser, adapter: Adapter | None):
        self._browser = browser
        self._adapter = adapter
        self._session: _Session | None = None
        self._lock = asyncio.Lock()

    def _require_session(self) -> _Session:
        if not self._browser.is_connected():
            raise ApiError("browser_error", "the browser has disconnected")
        if self._session is None:
            raise ApiError("not_ready", "no page yet: POST /reset first")
        if self._session.crashed or self._session.page.is_closed():
            raise ApiError("browser_error", "the page has crashed or closed: POST /reset for a new one")
        return self._session

    async def health(self) -> dict:
        if not self._browser.is_connected():
            raise ApiError("browser_error", "the browser has disconnected")
        page = None if self._session is None else {"url": self._session.page.url}
        return {
            "status": "ok",
            "browser_version": self._browser.version,
            "adapter": self._adapter and self._adapter.name,
            "page": page,
        }

    async def reset(self, options: ResetOptions) -> dict:
        if self._session is not None:
            old, self._session = self._session, None
            await old.context.close()
        context = await self._browser.new_context(**options.context_kwargs())
        try:
            session = await self._open_page(context, options)
        except BaseException:
            await _close_quietly(context)
            raise
        self._session = session
        return await self._page_info(session.page)

    @staticmethod
    async def _open_page(context: BrowserContext, options: ResetOptions) -> _Session:
        for script in options.init_scripts:
            await context.add_init_script(script)
        page = await context.new_page()
        cdp = await context.new_cdp_session(page)
        session = _Session(context=context, page=page, cdp=cdp, options=options)
        page.on("crash", lambda _: setattr(session, "crashed", True))
        await page.goto(options.url, wait_until=options.wait_until, timeout=options.timeout_ms)
        return session

    async def screenshot(self) -> bytes:
        return await self._require_session().page.screenshot(type="png")

    async def action(self, body: Any) -> dict:
        session = self._require_session()
        action = parse_action(body)
        await run_action(
            session.page,
            session.cdp,
            has_touch=session.options.has_touch,
            action=action,
            timeout_ms=session.options.timeout_ms,
        )
        return await self._page_info(session.page)

    async def evaluate(self, body: Any) -> dict:
        page = self._require_session().page
        expression, arg, timeout_ms = parse_evaluate(body)
        try:
            result = await asyncio.wait_for(page.evaluate(expression, arg), timeout_ms / 1000)
        except TimeoutError as e:
            raise ApiError("timeout", f"evaluate did not finish in {timeout_ms} ms") from e
        return {"result": result}

    async def task(self, hook: str, body: Any) -> dict:
        page = self._require_session().page
        task = parse_task(body)
        if self._adapter is None:
            raise ApiError("no_adapter", f"this server runs no adapter (set {ADAPTER_ENV} or --adapter)")
        try:
            hook_fn = self._adapter.reward if hook == "reward" else self._adapter.reset_task
            result = await hook_fn(page, task)
        except ApiError:
            raise
        except PlaywrightError as e:
            raise _classify(self, e, default_kind="adapter_error") from e
        except Exception as e:
            logger.exception("adapter %s failed", hook)
            raise ApiError("adapter_error", f"{self._adapter.name}.{hook} raised {type(e).__name__}: {e}") from e
        if not isinstance(result, dict):
            raise ApiError(
                "adapter_error", f"{self._adapter.name}.{hook} returned {type(result).__name__}, not a dict"
            )
        if hook == "reward" and not _is_number(result.get("reward")):
            raise ApiError("adapter_error", f"{self._adapter.name}.reward returned no finite numeric reward")
        return result

    async def close(self) -> None:
        if self._session is not None:
            await self._session.context.close()

    @staticmethod
    async def _page_info(page: Page) -> dict:
        return {"url": page.url, "title": await page.title()}


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


async def _close_quietly(context: BrowserContext) -> None:
    try:
        await context.close()
    except PlaywrightError:
        logger.exception("closing a context after a failed reset")


def _classify(server: PageServer, error: PlaywrightError, *, default_kind: str) -> ApiError:
    if isinstance(error, PlaywrightTimeoutError):
        return ApiError("timeout", str(error))
    try:
        server._require_session()
    except ApiError as gone:
        if gone.kind == "browser_error":
            return gone
    return ApiError(default_kind, str(error))


async def _json_body(request: web.Request) -> Any:
    try:
        return await request.json()
    except json.JSONDecodeError as e:
        raise ApiError("bad_request", f"body is not JSON: {e}") from e


def _strict_json(result: Any, kind: str) -> str:
    try:
        return json.dumps(result, allow_nan=False)
    except (TypeError, ValueError) as e:
        raise ApiError(kind, f"the result has no JSON form: {e}") from e


def build_app(server: PageServer) -> web.Application:
    # unencodable_kind names whose fault a result JSON cannot carry is: the page's, or the adapter's
    def endpoint(handler, *, takes_body: bool = True, unencodable_kind: str = "internal"):
        async def wrapped(request: web.Request) -> web.StreamResponse:
            try:
                body = await _json_body(request) if takes_body else None
                async with server._lock:
                    try:
                        result = await (handler(body) if takes_body else handler())
                    except PlaywrightError as e:
                        raise _classify(server, e, default_kind="page_error") from e
                    if isinstance(result, bytes):
                        return web.Response(body=result, content_type="image/png")
                    payload = _strict_json(result, unencodable_kind)
            except ApiError as e:
                return web.json_response(e.body(), status=e.status)
            except Exception as e:
                logger.exception("internal error on %s", request.path)
                error = ApiError("internal", f"{type(e).__name__}: {e}")
                return web.json_response(error.body(), status=error.status)
            return web.Response(text=payload, content_type="application/json")

        return wrapped

    app = web.Application(client_max_size=16 * 1024**2)
    app.router.add_get("/health", endpoint(server.health, takes_body=False))
    app.router.add_post("/reset", endpoint(lambda body: server.reset(parse_reset(body))))
    app.router.add_get("/screenshot", endpoint(server.screenshot, takes_body=False))
    app.router.add_post("/action", endpoint(server.action))
    app.router.add_post("/evaluate", endpoint(server.evaluate, unencodable_kind="page_error"))
    app.router.add_post(
        "/task/reset", endpoint(lambda body: server.task("reset_task", body), unencodable_kind="adapter_error")
    )
    app.router.add_post(
        "/task/reward", endpoint(lambda body: server.task("reward", body), unencodable_kind="adapter_error")
    )
    return app


async def serve(host: str, port: int, adapter_module: str | None) -> None:
    adapter = load_adapter(adapter_module)
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=True, args=_CHROMIUM_ARGS)
        server = PageServer(browser, adapter)
        runner = web.AppRunner(build_app(server))
        await runner.setup()
        await web.TCPSite(runner, host, port).start()
        logger.info("page server on %s:%d, chromium %s, adapter %s", host, port, browser.version, adapter_module)
        try:
            await asyncio.Event().wait()
        finally:
            await runner.cleanup()
            await server.close()
            await browser.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--adapter",
        default=os.environ.get(ADAPTER_ENV),
        help=f"module path of the recipe's task adapter (default: ${ADAPTER_ENV})",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    asyncio.run(serve(args.host, args.port, args.adapter))


if __name__ == "__main__":
    main()
