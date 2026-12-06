"""Async client for the browser-page server (``server/page_server.py``), with its failures sorted for training.

The README's "HTTP contract" is the server's side. Here a 4xx that carries one of the server's own error kinds
raises ``PageError``: the request, the page or the agent's action failed. Anything else raises ``InfraAbort``: a
5xx, a reply that is not the server's (a sandbox gateway's 401, 404 or 502 for a sandbox that is gone), a
connection that fails, or a request that runs past ``timeout_s``.
"""

import asyncio
import json
from typing import Any

import httpx

from miles.rollout.agentic.errors import InfraAbort

TRAFFIC_TOKEN_HEADER = "e2b-traffic-access-token"
_CLIENT_ERROR_KINDS = ("bad_request", "not_ready", "invalid_action", "page_error")


class PageError(Exception):
    """A 4xx from the page server: the request, the page or the action, never the sandbox."""

    def __init__(self, kind: str, status: int, message: str):
        super().__init__(f"{kind} ({status}): {message}")
        self.kind = kind
        self.status = status
        self.message = message


class PageClient:
    def __init__(self, base_url: str, *, traffic_token: str | None = None, timeout_s: float = 120.0):
        headers = {TRAFFIC_TOKEN_HEADER: traffic_token} if traffic_token else {}
        self.base_url = base_url
        self._http = httpx.AsyncClient(base_url=base_url, headers=headers, timeout=timeout_s)

    async def aclose(self) -> None:
        await self._http.aclose()

    async def health(self) -> dict:
        return await self._json("GET", "/health")

    async def wait_healthy(self, timeout_s: float) -> dict:
        """Poll ``/health`` until it answers 200; raise ``InfraAbort("BrowserSandboxNotReady")`` past *timeout_s*."""
        last: Exception | None = None
        try:
            async with asyncio.timeout(timeout_s):
                while True:
                    try:
                        return await self.health()
                    except (InfraAbort, PageError) as e:
                        last = e
                    await asyncio.sleep(0.2)
        except TimeoutError as e:
            raise InfraAbort("BrowserSandboxNotReady", f"{self.base_url} not healthy in {timeout_s} s: {last}") from e

    async def reset(self, body: dict) -> dict:
        return await self._json("POST", "/reset", body)

    async def screenshot(self) -> bytes:
        return (await self._request("GET", "/screenshot")).content

    async def action(self, action: dict) -> dict:
        return await self._json("POST", "/action", action)

    async def evaluate(self, expression: str, arg: Any = None, *, timeout_ms: int | None = None) -> Any:
        body = {"expression": expression, "arg": arg}
        if timeout_ms is not None:
            body["timeout_ms"] = timeout_ms
        return (await self._json("POST", "/evaluate", body))["result"]

    async def task_reset(self, task: Any) -> dict:
        return await self._json("POST", "/task/reset", {"task": task})

    async def task_reward(self, task: Any) -> dict:
        return await self._json("POST", "/task/reward", {"task": task})

    async def _json(self, method: str, path: str, body: Any = None) -> dict:
        response = await self._request(method, path, body)
        try:
            payload = response.json()
        except ValueError:
            payload = None
        if not isinstance(payload, dict):
            raise InfraAbort("BrowserPageUnreachable", f"{method} {path}: 200 that is not the page server's JSON")
        return payload

    async def _request(self, method: str, path: str, body: Any = None) -> httpx.Response:
        try:
            content = None if body is None else json.dumps(body, allow_nan=False)
        except (TypeError, ValueError) as e:
            raise PageError("bad_request", 400, f"not sent, the body has no JSON form: {e}") from e
        headers = None if content is None else {"content-type": "application/json"}
        try:
            response = await self._http.request(method, path, content=content, headers=headers)
        except httpx.TimeoutException as e:
            raise InfraAbort("BrowserPageTimeout", f"{method} {path}: no answer from {self.base_url}: {e!r}") from e
        except httpx.HTTPError as e:
            raise InfraAbort("BrowserPageUnreachable", f"{method} {path} to {self.base_url}: {e!r}") from e
        if response.status_code == 200:
            return response
        raise _classify(method, path, response)


def _classify(method: str, path: str, response: httpx.Response) -> Exception:
    kind, message = _server_error(response)
    where = f"{method} {path}: {response.status_code}"
    if kind is None:
        return InfraAbort("BrowserPageUnreachable", f"{where}, not from the page server: {response.text[:300]}")
    if response.status_code < 500 and kind in _CLIENT_ERROR_KINDS:
        return PageError(kind, response.status_code, message)
    return InfraAbort("BrowserPageServerError", f"{where} {kind}: {message}")


def _server_error(response: httpx.Response) -> tuple[str | None, str]:
    try:
        error = response.json()["error"]
        return str(error["kind"]), str(error.get("message", ""))
    except (ValueError, KeyError, TypeError):
        return None, ""
