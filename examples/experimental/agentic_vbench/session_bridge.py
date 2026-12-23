"""The only channel out of a no-network policy sandbox: its Claude Code's Messages calls, to its own session."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

logger = logging.getLogger(__name__)

BRIDGE_PORT = 18080
_SCRIPT = Path(__file__).resolve().parent / "sandbox_bridge.py"
_REMOTE_SCRIPT = "/tmp/sandbox_bridge.py"
_UPSTREAM_TIMEOUT_S = 900.0


def local_session_url(session_url: str) -> str:
    """The URL the sandbox's Claude Code gets in place of ``session_url``."""
    return f"http://127.0.0.1:{BRIDGE_PORT}{urlsplit(session_url).path}"


def _error_body(kind: str, message: str) -> bytes:
    return json.dumps({"type": "error", "error": {"type": kind, "message": message}}).encode()


class SessionBridge:
    """Runs ``sandbox_bridge.py`` in an E2B sandbox and answers its calls from the host."""

    def __init__(self, sandbox: Any, session_url: str) -> None:
        self.sandbox = sandbox
        self.session_url = session_url.rstrip("/")
        self.messages_path = f"{urlsplit(self.session_url).path}/v1/messages"
        self.stats: dict[str, Any] = {
            "messages_calls": 0,
            "refused_calls": 0,
            "upstream_errors": [],
            "infra_errors": [],
        }
        self._buffer = ""
        self._ready = asyncio.Event()
        self._tasks: set[asyncio.Task] = set()
        self._stdin_lock = asyncio.Lock()
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(_UPSTREAM_TIMEOUT_S, connect=30.0), trust_env=False)
        self._process: Any = None

    async def __aenter__(self) -> SessionBridge:
        await self.sandbox.files.write(_REMOTE_SCRIPT, _SCRIPT.read_text(encoding="utf-8"), user="root")
        self._process = await self.sandbox.commands.run(
            f"python3 -u {_REMOTE_SCRIPT} {BRIDGE_PORT}",
            background=True,
            stdin=True,
            timeout=0,
            user="root",
            on_stdout=self._on_stdout,
        )
        await asyncio.wait_for(self._ready.wait(), timeout=60)
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        try:
            await self.sandbox.commands.kill(self._process.pid)
        except Exception as exc:  # the sandbox may already be gone
            logger.warning("Could not stop the sandbox bridge: %s", exc)
        await self._client.aclose()

    def _on_stdout(self, chunk: str) -> None:
        *lines, self._buffer = (self._buffer + chunk).split("\n")
        for line in lines:
            if line == "ready":
                self._ready.set()
                continue
            task = asyncio.create_task(self._answer(json.loads(line)))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    async def _answer(self, call: dict[str, Any]) -> None:
        status, content_type, data = await self._forward(call)
        reply = {"id": call["id"], "status": status, "content_type": content_type}
        reply["body"] = base64.b64encode(data).decode("ascii")
        async with self._stdin_lock:
            await self.sandbox.commands.send_stdin(self._process.pid, json.dumps(reply) + "\n")

    async def _forward(self, call: dict[str, Any]) -> tuple[int, str, bytes]:
        path = urlsplit(call["path"])
        if call["method"] != "POST" or path.path != self.messages_path:
            self.stats["refused_calls"] += 1
            body = _error_body("not_found_error", "only this session's Messages route is reachable")
            return 404, "application/json", body
        self.stats["messages_calls"] += 1
        url = f"{self.session_url}/v1/messages" + (f"?{path.query}" if path.query else "")
        headers = {"content-type": "application/json"}
        try:
            response = await self._client.post(url, content=base64.b64decode(call["body"]), headers=headers)
        except httpx.HTTPError as exc:
            self.stats["infra_errors"].append(f"{type(exc).__name__}: {exc}"[:400])
            return 502, "application/json", _error_body("api_error", "the session server did not answer")
        if response.status_code != 200:
            # A refused request (a context limit, say) is the policy's; a failing server is not.
            kind = (
                "infra_errors"
                if response.status_code >= 500 or response.status_code in (408, 429)
                else "upstream_errors"
            )
            self.stats[kind].append(f"HTTP {response.status_code}: {response.text}"[:400])
        return response.status_code, response.headers.get("content-type", "application/json"), response.content
