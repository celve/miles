"""The only channel out of a no-network policy sandbox: its Claude Code's Messages calls, to its own session."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from miles.rollout.session.anthropic_adapter import LATE_SYSTEM_HEADER

logger = logging.getLogger(__name__)

BRIDGE_PORT = 18080
TRANSCRIBE_PATH = "/v1/transcribe"
_SCRIPT = Path(__file__).resolve().parent / "sandbox_bridge.py"
_REMOTE_SCRIPT = "/tmp/sandbox_bridge.py"
_UPSTREAM_TIMEOUT_S = 900.0
# The session server's wording when the prompt leaves no room for a reply within --max-seq-len.
_CONTEXT_LIMIT = "maximum context length"


def local_session_url(session_url: str) -> str:
    """The URL the sandbox's Claude Code gets in place of ``session_url``."""
    return f"http://127.0.0.1:{BRIDGE_PORT}{urlsplit(session_url).path}"


def _error_body(kind: str, message: str) -> bytes:
    return json.dumps({"type": "error", "error": {"type": kind, "message": message}}).encode()


def _policy_caused(status: int, body: str) -> bool:
    """Refusals the policy brought on itself: history too long, extending a cut reply, or a malformed tool call."""
    return (
        status == 409
        or (status == 400 and _CONTEXT_LIMIT in body)
        or (status == 422 and ('"malformed_tool_call"' in body or '"incomplete_tool_call"' in body))
    )


class SessionBridge:
    """Runs ``sandbox_bridge.py`` in an E2B sandbox and answers its calls from the host."""

    def __init__(self, sandbox: Any, session_url: str, *, whisper_url: str | None = None) -> None:
        self.sandbox = sandbox
        self.session_url = session_url.rstrip("/")
        self.messages_path = f"{urlsplit(self.session_url).path}/v1/messages"
        raw_whisper = whisper_url if whisper_url is not None else os.getenv("VBENCH_WHISPER_URL", "")
        self.whisper_url = raw_whisper.strip().rstrip("/")
        self.stats: dict[str, Any] = {
            "messages_calls": 0,
            "transcribe_calls": 0,
            "transcribe_cache_hits": 0,
            "refused_calls": 0,
            "upstream_errors": [],
            "infra_errors": [],
        }
        # Set once a reply cannot reach the CLI: the session may hold a turn the CLI never saw.
        self.broken = asyncio.Event()
        self._buffer = ""
        self._last_body_by_path: dict[str, bytes] = {}
        self._ready = asyncio.Event()
        self._tasks: set[asyncio.Task] = set()
        self._stdin_lock = asyncio.Lock()
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(_UPSTREAM_TIMEOUT_S, connect=30.0), trust_env=False)
        self._process: Any = None
        self._watcher: asyncio.Task | None = None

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
        self._watcher = asyncio.create_task(self._watch_process())
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        if self._watcher is not None:
            self._watcher.cancel()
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
            try:
                call = self._read_call(line)
            except (KeyError, ValueError) as exc:
                self._fail(f"a call from the sandbox could not be read: {type(exc).__name__}: {exc}")
                continue
            task = asyncio.create_task(self._answer(call))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    def _read_call(self, line: str) -> dict[str, Any]:
        """One call with its whole body: the start it shares with the last call on that route, then what arrived."""
        call = json.loads(line)
        key = call["path"].split("?", 1)[0]
        prev = self._last_body_by_path.get(key, b"")
        body = prev[: call["keep"]] + base64.b64decode(call["body"])
        if hashlib.sha256(body).hexdigest() != call["sha256"]:
            raise ValueError("the rebuilt body does not match its checksum")
        if body:
            self._last_body_by_path[key] = body
        return {**call, "body": body}

    def _fail(self, reason: str) -> None:
        self.stats["infra_errors"].append(reason[:400])
        self.broken.set()

    async def _watch_process(self) -> None:
        try:
            await self._process.wait()
        except Exception as exc:
            self._fail(f"the sandbox bridge's stream failed: {type(exc).__name__}: {exc}")
        else:
            self._fail("the sandbox bridge exited")

    async def _answer(self, call: dict[str, Any]) -> None:
        try:
            status, content_type, data = await self._forward(call)
            reply = {"id": call["id"], "status": status, "content_type": content_type}
            reply["body"] = base64.b64encode(data).decode("ascii")
            async with self._stdin_lock:
                await self.sandbox.commands.send_stdin(self._process.pid, json.dumps(reply) + "\n")
        except Exception as exc:
            self._fail(f"a reply did not reach the CLI: {type(exc).__name__}: {exc}")

    async def _forward_transcribe(self, call: dict[str, Any]) -> tuple[int, str, bytes]:
        url = f"{self.whisper_url}{TRANSCRIBE_PATH}"
        try:
            response = await self._client.post(
                url, content=call["body"], headers={"content-type": "application/json"}
            )
        except httpx.HTTPError as exc:
            self.stats["infra_errors"].append(f"whisper {type(exc).__name__}: {exc}"[:400])
            return 502, "application/json", _error_body("api_error", "the transcription service did not answer")
        if response.status_code >= 500:
            self.stats["infra_errors"].append(f"whisper HTTP {response.status_code}: {response.text}"[:400])
        elif response.status_code == 200:
            try:
                payload = response.json()
            except ValueError:
                payload = {}
            if payload.get("hit"):
                self.stats["transcribe_calls"] += 1
                self.stats["transcribe_cache_hits"] += 1
            elif "segments" in payload:
                self.stats["transcribe_calls"] += 1
        return response.status_code, response.headers.get("content-type", "application/json"), response.content

    async def _forward(self, call: dict[str, Any]) -> tuple[int, str, bytes]:
        path = urlsplit(call["path"])
        if call["method"] == "POST" and path.path == TRANSCRIBE_PATH and self.whisper_url:
            return await self._forward_transcribe(call)
        if call["method"] != "POST" or path.path != self.messages_path:
            self.stats["refused_calls"] += 1
            body = _error_body("not_found_error", "only this session's Messages route is reachable")
            return 404, "application/json", body
        self.stats["messages_calls"] += 1
        url = f"{self.session_url}/v1/messages" + (f"?{path.query}" if path.query else "")
        # Claude Code adds system notes mid-conversation; in the leading prompt they would branch the session.
        headers = {"content-type": "application/json", LATE_SYSTEM_HEADER: "in-place"}
        try:
            response = await self._client.post(url, content=call["body"], headers=headers)
        except httpx.HTTPError as exc:
            self.stats["infra_errors"].append(f"{type(exc).__name__}: {exc}"[:400])
            return 502, "application/json", _error_body("api_error", "the session server did not answer")
        if response.status_code != 200:
            # Anything else, a request this route refuses included, is the harness failing and not the policy.
            kind = "upstream_errors" if _policy_caused(response.status_code, response.text) else "infra_errors"
            self.stats[kind].append(f"HTTP {response.status_code}: {response.text}"[:400])
        return response.status_code, response.headers.get("content-type", "application/json"), response.content
