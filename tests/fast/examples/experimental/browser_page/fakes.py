"""Stand-ins for the episode loop's three peers: a page server, a session server and the e2b SDK."""

import asyncio
import struct
import sys
import types
import zlib
from dataclasses import dataclass

from aiohttp import web
from aiohttp.test_utils import TestServer

SESSION_PATH = "/sessions/s1"


def tiny_png(marker: int) -> bytes:
    """A valid 1x1 PNG whose pixel encodes *marker*, so screenshots differ by step."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    raw = b"\x00" + bytes([marker % 256, 0, 0])
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def contract_error(kind: str, status: int) -> web.Response:
    return web.json_response({"error": {"kind": kind, "message": f"injected {kind}"}}, status=status)


class FakePageServer:
    """The README's contract over a counter: a tap inside (0..200, 0..100) adds one, any other tap is a 422.

    ``faults[path]`` replaces that route's answer: a ``web.Response``, an async callable making one, or ``"hang"`` to never answer.
    """

    def __init__(self, require_token: str | None = None):
        self.count = 0
        self.screenshots = 0
        self.require_token = require_token
        self.faults: dict[str, object] = {}
        self.seen_tokens: set[str | None] = set()
        self.reward_calls = 0
        self.server: TestServer | None = None

    @property
    def host(self) -> str:
        return f"127.0.0.1:{self.server.port}"

    async def start(self) -> None:
        app = web.Application(middlewares=[self._middleware])
        app.router.add_get("/health", self._health)
        app.router.add_post("/reset", self._reset)
        app.router.add_get("/screenshot", self._screenshot)
        app.router.add_post("/action", self._action)
        app.router.add_post("/task/reset", self._task_reset)
        app.router.add_post("/task/reward", self._task_reward)
        self.server = TestServer(app, host="127.0.0.1")
        await self.server.start_server()

    async def stop(self) -> None:
        await self.server.close()

    @web.middleware
    async def _middleware(self, request, handler):
        token = request.headers.get("e2b-traffic-access-token")
        self.seen_tokens.add(token)
        if self.require_token and token != self.require_token:
            return web.Response(status=401, text="missing traffic access token")
        fault = self.faults.get(request.path)
        if fault == "hang":
            await asyncio.sleep(3600)
        if callable(fault):
            return await fault()
        if fault is not None:
            return fault
        return await handler(request)

    async def _health(self, request):
        return web.json_response({"status": "ok", "page": None})

    async def _reset(self, request):
        self.count = 0
        return web.json_response({"url": (await request.json())["url"], "title": "Counter"})

    async def _screenshot(self, request):
        self.screenshots += 1
        return web.Response(body=tiny_png(self.screenshots), content_type="image/png")

    async def _action(self, request):
        action = await request.json()
        if action["type"] != "tap" or not (0 <= action["x"] <= 200 and 0 <= action["y"] <= 100):
            return contract_error("invalid_action", 422)
        self.count += 1
        return web.json_response({"url": "http://app/", "title": f"Counter {self.count}"})

    async def _task_reset(self, request):
        self.count = (await request.json())["task"]["start"]
        return web.json_response({"count": self.count})

    async def _task_reward(self, request):
        self.reward_calls += 1
        target = (await request.json())["task"]["target"]
        return web.json_response({"reward": float(self.count == target), "count": self.count})


class ScriptedSession:
    """A session server whose chat replies follow a script: a reply string, an int status, or an async callable."""

    def __init__(self, script):
        self.script = list(script)
        self.requests: list[dict] = []
        self.headers: list = []
        self.server: TestServer | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server.port}{SESSION_PATH}"

    async def start(self) -> None:
        app = web.Application()
        app.router.add_post(f"{SESSION_PATH}/v1/chat/completions", self._chat)
        self.server = TestServer(app, host="127.0.0.1")
        await self.server.start_server()

    async def stop(self) -> None:
        await self.server.close()

    async def _chat(self, request):
        self.requests.append(await request.json())
        self.headers.append(dict(request.headers))
        step = self.script.pop(0) if self.script else "done"
        if callable(step):
            step = await step()
        if isinstance(step, int):
            return web.Response(status=step, text=f"injected {step}")
        if isinstance(step, web.Response):
            return step
        message = {"role": "assistant", "content": step, "reasoning_content": None}
        return web.json_response({"choices": [{"message": message, "finish_reason": "stop"}]})


def image_parts(request: dict) -> int:
    return sum(
        part.get("type") == "image_url"
        for message in request["messages"]
        if isinstance(message.get("content"), list)
        for part in message["content"]
    )


@dataclass
class SandboxQuery:
    metadata: dict


class _OnePage:
    def __init__(self, items):
        self.items, self.has_next = items, True

    async def next_items(self):
        self.has_next = False
        return self.items


class _instance_or_class:
    """e2b's ``kill`` works on a sandbox and, given an id, on the class."""

    def __init__(self, f):
        self.f = f

    def __get__(self, obj, owner):
        return self.f.__get__(owner if obj is None else obj)


def install_fake_e2b(monkeypatch, host: str, **behaviour):
    """Put a fake ``e2b`` module with an ``AsyncSandbox`` on ``sys.modules``; returns the class for inspection."""

    class AsyncSandbox:
        created: list = []
        create_error = behaviour.get("create_error")
        # raised after the service has made the sandbox, as a create whose reply times out
        reply_error = behaviour.get("reply_error")
        kill_error = behaviour.get("kill_error")

        def __init__(self, kwargs):
            self.kwargs = kwargs
            self.sandbox_id = f"sbx-{len(AsyncSandbox.created)}"
            self.traffic_access_token = f"token-{self.sandbox_id}"
            self.timeouts: list[int] = []
            self.killed = False

        @classmethod
        async def create(cls, **kwargs):
            if cls.create_error is not None:
                raise cls.create_error
            sandbox = cls(kwargs)
            cls.created.append(sandbox)
            if cls.reply_error is not None:
                raise cls.reply_error
            return sandbox

        @staticmethod
        def list(query, **opts):
            matches = [
                types.SimpleNamespace(sandbox_id=s.sandbox_id)
                for s in AsyncSandbox.created
                if not s.killed and query.metadata.items() <= s.kwargs["metadata"].items()
            ]
            return _OnePage(matches)

        def get_host(self, port: int) -> str:
            assert port == 8000
            return host

        async def set_timeout(self, timeout: int) -> None:
            assert not self.killed, "keepalive beat after kill"
            self.timeouts.append(timeout)

        @_instance_or_class
        async def kill(self_or_cls, sandbox_id: str | None = None, **opts) -> bool:
            [sandbox] = (
                [s for s in AsyncSandbox.created if s.sandbox_id == sandbox_id] if sandbox_id else [self_or_cls]
            )
            sandbox.killed = True
            if AsyncSandbox.kill_error is not None:
                raise AsyncSandbox.kill_error
            return True

    module = types.ModuleType("e2b")
    module.AsyncSandbox = AsyncSandbox
    module.SandboxQuery = SandboxQuery
    monkeypatch.setitem(sys.modules, "e2b", module)
    monkeypatch.setenv("E2B_API_KEY", "e2b_" + "0" * 40)
    return AsyncSandbox
