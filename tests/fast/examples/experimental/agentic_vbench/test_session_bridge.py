"""The sandbox bridge runs as a real subprocess; a fake E2B command API stands in for envd."""

from __future__ import annotations

import asyncio
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from session_bridge import SessionBridge

from miles.utils.http_utils import find_available_port


class _LocalSandbox:
    def __init__(self, root: Path, port: int) -> None:
        self.root, self.port = root, port
        self.files = SimpleNamespace(write=self._write)
        self.commands = SimpleNamespace(run=self._run, send_stdin=self._send_stdin, kill=self._kill)

    async def _write(self, path: str, content: str, user: str) -> None:
        (self.root / Path(path).name).write_text(content, encoding="utf-8")

    async def _run(self, command: str, *, on_stdout, **kwargs):
        script = self.root / Path(command.split()[2]).name
        self.process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-u",
            str(script),
            str(self.port),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
        )

        async def pump():
            while chunk := await self.process.stdout.read(4096):
                on_stdout(chunk.decode())

        self.pump = asyncio.create_task(pump())
        return SimpleNamespace(pid=self.process.pid)

    async def _send_stdin(self, pid: int, data: str) -> None:
        self.process.stdin.write(data.encode())
        await self.process.stdin.drain()

    async def _kill(self, pid: int) -> None:
        self.process.kill()
        await self.process.wait()


class _Upstream(BaseHTTPRequestHandler):
    seen: list[tuple[str, bytes]] = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = self.rfile.read(int(self.headers["content-length"]))
        self.seen.append((self.path, body))
        status = 500 if b"boom" in body else 200
        reply = b"event: message_stop\ndata: {}\n\n"
        self.send_response(status)
        self.send_header("content-type", "text/event-stream")
        self.send_header("content-length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)


@pytest.fixture
def upstream():
    _Upstream.seen = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/sessions/s1"
    server.shutdown()


def test_the_bridge_carries_only_its_sessions_messages_calls(tmp_path: Path, upstream: str):
    port = find_available_port(18100)
    local = f"http://127.0.0.1:{port}"
    image = b'{"messages": "' + b"A" * 200_000 + b'"}'

    async def calls():
        bridge = SessionBridge(_LocalSandbox(tmp_path, port), upstream)
        async with bridge, httpx.AsyncClient(base_url=local, trust_env=False, timeout=30) as client:
            sent = await client.post("/sessions/s1/v1/messages?beta=true", content=image)
            refused = [
                await client.post("/sessions/s2/v1/messages", content=b"{}"),
                await client.get("/sessions/s1"),
                await client.post("/sessions/s1/v1/chat/completions", content=b"{}"),
            ]
            failed = await client.post("/sessions/s1/v1/messages", content=b"boom")
        return bridge, sent, refused, failed

    bridge, sent, refused, failed = asyncio.run(calls())

    assert (sent.status_code, sent.headers["content-type"]) == (200, "text/event-stream")
    assert sent.content == b"event: message_stop\ndata: {}\n\n"
    assert _Upstream.seen[0] == ("/sessions/s1/v1/messages?beta=true", image)
    assert [reply.status_code for reply in refused] == [404, 404, 404]
    assert failed.status_code == 500
    assert [path for path, _ in _Upstream.seen] == ["/sessions/s1/v1/messages?beta=true", "/sessions/s1/v1/messages"]
    assert (bridge.stats["messages_calls"], bridge.stats["refused_calls"]) == (2, 3)
    assert len(bridge.stats["infra_errors"]) == 1 and not bridge.stats["upstream_errors"]


@pytest.mark.parametrize(
    "codes,isolated",
    [
        ("bridge=0 public_name=6 public_ip=7 session_server=7", True),
        ("bridge=0 public_name=0 public_ip=7 session_server=7", False),
        ("bridge=0 public_name=6 public_ip=7 session_server=0", False),
        ("bridge=7 public_name=6 public_ip=7 session_server=7", False),
    ],
)
def test_the_isolation_probe_requires_the_bridge_and_nothing_else(codes: str, isolated: bool):
    pytest.importorskip("harbor")
    from claude_agent import probe_isolation

    class Environment:
        async def exec(self, command: str, timeout_sec: int):
            return SimpleNamespace(stdout=codes.replace(" ", "\n"))

    if isolated:
        assert asyncio.run(probe_isolation(Environment(), "http://10.0.0.1:30100/sessions/s1"))["bridge"] == "0"
    else:
        with pytest.raises(RuntimeError, match="not isolated"):
            asyncio.run(probe_isolation(Environment(), "http://10.0.0.1:30100/sessions/s1"))
