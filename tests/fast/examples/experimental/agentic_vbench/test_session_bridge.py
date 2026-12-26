"""The sandbox bridge runs as a real subprocess; a fake E2B command API stands in for envd."""

from __future__ import annotations

import asyncio
import json
import socket
import subprocess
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
    def __init__(self, root: Path, port: int, *, lose_replies: bool = False) -> None:
        self.root, self.port, self.lose_replies, self.carried = root, port, lose_replies, 0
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
                self.carried += len(chunk)
                on_stdout(chunk.decode())

        self.pump = asyncio.create_task(pump())
        return SimpleNamespace(pid=self.process.pid, wait=self.process.wait)

    async def _send_stdin(self, pid: int, data: str) -> None:
        if self.lose_replies:
            raise ConnectionError("envd dropped the stream")
        self.process.stdin.write(data.encode())
        await self.process.stdin.drain()

    async def _kill(self, pid: int) -> None:
        if self.process.returncode is None:
            self.process.kill()
        await self.process.wait()


class _Upstream(BaseHTTPRequestHandler):
    seen: list[tuple[str, bytes]] = []
    late_system: list[str] = []
    failures = {
        b"boom": (500, "server error"),
        b"toolong": (400, "This model's maximum context length is 9 tokens."),
        b"cut": (409, "cannot extend a truncated generation"),
        b"badimage": (400, "image content blocks must carry base64 data"),
        b"malformed_tc": (
            422,
            json.dumps(
                {
                    "type": "error",
                    "error": {
                        "type": "malformed_tool_call",
                        "message": "Malformed Qwen4 tool call: text outside a parameter",
                    },
                }
            ),
        ),
        b"generic_422": (422, json.dumps({"type": "error", "error": {"type": "invalid_request_error", "message": "x"}})),
    }

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = self.rfile.read(int(self.headers["content-length"]))
        first = body not in [seen for _, seen in self.seen]
        self.seen.append((self.path, body))
        self.late_system.append(self.headers["x-miles-late-system-messages"])
        ok = (200, "event: message_stop\ndata: {}\n\n")
        status, text = (500, "server error") if body == b"flaky" and first else self.failures.get(body, ok)
        reply = text.encode()
        self.send_response(status)
        self.send_header("content-type", "text/event-stream")
        self.send_header("content-length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)


@pytest.fixture
def upstream():
    _Upstream.seen, _Upstream.late_system = [], []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/sessions/s1"
    server.shutdown()


def _client(port: int) -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=30)


def test_the_bridge_carries_only_its_sessions_messages_calls(tmp_path: Path, upstream: str):
    port = find_available_port(18100)
    image = b'{"messages": "' + b"A" * 200_000 + b'"}'

    async def calls():
        bridge = SessionBridge(_LocalSandbox(tmp_path, port), upstream)
        async with bridge, _client(port) as client:
            sent = await client.post("/sessions/s1/v1/messages?beta=true", content=image)
            refused = [
                await client.post("/sessions/s2/v1/messages", content=b"{}"),
                await client.get("/sessions/s1"),
                await client.post("/sessions/s1/v1/chat/completions", content=b"{}"),
            ]
        return bridge, sent, refused

    bridge, sent, refused = asyncio.run(calls())

    assert (sent.status_code, sent.headers["content-type"]) == (200, "text/event-stream")
    assert sent.content == b"event: message_stop\ndata: {}\n\n"
    assert _Upstream.seen == [("/sessions/s1/v1/messages?beta=true", image)]
    assert _Upstream.late_system == ["in-place"]
    assert [reply.status_code for reply in refused] == [404, 404, 404]
    assert (bridge.stats["messages_calls"], bridge.stats["refused_calls"]) == (1, 3)
    assert not bridge.broken.is_set() and not bridge.stats["infra_errors"]


def test_a_request_carries_only_what_the_last_one_did_not(tmp_path: Path, upstream: str):
    """Every Messages call repeats the conversation with all its images; the session server still gets all of it."""
    port = find_available_port(18100)
    sandbox = _LocalSandbox(tmp_path, port)
    image = b"A" * 200_000
    turns = [
        b'{"messages": ["' + image + b'", "cached"], "tools": []}',
        b'{"messages": ["' + image + b'", "", "second"], "tools": []}',
        b'{"messages": ["compacted"], "tools": []}',
        b'{"messages": ["compacted", "' + image + b'"], "tools": []}',
    ]

    async def calls():
        carried = []
        async with SessionBridge(sandbox, upstream) as bridge, _client(port) as client:
            for body in turns:
                before = sandbox.carried
                await client.get("/sessions/s1")
                await client.post("/sessions/s1/v1/messages", content=body)
                carried.append(sandbox.carried - before)
        return bridge, carried

    bridge, carried = asyncio.run(calls())

    assert [body for _, body in _Upstream.seen] == turns
    assert carried[0] > len(image) and carried[3] > len(image) and max(carried[1:3]) < 1000
    assert not bridge.stats["infra_errors"]


def test_a_request_that_cannot_be_rebuilt_fails_the_run(upstream: str):
    call = {"id": 0, "method": "POST", "path": "/sessions/s1/v1/messages", "keep": 5, "body": "", "sha256": "0"}

    async def feed():
        bridge = SessionBridge(SimpleNamespace(), upstream)
        bridge._on_stdout(json.dumps(call) + "\n")
        return bridge

    bridge = asyncio.run(feed())

    assert bridge.broken.is_set() and "checksum" in bridge.stats["infra_errors"][0]
    assert not _Upstream.seen


@pytest.mark.parametrize(
    "body,kind",
    [(b"toolong", "upstream_errors"), (b"cut", "upstream_errors"), (b"boom", "infra_errors")]
    + [(b"badimage", "infra_errors")],
)
def test_only_the_policys_own_refusals_are_not_infrastructure(tmp_path: Path, upstream: str, body: bytes, kind: str):
    port = find_available_port(18100)

    async def call():
        bridge = SessionBridge(_LocalSandbox(tmp_path, port), upstream)
        async with bridge, _client(port) as client:
            reply = await client.post("/sessions/s1/v1/messages", content=body)
        return bridge, reply

    bridge, reply = asyncio.run(call())

    assert reply.status_code == _Upstream.failures[body][0]
    assert [name for name in ("upstream_errors", "infra_errors") if bridge.stats[name]] == [kind]


def test_a_retry_that_succeeds_does_not_excuse_a_failed_model_call(tmp_path: Path, upstream: str):
    pytest.importorskip("harbor")
    from agent import ModelServiceError
    from claude_agent import run_through_bridge

    port = find_available_port(18100)

    async def cli():
        async with _client(port) as client:
            replies = [await client.post("/sessions/s1/v1/messages", content=b"flaky") for _ in range(2)]
        assert [reply.status_code for reply in replies] == [500, 200]

    async def run():
        async with SessionBridge(_LocalSandbox(tmp_path, port), upstream) as bridge:
            await run_through_bridge(bridge, cli())

    with pytest.raises(ModelServiceError, match="HTTP 500"):
        asyncio.run(run())


@pytest.mark.parametrize("fault", ["reply lost", "bridge killed"])
def test_a_reply_the_cli_cannot_receive_fails_the_run_as_infrastructure(tmp_path: Path, upstream: str, fault: str):
    pytest.importorskip("harbor")
    from agent import ModelServiceError
    from claude_agent import run_through_bridge

    port = find_available_port(18100)
    sandbox = _LocalSandbox(tmp_path, port, lose_replies=fault == "reply lost")

    async def cli():
        async with _client(port) as client:
            if fault == "bridge killed":
                sandbox.process.kill()
            else:
                await client.post("/sessions/s1/v1/messages", content=b"{}")
        await asyncio.sleep(3600)

    async def run():
        async with SessionBridge(sandbox, upstream) as bridge:
            await asyncio.wait_for(run_through_bridge(bridge, cli()), timeout=20)

    with pytest.raises(ModelServiceError, match="did not reach the CLI" if fault == "reply lost" else "bridge"):
        asyncio.run(run())


@pytest.mark.parametrize(
    "report,isolated",
    [
        ({"bridge": "404", "public_name": "gaierror", "public_ip": "OSError", "session_server": "TimeoutError"}, True),
        ({"bridge": "404", "public_name": "connected", "public_ip": "OSError", "session_server": "OSError"}, False),
        ({"bridge": "404", "public_name": "OSError", "public_ip": "OSError", "session_server": "connected"}, False),
        ({"bridge": "URLError", "public_name": "OSError", "public_ip": "OSError", "session_server": "OSError"}, False),
        ({"bridge": "404", "public_name": "OSError", "public_ip": "OSError"}, False),
    ],
)
def test_the_isolation_probe_requires_the_bridge_and_nothing_else(report: dict, isolated: bool):
    pytest.importorskip("harbor")
    from claude_agent import probe_isolation

    class Environment:
        async def exec(self, command: str, timeout_sec: int):
            return SimpleNamespace(stdout=json.dumps(report) + "\n")

    if isolated:
        assert asyncio.run(probe_isolation(Environment(), "http://10.0.0.1:30100/sessions/s1")) == report
    else:
        with pytest.raises(RuntimeError, match="not isolated"):
            asyncio.run(probe_isolation(Environment(), "http://10.0.0.1:30100/sessions/s1"))


def test_the_probe_script_tells_a_connection_from_a_block(upstream: str):
    pytest.importorskip("harbor")
    from claude_agent import _PROBE

    listener = socket.create_server(("127.0.0.1", 0))
    closed = find_available_port(18300)
    targets = [("open", "127.0.0.1", listener.getsockname()[1]), ("closed", "127.0.0.1", closed)]
    server = upstream.rsplit("/sessions", 1)[0]
    output = subprocess.run(
        [sys.executable, "-c", _PROBE, json.dumps(targets), server],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    ).stdout
    listener.close()

    report = json.loads(output)
    assert (report["open"], report["closed"], report["bridge"]) == ("connected", "ConnectionRefusedError", "501")


class _WhisperUpstream(BaseHTTPRequestHandler):
    seen: list[bytes] = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = self.rfile.read(int(self.headers["content-length"]))
        self.seen.append(body)
        req = json.loads(body.decode("utf-8"))
        if req.get("mode") == "error500":
            status, payload = 500, {"error": "gpu oom"}
        elif req.get("mode") == "bad400":
            status, payload = 400, {"error": "not audio"}
        elif req.get("mode") == "check":
            status, payload = 200, {"hit": True, "language": "en", "segments": [{"start": 0.0, "end": 1.0, "text": "hi"}]}
        else:
            status, payload = 200, {"hit": False, "language": "en", "segments": [{"start": 0.0, "end": 2.0, "text": "ok"}]}
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def test_transcribe_route_is_isolated_from_messages_prefix_state(tmp_path: Path, upstream: str):
    _WhisperUpstream.seen = []
    w_server = ThreadingHTTPServer(("127.0.0.1", 0), _WhisperUpstream)
    threading.Thread(target=w_server.serve_forever, daemon=True).start()
    whisper_url = f"http://127.0.0.1:{w_server.server_address[1]}"
    port = find_available_port(18200)
    sandbox = _LocalSandbox(tmp_path, port)
    image = b"B" * 200_000
    turn1 = b'{"messages": ["' + image + b'", "t1"]}'
    turn2 = b'{"messages": ["' + image + b'", "t1", "t2"]}'

    async def calls():
        async with SessionBridge(sandbox, upstream, whisper_url=whisper_url) as bridge, _client(port) as client:
            r1 = await client.post("/sessions/s1/v1/messages", content=turn1)
            wt = await client.post("/v1/transcribe", content=b'{"mode":"check","sha256":"abc"}')
            bad = await client.post("/v1/transcribe", content=b'{"mode":"bad400"}')
            before = sandbox.carried
            r2 = await client.post("/sessions/s1/v1/messages", content=turn2)
            delta = sandbox.carried - before
            refused = await client.get("/v1/transcribe")
        return bridge, r1, wt, bad, r2, delta, refused

    try:
        bridge, r1, wt, bad, r2, delta, refused = asyncio.run(calls())
    finally:
        w_server.shutdown()

    assert (r1.status_code, wt.status_code, bad.status_code, r2.status_code, refused.status_code) == (200, 200, 400, 200, 404)
    assert [body for _, body in _Upstream.seen] == [turn1, turn2]
    assert delta < 1000
    assert (bridge.stats["transcribe_calls"], bridge.stats["transcribe_cache_hits"]) == (1, 1)
    assert not bridge.stats["infra_errors"]


def test_transcribe_route_is_404_without_whisper_url_and_marks_500_as_infra(tmp_path: Path, upstream: str):
    port1 = find_available_port(18220)

    async def call_disabled():
        async with SessionBridge(_LocalSandbox(tmp_path, port1), upstream, whisper_url="") as bridge, _client(port1) as client:
            r = await client.post("/v1/transcribe", content=b'{"mode":"check","sha256":"abc"}')
        return bridge, r

    bridge1, r_disabled = asyncio.run(call_disabled())
    assert r_disabled.status_code == 404 and bridge1.stats["refused_calls"] == 1

    w_server = ThreadingHTTPServer(("127.0.0.1", 0), _WhisperUpstream)
    threading.Thread(target=w_server.serve_forever, daemon=True).start()
    whisper_url = f"http://127.0.0.1:{w_server.server_address[1]}"
    port2 = find_available_port(18240)

    async def call_500():
        async with SessionBridge(_LocalSandbox(tmp_path, port2), upstream, whisper_url=whisper_url) as bridge, _client(port2) as client:
            r = await client.post("/v1/transcribe", content=b'{"mode":"error500"}')
        return bridge, r

    try:
        bridge2, r_err = asyncio.run(call_500())
    finally:
        w_server.shutdown()
    assert r_err.status_code == 500 and bridge2.stats["infra_errors"]


def test_malformed_qwen4_tool_call_is_policy_error_not_infra(tmp_path: Path, upstream: str):
    from miles.rollout.session.core import extract_flagged_completion

    sglang_malformed = json.dumps(
        {
            "object": "error",
            "message": "Malformed Qwen4 tool call: text outside a parameter",
            "type": "malformed_tool_call",
            "param": None,
            "code": 500,
        }
    ).encode()
    sglang_server_err = json.dumps(
        {"object": "error", "message": "Internal server error", "type": "InternalServerError", "code": 500}
    ).encode()

    sess = SimpleNamespace(last_model_call_failed=False)
    assert extract_flagged_completion(sess, {}, {"status_code": 500, "body": sglang_malformed}) is None
    assert sess.last_model_call_failed is False

    assert extract_flagged_completion(sess, {}, {"status_code": 500, "body": sglang_server_err}) is None
    assert sess.last_model_call_failed is True

    port = find_available_port(18260)

    async def call_bridge():
        async with SessionBridge(_LocalSandbox(tmp_path, port), upstream, whisper_url="") as bridge, _client(port) as client:
            r_mal = await client.post("/sessions/s1/v1/messages", content=b"malformed_tc")
            r_gen = await client.post("/sessions/s1/v1/messages", content=b"generic_422")
        return bridge, r_mal, r_gen

    bridge, r_mal, r_gen = asyncio.run(call_bridge())
    assert r_mal.status_code == 422 and r_gen.status_code == 422
    assert any("malformed_tool_call" in e for e in bridge.stats["upstream_errors"])
    assert not any("malformed_tool_call" in e for e in bridge.stats["infra_errors"])
    assert any("HTTP 422:" in e for e in bridge.stats["infra_errors"])
