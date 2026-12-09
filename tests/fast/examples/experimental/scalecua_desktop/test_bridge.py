"""The bridge against a stand-in for the template's websockify: raw bytes both ways, the token sent, Host kept."""

import asyncio
import http.server
import threading
import urllib.request

import aiohttp
from aiohttp import web

from examples.experimental.scalecua_desktop.bridge import TOKEN_HEADER, SandboxBridge


class _HostEcho(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = f"{self.path} {self.headers['Host']}".encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def _websockify(target_port: int, seen_headers: list):
    """websockify's job: one WebSocket per TCP connection to the target port, binary frames."""

    async def handle(request):
        seen_headers.append(dict(request.headers))
        ws = web.WebSocketResponse(protocols=("binary",))
        await ws.prepare(request)
        reader, writer = await asyncio.open_connection("127.0.0.1", target_port)

        async def tcp_to_ws():
            while data := await reader.read(65536):
                await ws.send_bytes(data)
            await ws.close()

        async def ws_to_tcp():
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.BINARY:
                    writer.write(msg.data)
                    await writer.drain()
            writer.close()

        await asyncio.gather(tcp_to_ws(), ws_to_tcp())
        return ws

    loop = asyncio.new_event_loop()
    app = web.Application()
    app.router.add_get("/", handle)
    runner = web.AppRunner(app)
    loop.run_until_complete(runner.setup())
    site = web.TCPSite(runner, "127.0.0.1", 0)
    loop.run_until_complete(site.start())
    port = site._server.sockets[0].getsockname()[1]
    threading.Thread(target=loop.run_forever, daemon=True).start()
    return port


def test_http_through_bridge_keeps_local_host_and_sends_token():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _HostEcho)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    seen = []
    ws_port = _websockify(server.server_address[1], seen)

    with SandboxBridge(url_for=lambda port: f"ws://127.0.0.1:{ws_port}/", headers={TOKEN_HEADER: "tok"}) as bridge:
        local = bridge.local_ports[9222]
        for _ in range(3):  # fresh connections each time, as requests and Playwright open them
            body = urllib.request.urlopen(f"http://127.0.0.1:{local}/json/version", timeout=10).read().decode()
            assert body == f"/json/version 127.0.0.1:{local}"
        assert bridge.vm_ip == f"127.0.0.1:{bridge.local_ports[5000]}:{local}:5900:{bridge.local_ports[8080]}"

    assert len(seen) == 3 and all(h[TOKEN_HEADER] == "tok" for h in seen)
    server.shutdown()


def test_unreachable_guest_resets_the_connection():
    with SandboxBridge(url_for=lambda port: "ws://127.0.0.1:9/", headers={}) as bridge:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{bridge.local_ports[5000]}/", timeout=10)
        except OSError:
            return
    raise AssertionError("a request through a dead bridge returned")
