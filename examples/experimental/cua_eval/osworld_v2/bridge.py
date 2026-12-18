"""Local TCP ports that reach an OSWorld desktop sandbox's guest ports through AgentENV's gateway.

Ported unchanged from ``examples/experimental/cua_eval/osworld/bridge.py`` on branch
``LIN-4018/run-base-qwen3-8-27b-on-osworld`` (itself from celve/miles#187, LIN-3736). OSWorld's
``DesktopEnv`` dials one address at several ports (``ip:server:chromium:vnc:vlc``) with plain ``requests`` and
Playwright, while the gateway serves each port on its own host name, answers 401 without the sandbox's traffic
token, rewrites Host and drops a response whose headers take over 30 s. The template runs websockify on
``10000 + port`` for 5000, 9222 and 8080; this bridge listens on 127.0.0.1 and carries each connection's raw
bytes over a WebSocket to it, so Chrome's CDP URLs point back through the bridge and a long setup call is
just a slow stream.

    with SandboxBridge(sbx) as bridge:
        vm_ip = bridge.vm_ip          # 127.0.0.1:<server>:<chromium>:8006:<vlc>, as DesktopEnv parses it
"""

import asyncio
import contextlib
import os
import threading

import aiohttp

from .template import BRIDGE_PORT_OFFSET, GUEST_PORTS

TOKEN_HEADER = "e2b-traffic-access-token"
UPGRADE_ATTEMPTS = 3
UPGRADE_TIMEOUT_S = 10
_CHUNK = 1 << 16


async def _pump_tcp_to_ws(reader: asyncio.StreamReader, ws: aiohttp.ClientWebSocketResponse) -> None:
    while data := await reader.read(_CHUNK):
        await ws.send_bytes(data)
    await ws.close()


async def _pump_ws_to_tcp(ws: aiohttp.ClientWebSocketResponse, writer: asyncio.StreamWriter) -> None:
    async for msg in ws:
        if msg.type != aiohttp.WSMsgType.BINARY:
            break
        writer.write(msg.data)
        await writer.drain()
    with contextlib.suppress(OSError):
        writer.write_eof()


class SandboxBridge:
    """A background event loop serving one local port per guest port; ``close()`` stops it.

    ``url_for(guest_port)`` gives the WebSocket URL of a guest port's bridge, and ``headers`` the request
    headers the gateway needs; both default to an e2b ``Sandbox``'s, so tests can point them elsewhere.
    """

    def __init__(self, sandbox=None, *, url_for=None, headers=None, guest_ports=GUEST_PORTS):
        if url_for is None:
            url_for = lambda port: f"ws://{sandbox.get_host(port + BRIDGE_PORT_OFFSET)}/"  # noqa: E731
        if headers is None:
            token = sandbox.traffic_access_token
            headers = {TOKEN_HEADER: token} if token else {}
        self._url_for, self._headers, self._guest_ports = url_for, dict(headers), tuple(guest_ports)
        self.local_ports: dict[int, int] = {}
        self._pid = os.getpid()
        self._servers: list[asyncio.Server] = []
        self._connections: set[asyncio.Task] = set()
        self._session: aiohttp.ClientSession | None = None
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="osworld-bridge", daemon=True)
        self._thread.start()
        try:
            asyncio.run_coroutine_threadsafe(self._start(), self._loop).result(timeout=30)
        except BaseException:
            self.close()
            raise

    @property
    def vm_ip(self) -> str:
        """The address string DesktopEnv's ``get_ip_address`` contract takes; VNC is not bridged."""
        return f"127.0.0.1:{self.local_ports[5000]}:{self.local_ports[9222]}:8006:{self.local_ports[8080]}"

    async def _start(self) -> None:
        self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, connect=30))
        for guest_port in self._guest_ports:
            url = self._url_for(guest_port)

            async def handle(reader, writer, url=url):
                task = asyncio.current_task()
                self._connections.add(task)
                try:
                    await self._serve(url, reader, writer)
                finally:
                    self._connections.discard(task)

            server = await asyncio.start_server(handle, "127.0.0.1", 0)
            self._servers.append(server)
            self.local_ports[guest_port] = server.sockets[0].getsockname()[1]

    async def _connect(self, url: str) -> aiohttp.ClientWebSocketResponse:
        # The gateway now and then never answers an upgrade; nothing has reached the guest yet, so retrying is safe.
        for attempt in range(UPGRADE_ATTEMPTS):
            try:
                return await asyncio.wait_for(
                    self._session.ws_connect(url, headers=self._headers, protocols=("binary",), max_msg_size=0),
                    UPGRADE_TIMEOUT_S,
                )
            except (TimeoutError, aiohttp.ClientError, OSError):
                if attempt == UPGRADE_ATTEMPTS - 1:
                    raise
                await asyncio.sleep(1)

    async def _serve(self, url: str, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            async with await self._connect(url) as ws:
                await asyncio.gather(_pump_tcp_to_ws(reader, ws), _pump_ws_to_tcp(ws, writer))
        except (TimeoutError, aiohttp.ClientError, OSError):
            pass  # the caller sees a reset connection, as it would from the guest port itself
        finally:
            writer.close()

    async def _stop(self) -> None:
        for server in self._servers:
            server.close()
        for task in self._connections:
            task.cancel()
        await asyncio.gather(*self._connections, return_exceptions=True)
        if self._session is not None:
            await self._session.close()

    def close(self) -> None:
        if os.getpid() != self._pid:
            return  # a forked child holds a copy whose loop thread lives in the parent, which still serves the ports
        if self._loop.is_running():
            with contextlib.suppress(Exception):
                asyncio.run_coroutine_threadsafe(self._stop(), self._loop).result(timeout=10)
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=10)
        self._loop.close()

    def __enter__(self) -> "SandboxBridge":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
