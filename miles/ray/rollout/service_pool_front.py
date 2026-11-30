"""The rollout executor's HTTP front over its service pools, for callers their Ray handles cannot reach: agent functions
in a child process or on another host. It runs on the executor's event loop and calls the executor's own pool clients,
so HTTP and reward calls share their batching and worker restarts.
"""

import asyncio
import contextlib
import ipaddress
import json
import logging
import os
import socket
import time
from collections.abc import Awaitable, Iterator, Mapping
from typing import Annotated, Any

import uvicorn
from fastapi import Body, FastAPI, HTTPException

from miles.ray.rollout.reward_pool import RewardPoolClient
from miles.rollout.generate_utils.service_pools import SERVICE_POOLS_ENV_VAR
from miles.utils.http_utils import MILES_HOST_IP_ENV, wrap_ipv6
from miles.utils.misc import get_current_node_ip, get_node_external_ip
from miles.utils.workers.worker_handle import WorkerUnreachableError

logger = logging.getLogger(__name__)

_START_POLL_INTERVAL_SECONDS = 0.05
# At dispose, calls still running get this long before uvicorn cancels them and answers their callers 500.
_SHUTDOWN_GRACE_SECONDS = 10.0


def create_service_pool_app(
    pools: Mapping[str, RewardPoolClient], *, urls: Mapping[str, str], external_urls: Mapping[str, str]
) -> FastAPI:
    app = FastAPI()

    @app.get("/pools")
    async def list_pools() -> dict:
        return {"pools": dict(urls), "external_pools": dict(external_urls)}

    @app.post("/pools/{name}/call")
    async def call(name: str, payload: Annotated[dict[str, Any], Body()]) -> dict:
        if name not in pools:
            raise HTTPException(
                status_code=404, detail=f"no service pool {name!r}; the run's pools are {sorted(pools)}"
            )
        return {"result": await _answer(pools[name].call(payload))}

    return app


async def _answer(pool_call: Awaitable) -> Any:
    try:
        return await pool_call
    except WorkerUnreachableError as error:
        # The client already restarted the worker as often as it may; the caller can retry later.
        raise HTTPException(status_code=503, detail=str(error)) from error
    except NotImplementedError as error:
        raise HTTPException(status_code=501, detail=str(error)) from error
    except Exception as error:
        logger.warning("A service pool call failed", exc_info=True)
        raise HTTPException(status_code=500, detail=repr(error)) from error


class _Server(uvicorn.Server):
    def __init__(self, config: uvicorn.Config) -> None:
        super().__init__(config)
        self.startup_ended = asyncio.get_running_loop().create_future()

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        try:
            await super().startup(sockets=sockets)
        finally:
            self.startup_ended.set_result(None)

    @contextlib.contextmanager
    def capture_signals(self) -> Iterator[None]:
        # The process's own signal handlers stay; the executor's dispose stops the front.
        yield


class ServicePoolFront:
    """The front's server, run as a task on the event loop that starts it."""

    def __init__(
        self, *, server: uvicorn.Server, task: asyncio.Task, urls: dict[str, str], external_urls: dict[str, str]
    ) -> None:
        self._server = server
        self._task = task
        self.urls = urls
        self.external_urls = external_urls

    @classmethod
    async def start(
        cls, pools: Mapping[str, RewardPoolClient], *, bind_host: str | None, port: int | None
    ) -> "ServicePoolFront":
        """Serve the pools and publish their URLs at an address the front listens on, also to the agent processes this
        process starts from now on; with an external node address, also list URLs at it for callers off the cluster."""
        node_ip = os.getenv(MILES_HOST_IP_ENV) or get_current_node_ip()
        sock, host = _listen(bind_host=bind_host, node_ip=node_ip, port=port or 0)
        server = task = None
        try:
            bound_port = sock.getsockname()[1]
            urls = _pool_urls(pools, host=host, port=bound_port)
            external = get_node_external_ip()
            external_urls = _pool_urls(pools, host=external, port=bound_port) if external else {}
            config = uvicorn.Config(
                create_service_pool_app(pools, urls=urls, external_urls=external_urls),
                log_level="warning",
                lifespan="off",
                timeout_graceful_shutdown=_SHUTDOWN_GRACE_SECONDS,
            )
            server = _Server(config)
            task = asyncio.create_task(server.serve(sockets=[sock]))
            while not server.started:
                if task.done():
                    task.result()
                    raise RuntimeError("the service pool front stopped before it started")
                await asyncio.sleep(_START_POLL_INTERVAL_SECONDS)
            logger.info(
                f"Service pools served at {urls}, bound to {sock.getsockname()[:2]}; external: {external_urls}"
            )
            front = cls(server=server, task=task, urls=urls, external_urls=external_urls)
            os.environ[SERVICE_POOLS_ENV_VAR] = json.dumps(urls)
        except BaseException:
            await _abandon(server=server, task=task, sock=sock)
            raise
        return front

    async def stop(self) -> None:
        self._server.should_exit = True
        await self._task


def _listen(*, bind_host: str | None, node_ip: str, port: int) -> tuple[socket.socket, str]:
    """The front's socket, and the host local callers reach it on: the bound one, or the node's for a wildcard."""
    host = (bind_host or node_ip).strip("[]")
    # A hostname binds its IPv4 address; IPv6 needs an address.
    ipv6 = ":" in host
    wildcard = False
    with contextlib.suppress(ValueError):
        wildcard = ipaddress.ip_address(host).is_unspecified
    dualstack = wildcard and ipv6 and socket.has_dualstack_ipv6()
    if wildcard and not dualstack and (":" in node_ip) != ipv6:
        raise RuntimeError(
            f"--service-pool-ip {host} listens on IPv{6 if ipv6 else 4} only, so the front could not answer on this "
            f"node's address {node_ip}; bind {'::' if ':' in node_ip else '0.0.0.0'} or the node address instead"
        )
    try:
        sock = socket.create_server(
            (host, port), family=socket.AF_INET6 if ipv6 else socket.AF_INET, dualstack_ipv6=dualstack
        )
    except OSError as e:
        raise RuntimeError(
            f"the service pool front cannot listen on {host}:{port} ({e}); with --service-pool-port, a front of an "
            "earlier rollout executor on this node may still hold it"
        ) from e
    # A hostname is published as the address it resolved to, which is the one the front listens on.
    return sock, node_ip if wildcard else sock.getsockname()[0]


async def _abandon(*, server: _Server | None, task: asyncio.Task | None, sock: socket.socket) -> None:
    """Stop a front whose start failed or was cancelled after binding, leaving nothing listening or connected."""
    try:
        if task is not None and not task.done():
            # uvicorn before 0.41 skips its shutdown if should_exit is set during startup, so set it once startup ended;
            # uvicorn then shuts down, closing the listener and every connection.
            deadline = time.monotonic() + _SHUTDOWN_GRACE_SECONDS + 1
            await asyncio.wait(
                [task, server.startup_ended], timeout=deadline - time.monotonic(), return_when=asyncio.FIRST_COMPLETED
            )
            server.should_exit = True
            if not (await asyncio.wait([task], timeout=max(0.0, deadline - time.monotonic())))[0]:
                task.cancel()
                await asyncio.wait([task])
    finally:
        sock.close()


def _pool_urls(pools: Mapping[str, RewardPoolClient], *, host: str, port: int) -> dict[str, str]:
    return {name: f"http://{wrap_ipv6(host)}:{port}/pools/{name}" for name in pools}
