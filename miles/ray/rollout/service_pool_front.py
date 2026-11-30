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


def create_service_pool_app(pools: Mapping[str, RewardPoolClient], *, urls: Mapping[str, str]) -> FastAPI:
    app = FastAPI()

    @app.get("/pools")
    async def list_pools() -> dict:
        return {"pools": dict(urls)}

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
    @contextlib.contextmanager
    def capture_signals(self) -> Iterator[None]:
        # The process's own signal handlers stay; the executor's dispose stops the front.
        yield


class ServicePoolFront:
    """The front's server, run as a task on the event loop that starts it."""

    def __init__(self, *, server: uvicorn.Server, task: asyncio.Task, urls: dict[str, str]) -> None:
        self._server = server
        self._task = task
        self.urls = urls

    @classmethod
    async def start(
        cls, pools: Mapping[str, RewardPoolClient], *, bind_host: str | None, port: int | None
    ) -> "ServicePoolFront":
        """Serve the pools and publish their URLs, also to the agent processes this process starts from now on."""
        node_ip = os.getenv(MILES_HOST_IP_ENV) or get_current_node_ip()
        sock = _bind(bind_host or node_ip, port or 0)
        base = f"http://{wrap_ipv6(_published_host(bind_host=bind_host, node_ip=node_ip))}:{sock.getsockname()[1]}"
        urls = {name: f"{base}/pools/{name}" for name in pools}
        config = uvicorn.Config(
            create_service_pool_app(pools, urls=urls),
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
        os.environ[SERVICE_POOLS_ENV_VAR] = json.dumps(urls)
        logger.info(f"Service pools served at {urls}, bound to {sock.getsockname()[:2]}")
        return cls(server=server, task=task, urls=urls)

    async def stop(self) -> None:
        self._server.should_exit = True
        await self._task


def _bind(host: str, port: int) -> socket.socket:
    host = host.strip("[]")
    try:
        return socket.create_server((host, port), family=socket.AF_INET6 if ":" in host else socket.AF_INET)
    except OSError as e:
        raise RuntimeError(
            f"the service pool front cannot listen on {host}:{port} ({e}); with --service-pool-port, a front of an "
            "earlier rollout executor on this node may still hold it"
        ) from e


def _published_host(*, bind_host: str | None, node_ip: str) -> str:
    """The host callers reach the front on: the node's external address, else the bound one unless it is a wildcard."""
    if external := get_node_external_ip():
        return external
    if bind_host is None:
        return node_ip
    with contextlib.suppress(ValueError):
        if ipaddress.ip_address(bind_host.strip("[]")).is_unspecified:
            return node_ip
    return bind_host
