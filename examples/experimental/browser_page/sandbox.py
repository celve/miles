"""Where an episode's page server runs: a sandbox on an E2B-compatible service (AgentENV), or a local process.

``open_sandbox(spec)`` yields a ``PageClient`` on a healthy server and closes the sandbox on every exit path,
cancellation included. A create that fails or a server that never turns healthy raises ``InfraAbort``.

- ``e2b``: a sandbox from ``spec.template`` (``template/build_template.py`` builds it, or a recipe's derived one),
  created under a rollout-wide limit of ``spec.create_concurrency``, its starts at least ``spec.create_interval_s``
  apart across the rollout, at most ``spec.max_live`` episode slots at once across the rollout (one held from before the
  create until the kill returns), with ownership metadata and a TTL that a keepalive re-arms until close, so a sandbox
  whose kill fails or whose process dies expires within ``ttl_s``. Endpoint and key as ``template/build_template.py``
  documents.
- ``local``: ``server/page_server.py`` in a child process on a free port, which needs Playwright's Chromium on this
  host; for tests and for hosts without a sandbox service.

Each sandbox carries its run's ``miles-run`` label (``miles.rollout.agentic.sandbox_run``), by which a launcher kills
the ones a stopped run left running.
"""

import asyncio
import contextlib
import getpass
import logging
import os
import socket
import sys
import tempfile
import uuid
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from examples.experimental.browser_page.page_client import PageClient
from examples.experimental.browser_page.template import build_template

from miles.rollout.agentic.errors import InfraAbort
from miles.rollout.agentic.rollout_limits import rollout_semaphore
from miles.rollout.agentic.sandbox_run import run_labels

logger = logging.getLogger(__name__)

SERVER_SCRIPT = Path(__file__).resolve().parent / "server" / "page_server.py"
OWNER_ENV = "BROWSER_PAGE_OWNER"
CREATE_LABEL = "browser-page-create"
_KEEPALIVE_BEATS_PER_TTL = 6
_LOCAL_STOP_TIMEOUT_S = 10.0


@dataclass(frozen=True)
class SandboxSpec:
    provider: Literal["e2b", "local"] = "e2b"
    template: str | None = None
    # the local server's adapter module and the directory it imports from (a derived template bakes both in)
    adapter: str | None = None
    adapter_dir: str | None = None
    ttl_s: int = 900
    ready_timeout_s: float = 120.0
    request_timeout_s: float = 120.0
    create_concurrency: int = 8
    # AgentENV fails some readiness checks when many creates land in the same second; 0.5 s apart held 160
    create_interval_s: float = 0.5
    create_timeout_s: float = 60.0
    # episode slots across the rollout, each held from before the create until the kill returns; None leaves them unbounded
    max_live: int | None = None
    scheme: str = "http"
    metadata: Mapping[str, str] = field(default_factory=dict)


@contextlib.asynccontextmanager
async def open_sandbox(spec: SandboxSpec) -> AsyncIterator[PageClient]:
    opener = {"e2b": _open_e2b, "local": _open_local}.get(spec.provider)
    if opener is None:
        raise ValueError(f"unknown browser-page sandbox provider {spec.provider!r}")
    async with opener(spec) as client:
        yield client


def sandbox_metadata(spec: SandboxSpec) -> dict[str, str]:
    """Ownership labels: who launched the sandbox and for which run, for sweeps on a shared service."""
    try:
        user = getpass.getuser()
    except Exception:
        user = "unknown"
    return {"browser-page-owner": os.environ.get(OWNER_ENV) or user, **run_labels(), **spec.metadata}


@contextlib.asynccontextmanager
async def _open_e2b(spec: SandboxSpec) -> AsyncIterator[PageClient]:
    if not spec.template:
        raise ValueError("an e2b browser-page sandbox needs spec.template")
    async with _live_slot(spec.max_live), _e2b_page(spec) as client:
        yield client


@contextlib.asynccontextmanager
async def _live_slot(max_live: int | None) -> AsyncIterator[None]:
    if max_live is None:
        yield
        return
    async with rollout_semaphore("browser-page-e2b-live", max_live):
        yield


@contextlib.asynccontextmanager
async def _e2b_page(spec: SandboxSpec) -> AsyncIterator[PageClient]:
    sandbox = await _create_e2b(spec)
    keepalive = asyncio.create_task(_keepalive(sandbox, spec.ttl_s))
    try:
        client = PageClient(
            f"{spec.scheme}://{sandbox.get_host(build_template.PORT)}",
            traffic_token=sandbox.traffic_access_token,
            timeout_s=spec.request_timeout_s,
        )
        try:
            await client.wait_healthy(spec.ready_timeout_s)
            yield client
        finally:
            await client.aclose()
    finally:
        keepalive.cancel()
        await _kill_e2b(sandbox)


async def _create_e2b(spec: SandboxSpec):
    from e2b import AsyncSandbox  # optional dependency: the local provider and the tests run without the SDK

    async with rollout_semaphore("browser-page-e2b-create", spec.create_concurrency):
        await _pace_create(spec.create_interval_s)
        create_id = uuid.uuid4().hex
        try:
            opts = build_template.api_opts()
            create = asyncio.ensure_future(
                AsyncSandbox.create(
                    template=spec.template,
                    timeout=spec.ttl_s,
                    metadata={**sandbox_metadata(spec), CREATE_LABEL: create_id},
                    request_timeout=spec.create_timeout_s,
                    **opts,
                )
            )
            try:
                return await asyncio.shield(create)
            except asyncio.CancelledError:
                await _kill_created(create, create_id, opts)
                raise
            except Exception:
                await _kill_labelled(create_id, opts)
                raise
        except asyncio.CancelledError:
            raise
        except Exception as e:
            raise InfraAbort("BrowserSandboxCreateFailed", f"create from {spec.template}: {e!r}") from e


async def _kill_created(create: asyncio.Future, create_id: str, opts: dict) -> None:
    """Kill the sandbox of a create cancelled in flight, which the service may already have made."""
    try:
        sandbox = await create
    except Exception:
        await _kill_labelled(create_id, opts)
        return
    await _kill_e2b(sandbox)


async def _kill_labelled(create_id: str, opts: dict) -> None:
    """Kill what a create that got no sandbox back may still have made, found by that create's own label."""
    from e2b import AsyncSandbox, SandboxQuery

    try:
        paginator = AsyncSandbox.list(query=SandboxQuery(metadata={CREATE_LABEL: create_id}), **opts)
        while paginator.has_next:
            for info in await paginator.next_items():
                await AsyncSandbox.kill(info.sandbox_id, **opts)
    except Exception as e:
        logger.warning(f"sweeping failed browser-page create {create_id} failed, its TTL reclaims what it made: {e!r}")


async def _pace_create(interval_s: float) -> None:
    """Hold the rollout's one pacing slot for *interval_s*, so the next create starts no sooner than that after this one."""
    if interval_s > 0:
        async with rollout_semaphore("browser-page-e2b-create-pace", 1):
            await asyncio.sleep(interval_s)


async def _keepalive(sandbox, ttl_s: int) -> None:
    while True:
        await asyncio.sleep(ttl_s / _KEEPALIVE_BEATS_PER_TTL)
        try:
            await sandbox.set_timeout(ttl_s)
        except Exception as e:
            logger.warning(f"keepalive of browser-page sandbox {sandbox.sandbox_id} failed: {e!r}")


async def _kill_e2b(sandbox) -> None:
    try:
        await sandbox.kill()
    except Exception as e:
        logger.warning(f"browser-page sandbox {sandbox.sandbox_id} not killed, its TTL reclaims it: {e!r}")


@contextlib.asynccontextmanager
async def _open_local(spec: SandboxSpec) -> AsyncIterator[PageClient]:
    port = _free_port()
    command = [sys.executable, str(SERVER_SCRIPT), "--host", "127.0.0.1", "--port", str(port)]
    if spec.adapter:
        command += ["--adapter", spec.adapter]
    env = dict(os.environ)
    if spec.adapter_dir:
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [spec.adapter_dir, env.get("PYTHONPATH")]))
    with tempfile.TemporaryFile() as log:
        try:
            proc = await asyncio.create_subprocess_exec(
                *command, env=env, stdin=asyncio.subprocess.DEVNULL, stdout=log, stderr=log
            )
        except OSError as e:
            raise InfraAbort("BrowserSandboxCreateFailed", f"{command}: {e!r}") from e
        client = PageClient(f"http://127.0.0.1:{port}", timeout_s=spec.request_timeout_s)
        try:
            await _wait_local_healthy(proc, client, spec.ready_timeout_s, log)
            yield client
        finally:
            await client.aclose()
            await _stop_local(proc)


async def _wait_local_healthy(proc, client: PageClient, timeout_s: float, log) -> None:
    health = asyncio.ensure_future(client.wait_healthy(timeout_s))
    exited = asyncio.ensure_future(proc.wait())
    try:
        await asyncio.wait([health, exited], return_when=asyncio.FIRST_COMPLETED)
        healthy = health.done()
    finally:
        for task in (health, exited):
            task.cancel()
    if not healthy:
        log.seek(0)
        tail = log.read()[-2000:].decode(errors="replace")
        raise InfraAbort("BrowserSandboxCreateFailed", f"page server exited {proc.returncode}: {tail}")
    health.result()


async def _stop_local(proc) -> None:
    if proc.returncode is not None:
        return
    proc.terminate()
    try:
        await asyncio.wait_for(proc.wait(), _LOCAL_STOP_TIMEOUT_S)
    except TimeoutError:
        proc.kill()
        await proc.wait()


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]
