import asyncio
import json
import os
import signal
import socket
from argparse import Namespace

import httpx
import pytest

from miles.ray.rollout import service_pool_front
from miles.ray.rollout.service_pool_front import ServicePoolFront
from miles.rollout.agentic.agent_function import call_agent_function
from miles.rollout.generate_utils.service_pools import SERVICE_POOLS_ENV_VAR, service_pool_url
from miles.utils.retry_utils import NonRetryableError
from miles.utils.workers.worker_handle import WorkerUnreachableError


class _Pool:
    def __init__(self, error: BaseException | None = None, *, hang: bool = False) -> None:
        self.error, self.hang, self.calls = error, hang, []

    async def call(self, payload: dict):
        self.calls.append(payload)
        if self.hang:
            await asyncio.Event().wait()
        if self.error is not None:
            raise self.error
        return {"upper": payload["text"].upper()}


@pytest.fixture(autouse=True)
def _node(monkeypatch):
    monkeypatch.setenv("MILES_HOST_IP", "127.0.0.1")
    monkeypatch.delenv("MILES_NODE_EXTERNAL_IP", raising=False)
    # Set, not deleted, so the value the front publishes is undone after each test.
    monkeypatch.setenv(SERVICE_POOLS_ENV_VAR, "{}")


async def _post(url: str, body) -> httpx.Response:
    async with httpx.AsyncClient(timeout=10) as client:
        return await client.post(f"{url}/call", json=body)


async def test_a_pool_is_found_by_name_and_called_over_http():
    tool = _Pool()
    front = await ServicePoolFront.start({"tool": tool}, bind_host=None, port=None)
    try:
        url = service_pool_url("tool")
        response = await _post(url, {"text": "abc"})
        async with httpx.AsyncClient() as client:
            listing = (await client.get(url.rsplit("/pools/", 1)[0] + "/pools")).json()
    finally:
        await front.stop()

    assert url.startswith("http://127.0.0.1:") and url.endswith("/pools/tool")
    assert response.status_code == 200 and response.json() == {"result": {"upper": "ABC"}}
    assert listing == {"pools": {"tool": url}} == {"pools": json.loads(_env())}
    assert service_pool_url("tool", args=Namespace(service_pool_urls=front.urls)) == url


@pytest.mark.parametrize(
    "pool, body, status, detail",
    [
        (_Pool(), ["not", "an", "object"], 422, ""),
        (_Pool(NotImplementedError("pool object Scorer has no call_batch")), {"text": "a"}, 501, "no call_batch"),
        (_Pool(WorkerUnreachableError("actor died")), {"text": "a"}, 503, "actor died"),
        (_Pool(KeyError("text")), {"text": "a"}, 500, "KeyError('text')"),
    ],
)
async def test_each_failure_answers_its_own_status(pool, body, status, detail):
    front = await ServicePoolFront.start({"tool": pool}, bind_host=None, port=None)
    try:
        response = await _post(front.urls["tool"], body)
    finally:
        await front.stop()

    assert response.status_code == status and detail in json.dumps(response.json())


async def test_an_unknown_pool_is_refused_over_http_and_by_the_lookup():
    front = await ServicePoolFront.start({"tool": _Pool()}, bind_host=None, port=None)
    try:
        response = await _post(front.urls["tool"].replace("/tool", "/depth"), {"text": "a"})
    finally:
        await front.stop()

    assert response.status_code == 404 and "['tool']" in response.json()["detail"]
    with pytest.raises(NonRetryableError, match=r"no service pool 'depth'; the run's pools are \['tool'\]"):
        service_pool_url("depth")
    with pytest.raises(NonRetryableError, match=r"the run's pools are \[\]"):
        service_pool_url("tool", args=Namespace(service_pool_urls=None))


async def test_a_wildcard_bind_publishes_the_node_address_and_an_external_one_wins(monkeypatch):
    front = await ServicePoolFront.start({"tool": _Pool()}, bind_host="0.0.0.0", port=None)
    try:
        assert front.urls["tool"].startswith("http://127.0.0.1:")
        assert (await _post(front.urls["tool"], {"text": "a"})).status_code == 200
    finally:
        await front.stop()

    monkeypatch.setenv("MILES_NODE_EXTERNAL_IP", "agents.example.org")
    front = await ServicePoolFront.start({"tool": _Pool()}, bind_host=None, port=None)
    await front.stop()

    assert front.urls["tool"].startswith("http://agents.example.org:")


async def test_an_ipv6_front_publishes_a_bracketed_url_it_answers_on():
    try:
        socket.create_server(("::1", 0), family=socket.AF_INET6).close()
    except OSError:
        pytest.skip("this host has no IPv6 loopback")
    front = await ServicePoolFront.start({"tool": _Pool()}, bind_host="::1", port=None)
    try:
        response = await _post(front.urls["tool"], {"text": "a"})
    finally:
        await front.stop()

    assert front.urls["tool"].startswith("http://[::1]:") and response.status_code == 200


async def test_a_second_front_on_a_port_in_use_fails_and_publishes_nothing():
    first = await ServicePoolFront.start({"tool": _Pool()}, bind_host=None, port=None)
    port = int(first.urls["tool"].split(":")[2].split("/")[0])
    try:
        with pytest.raises(RuntimeError, match=f"cannot listen on 127.0.0.1:{port}.*--service-pool-port"):
            await ServicePoolFront.start({"other": _Pool()}, bind_host=None, port=port)
        assert json.loads(_env()) == first.urls
    finally:
        await first.stop()


async def test_the_front_leaves_the_process_signal_handlers_alone():
    before = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    front = await ServicePoolFront.start({"tool": _Pool()}, bind_host=None, port=None)
    during = {sig: signal.getsignal(sig) for sig in before}
    await front.stop()

    assert before == during == {sig: signal.getsignal(sig) for sig in before}


async def test_stopping_with_a_call_in_progress_ends_it_within_the_grace(monkeypatch):
    monkeypatch.setattr(service_pool_front, "_SHUTDOWN_GRACE_SECONDS", 0.5)
    front = await ServicePoolFront.start({"tool": _Pool(hang=True)}, bind_host=None, port=None)
    pending = asyncio.create_task(_post(front.urls["tool"], {"text": "a"}))
    await asyncio.sleep(0.3)

    await asyncio.wait_for(front.stop(), timeout=5)

    # uvicorn cancels the call once the grace is over and answers 500 if nothing was sent yet.
    assert (await pending).status_code == 500


async def _agent_calls_the_tool(**kwargs) -> dict:
    """An agent function: it has no args, so it finds the pool through the environment it inherited."""
    async with httpx.AsyncClient(timeout=10) as client:
        response = await client.post(f"{service_pool_url('tool')}/call", json={"text": kwargs["prompt"]})
    return response.json()


async def test_an_agent_in_a_child_process_finds_the_pool_by_name_and_calls_it():
    front = await ServicePoolFront.start({"tool": _Pool()}, bind_host=None, port=None)
    try:
        result = await call_agent_function(_agent_calls_the_tool, mode="subproc", prompt="child")
    finally:
        await front.stop()

    assert result == {"result": {"upper": "CHILD"}}


def _env() -> str:
    return os.environ[SERVICE_POOLS_ENV_VAR]
