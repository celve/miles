import asyncio
import json
import os
import signal
import socket
from argparse import Namespace

import httpx
import pytest
from tests.fast.ray.rollout.test_reward_pool import _client, _Cluster, _config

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
    assert listing == {"pools": {"tool": url}, "external_pools": {}} and json.loads(_env()) == {"tool": url}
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


@pytest.mark.parametrize(
    "bind_host, needs, published",
    [
        (None, None, "127.0.0.1"),
        ("127.0.0.2", "127.0.0.2", "127.0.0.2"),
        ("localhost", None, "127.0.0.1"),
        ("0.0.0.0", None, "127.0.0.1"),
        ("::", "::1", "127.0.0.1"),
        ("::1", "::1", "[::1]"),
    ],
)
async def test_every_local_url_the_front_publishes_answers(bind_host, needs, published):
    if needs is not None and not _can_bind(needs):
        pytest.skip(f"this host cannot bind {needs}")
    front = await ServicePoolFront.start({"tool": _Pool(), "judge": _Pool()}, bind_host=bind_host, port=None)
    try:
        statuses = [(await _post(url, {"text": "a"})).status_code for url in front.urls.values()]
    finally:
        await front.stop()

    assert all(url.startswith(f"http://{published}:") for url in front.urls.values())
    assert statuses == [200, 200] and json.loads(_env()) == front.urls


@pytest.mark.parametrize(
    "node_ip, bind_host, dualstack, refusal",
    [
        ("::1", "0.0.0.0", True, "0.0.0.0 listens on IPv4 only.*address ::1; bind ::"),
        ("127.0.0.1", "::", False, ":: listens on IPv6 only.*address 127.0.0.1; bind 0.0.0.0"),
    ],
)
async def test_a_wildcard_that_cannot_answer_on_the_node_address_is_refused(
    monkeypatch, node_ip, bind_host, dualstack, refusal
):
    monkeypatch.setenv("MILES_HOST_IP", node_ip)
    monkeypatch.setattr(socket, "has_dualstack_ipv6", lambda: dualstack)

    with pytest.raises(RuntimeError, match=refusal):
        await ServicePoolFront.start({"tool": _Pool()}, bind_host=bind_host, port=None)


async def test_an_external_address_is_listed_apart_and_answers_when_it_routes_to_the_front(monkeypatch):
    if not _can_bind("127.0.0.2"):
        pytest.skip("this host cannot bind 127.0.0.2")
    monkeypatch.setenv("MILES_NODE_EXTERNAL_IP", "127.0.0.2")
    front = await ServicePoolFront.start({"tool": _Pool()}, bind_host="0.0.0.0", port=None)
    try:
        assert front.urls["tool"].startswith("http://127.0.0.1:") and json.loads(_env()) == front.urls
        local = await _post(front.urls["tool"], {"text": "a"})
        external = await _post(front.external_urls["tool"], {"text": "a"})
        async with httpx.AsyncClient() as client:
            listing = (await client.get(front.urls["tool"].rsplit("/", 1)[0])).json()
    finally:
        await front.stop()

    assert front.external_urls["tool"].startswith("http://127.0.0.2:")
    assert local.status_code == external.status_code == 200
    assert listing == {"pools": front.urls, "external_pools": front.external_urls}


async def _startup_fails(self, sockets=None):
    raise RuntimeError("startup broke")


@pytest.mark.parametrize("failure", ["external", "app", "startup"])
async def test_a_start_that_fails_after_binding_leaves_nothing_listening(monkeypatch, failure):
    port = _free_port()
    if failure == "external":
        monkeypatch.setattr(service_pool_front, "get_node_external_ip", _raise_app_broke)
    elif failure == "app":
        monkeypatch.setattr(service_pool_front, "create_service_pool_app", _raise_app_broke)
    else:
        monkeypatch.setattr(service_pool_front._Server, "startup", _startup_fails)

    with pytest.raises(RuntimeError, match="broke") as raised:
        await ServicePoolFront.start({"tool": _Pool()}, bind_host=None, port=port)

    # While the error, and so the failed start's frame, is still alive.
    assert raised.value is not None
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection(("127.0.0.1", port), timeout=2).close()
    assert json.loads(_env()) == {}


@pytest.mark.parametrize("stage", ["created", "starting", "serving"])
async def test_a_cancelled_start_closes_its_listener_and_every_connection_it_holds(monkeypatch, caplog, stage):
    monkeypatch.setattr(service_pool_front, "_START_POLL_INTERVAL_SECONDS", 30)  # start returns only when cancelled
    port = _free_port()
    held = []
    start = asyncio.create_task(ServicePoolFront.start({"tool": _Pool()}, bind_host=None, port=port))
    create_task = asyncio.create_task

    # Holds a connection and cancels start the moment start creates uvicorn's task.
    def create_then_cancel(coro, **kwargs):
        if asyncio.current_task() is start:
            held.append(socket.create_connection(("127.0.0.1", port)))
            start.cancel()
        return create_task(coro, **kwargs)

    if stage == "created":
        monkeypatch.setattr(asyncio, "create_task", create_then_cancel)
    began = asyncio.get_running_loop().time()
    await asyncio.sleep(0)
    if stage != "created":
        # Bound, while uvicorn has not run yet; a blocking connect lands in the backlog without yielding to it.
        held.append(socket.create_connection(("127.0.0.1", port)))
    held[0].setblocking(False)
    if stage == "serving":
        assert (await _request(held[0])).startswith(b"HTTP/1.1 200")
    if stage != "created":
        start.cancel()

    with pytest.raises(asyncio.CancelledError):
        await start
    took = asyncio.get_running_loop().time() - began
    after = await _request(held[0])
    await asyncio.sleep(0.3)

    assert {
        "held connection answers": after[:12],
        "start ended within 2 s": took < 2,
        "accept readers": len(_accept_readers()),
        "asyncio messages": [r.getMessage() for r in caplog.records if r.name == "asyncio"],
        "other tasks": [task for task in asyncio.all_tasks() if task is not asyncio.current_task()],
    } == {
        "held connection answers": b"",
        "start ended within 2 s": True,
        "accept readers": 0,
        "asyncio messages": [],
        "other tasks": [],
    }
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection(("127.0.0.1", port), timeout=2).close()
    assert json.loads(_env()) == {}
    held[0].close()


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


async def test_a_partial_batch_still_waiting_at_shutdown_never_reaches_the_worker(monkeypatch):
    monkeypatch.setattr(service_pool_front, "_SHUTDOWN_GRACE_SECONDS", 0.5)
    cluster = _Cluster(num_workers=1)
    # The batch would be sent after the grace is over.
    client = _client(cluster, _config(num_workers=1, batch_size=8, max_wait_ms=2_000))
    front = await ServicePoolFront.start({"tool": client}, bind_host=None, port=None)
    pending = asyncio.create_task(_post(front.urls["tool"], {"text": "a"}))
    await asyncio.wait_for(_held(client), timeout=5)

    await asyncio.wait_for(front.stop(), timeout=5)
    response = await pending
    timer = client._flush_timers["call_batch"]
    assert not timer.cancelled() and asyncio.get_running_loop().time() < timer.when()
    # What the timer does once it fires.
    client._flush("call_batch")
    await asyncio.gather(*list(client._sends))

    assert response.status_code == 500 and cluster.calls == []


async def _held(client) -> None:
    while not client._pending["call_batch"]:
        await asyncio.sleep(0.01)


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


def _raise_app_broke(*args, **kwargs):
    raise RuntimeError("app broke")


async def _request(sock: socket.socket) -> bytes:
    """One request on a held keep-alive connection: the start of its answer, or b"" once the server closed it."""
    loop = asyncio.get_running_loop()
    body = b'{"text": "a"}'
    head = b"POST /pools/tool/call HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n"
    try:
        await loop.sock_sendall(sock, head % len(body) + body)
        return await asyncio.wait_for(loop.sock_recv(sock, 65536), 5)
    except (ConnectionResetError, BrokenPipeError):
        return b""


def _accept_readers() -> list:
    """Listening sockets the running loop still accepts on."""
    selector = getattr(asyncio.get_running_loop(), "_selector", None)
    keys = [] if selector is None else selector.get_map().values()
    return [
        key for key in keys if getattr(getattr(key.data[0], "_callback", None), "__name__", "") == "_accept_connection"
    ]


def _can_bind(host: str) -> bool:
    try:
        socket.create_server((host, 0), family=socket.AF_INET6 if ":" in host else socket.AF_INET).close()
    except OSError:
        return False
    return True


def _free_port() -> int:
    with socket.create_server(("127.0.0.1", 0)) as sock:
        return sock.getsockname()[1]
