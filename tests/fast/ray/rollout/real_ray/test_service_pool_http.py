"""The rollout executor as a run launches it, a native async Ray actor from RolloutExecutorSpec beside real pool workers,
serving its pools over HTTP while its rollout function scores through the same clients."""

from __future__ import annotations

import asyncio
import os
import socket
import threading
import time
import urllib.parse
from pathlib import Path

import httpx
import pytest
import ray
from tests.ci.ci_register import register_cpu_ci
from tests.fast.ray.rollout.conftest import make_rollout_config
from tests.fast.utils.workers.conftest import worker_manager_args
from tests.fast.utils.workers.real_ray.conftest import (
    kill_named_worker_manager,
    kill_quietly,
    wait_until_named_manager_is_gone,
)

from miles.ray.rollout.rollout_executor import RolloutExecutor
from miles.ray.rollout.service_pool_front import ServicePoolFront
from miles.ray.specs.reward import RewardPoolSpec, reward_pool_id, reward_worker_name
from miles.ray.specs.rollout import RolloutExecutorSpec, create_rollout_executor_handle
from miles.rollout.agentic.agent_function import call_agent_function
from miles.rollout.base_types import BaseRolloutFn, RolloutFnEvalOutput
from miles.rollout.generate_utils.service_pools import SERVICE_POOLS_ENV_VAR, service_pool_url
from miles.utils.args.configs.reward_pool import RewardPoolConfig
from miles.utils.hot_restart import wait_until_worker_not_initialized
from miles.utils.workers.backend_capability.ray import RayBackendCapability
from miles.utils.workers.ray_worker_manager import RayWorkerManager
from miles.utils.workers.types import WorkerCommBackend
from miles.utils.workers.worker_provider.ray import RayWorkerProvider

register_cpu_ci(est_time=300, suite="stage-b-cpu", labels=["rollout"])

_CONFIG = RewardPoolConfig(
    name="tool",
    scorer_path=f"{__name__}.SlowTool",
    num_workers=1,
    uses_gpu=False,
    batch_size=2,
    max_wait_ms=500,
    num_gpus_per_node=1,
)
_SCORER_CONFIG = _CONFIG.model_copy(update={"name": "scorer", "scorer_path": f"{__name__}.ScoreOnly"})

# In the executor actor's process: what its pool clients and rollout function record.
_RECORDS: list[dict] = []


class ScoreOnly:
    def __init__(self, *, device) -> None:
        pass

    def score_batch(self, outputs, prompts):
        return [0.0 for _ in outputs]


class SlowTool:
    """Answers each call and score with the batch it came in and this process's pid; a call with a `gate` path writes
    its `marker` and waits for the gate to exist."""

    def __init__(self, *, device) -> None:
        pass

    def call_batch(self, payloads):
        for payload in payloads:
            if marker := payload.get("marker"):
                Path(marker).write_text(str(os.getpid()))
            if gate := payload.get("gate"):
                deadline = time.monotonic() + 120
                while not Path(gate).exists() and time.monotonic() < deadline:
                    time.sleep(0.05)
        return [{"text": p["text"].upper(), "batch": len(payloads), "pid": os.getpid()} for p in payloads]

    def score_batch(self, outputs, prompts):
        return [float(len(outputs)) for _ in outputs]


def _where() -> dict:
    return {"loop": id(asyncio.get_running_loop()), "thread": threading.get_ident(), "pid": os.getpid()}


def _recorded(fn, **labels):
    async def wrapper(*args, **kwargs):
        _RECORDS.append(labels | _where() | {"args": [arg for arg in args if isinstance(arg, (int, str))]})
        return await fn(*args, **kwargs)

    return wrapper


class RecordingExecutor(RolloutExecutor):
    """The real executor; its pool clients also record, with where they run, each call made to them and each batch they
    send a worker."""

    def __init__(self, *, reward_pools, **kwargs) -> None:
        _RECORDS.clear()
        for name, client in reward_pools.items():
            client.call = _recorded(client.call, kind="call", pool=name)
            client.score = _recorded(client.score, kind="score", pool=name)
            client._call = _recorded(client._call, kind="sent", pool=name)
        super().__init__(reward_pools=reward_pools, **kwargs)

    async def records(self) -> dict:
        front = self._service_pool_front
        return {
            "records": list(_RECORDS),
            "method": _where(),
            "front_loop": None if front is None else id(front._task.get_loop()),
            "urls": self.args.service_pool_urls,
        }


class PoolHookFn(BaseRolloutFn):
    """Scores twice at once through the tool pool's client the executor injected, as an rm_hub reward does."""

    async def __call__(self, input) -> RolloutFnEvalOutput:
        pool = self.constructor_input.reward_pools["tool"]
        scores = await asyncio.gather(pool.score(["x"], ["p"]), pool.score(["y"], ["q"]))
        _RECORDS.append({"kind": "hook", "rollout_id": input.rollout_id, "scores": scores} | _where())
        return RolloutFnEvalOutput(data={}, metrics={})


class BrokenRolloutFn(BaseRolloutFn):
    def __init__(self, input) -> None:
        raise RuntimeError("rollout function failed to build")

    async def __call__(self, input):
        raise AssertionError("never built")


class NullDataSource:
    def __init__(self, args) -> None:
        pass


class CloseFailsDataSource(NullDataSource):
    def close(self) -> None:
        raise RuntimeError("data source close failed")


@pytest.fixture
def launch(ray_local_mode):
    """Launches the executor and the pools' workers through a worker manager, as a run does, and returns their handles."""
    managers = []

    async def _launch(*, data_source: type = NullDataSource, rollout_fn: type = PoolHookFn):
        kill_named_worker_manager()
        wait_until_named_manager_is_gone()
        config = make_rollout_config(
            starts_inference_engines=False,
            data_source_path=f"{__name__}.{data_source.__name__}",
            rollout_function_path=f"{__name__}.{rollout_fn.__name__}",
            eval_function_path=f"{__name__}.{rollout_fn.__name__}",
            use_wandb=False,
            use_tensorboard=False,
            use_mlflow=False,
            use_distributed_post=False,
        ).model_copy(update={"reward_pools": [_CONFIG, _SCORER_CONFIG]})
        spec = RolloutExecutorSpec.create(config).model_copy(update={"worker_class": f"{__name__}.RecordingExecutor"})
        manager = RayWorkerManager.launch(
            worker_manager_args(env_report_interval_seconds=0.0),
            [spec, *RewardPoolSpec.create(config)],
            {},
            comm_backend=WorkerCommBackend.RAY,
            worker_env={"MILES_HOST_IP": "127.0.0.1"},
        )
        managers.append(manager)
        executor = create_rollout_executor_handle(capability=RayBackendCapability(worker_manager_handle=manager))
        await wait_until_worker_not_initialized(executor)
        return manager, executor

    yield _launch
    for manager in managers:
        kill_quietly(manager)
    kill_named_worker_manager()
    wait_until_named_manager_is_gone()


@pytest.fixture
async def running(launch):
    manager, executor = await launch()
    await executor.init()
    return manager, executor, (await executor.records())["urls"]


def _worker(manager, name: str = "tool") -> ray.actor.ActorHandle:
    provider = RayWorkerProvider(worker_manager_handle=manager, pool_ids=[reward_pool_id(name)])
    return provider.get_handle(reward_worker_name(name, cell_index=0))._actor_handle


async def _http_call(url: str, payload: dict) -> dict:
    async with httpx.AsyncClient(timeout=120) as client:
        response = await client.post(f"{url}/call", json=payload)
    response.raise_for_status()
    return response.json()["result"]


async def _until(predicate, *, what: str, timeout: float = 120):
    """Polls a record, not the clock: returns once `predicate` holds."""
    deadline = time.monotonic() + timeout
    while not (found := await predicate()):
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        await asyncio.sleep(0.05)
    return found


def _of(records: dict, kind: str, **fields) -> list[dict]:
    return [r for r in records["records"] if r["kind"] == kind and all(r.get(k) == v for k, v in fields.items())]


def _listening(url: str) -> bool:
    parts = urllib.parse.urlsplit(url)
    try:
        socket.create_connection((parts.hostname, parts.port), timeout=2).close()
    except ConnectionRefusedError:
        return False
    return True


async def test_http_calls_and_reward_calls_run_on_the_executors_one_loop_and_batch_by_kind(running):
    manager, executor, urls = running

    first, second, _ = await asyncio.gather(
        _http_call(urls["tool"], {"text": "a"}), _http_call(urls["tool"], {"text": "b"}), executor.eval(rollout_id=1)
    )
    records = await executor.records()

    assert (first["text"], second["text"]) == ("A", "B") and first["batch"] == second["batch"] == 2
    assert [r["scores"] for r in _of(records, "hook")] == [[[2.0], [2.0]]]
    sent = [r["args"][1] for r in _of(records, "sent")]
    assert sorted(sent) == ["call_batch", "score_batch"]
    places = [{k: r[k] for k in ("loop", "thread", "pid")} for r in records["records"]]
    assert {k: records["method"][k] for k in ("loop", "thread", "pid")} == places[0]
    assert all(place == places[0] for place in places) and records["front_loop"] == records["method"]["loop"]
    assert _of(records, "call") and _of(records, "score")


async def test_a_worker_killed_with_an_http_call_running_and_a_score_queued_restarts_and_both_succeed(
    running, tmp_path
):
    manager, executor, urls = running
    marker, gate = tmp_path / "started", tmp_path / "gate"
    call = asyncio.create_task(_http_call(urls["tool"], {"text": "slow", "marker": str(marker), "gate": str(gate)}))
    await _until(lambda: asyncio.sleep(0, marker.exists()), what="the HTTP call running in the worker")
    killed_pid, killed = int(marker.read_text()), _worker(manager)
    scored = asyncio.create_task(executor.eval(rollout_id=2))

    async def score_sent():
        return _of(await executor.records(), "sent", pool="tool", args=[0, "score_batch"])

    await _until(score_sent, what="the score batch sent to the busy worker")
    assert not gate.exists() and not call.done() and not scored.done()
    ray.kill(killed, no_restart=True)
    gate.touch()
    result, _ = await asyncio.gather(call, scored)
    records = await executor.records()

    assert result["text"] == "SLOW" and result["pid"] != killed_pid and _worker(manager) != killed
    assert _of(records, "hook", rollout_id=2)[0]["scores"] == [[2.0], [2.0]]
    # Each batch was sent once; the client's restart and resend happen inside that send.
    assert [r["args"] for r in _of(records, "sent", pool="tool")] == [[0, "call_batch"], [0, "score_batch"]]


async def test_a_typed_call_to_a_pool_without_call_batch_is_refused_and_its_worker_left_alone(running):
    manager, executor, urls = running
    before = _worker(manager, "scorer")

    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(f"{urls['scorer']}/call", json={"image_path": "/x.png"})
    records = await executor.records()

    assert response.status_code == 501 and "ScoreOnly has no call_batch" in response.json()["detail"]
    assert _worker(manager, "scorer") == before and len(_of(records, "sent", pool="scorer")) == 1


async def test_dispose_stops_the_front_while_a_call_is_still_running(running, tmp_path):
    manager, executor, urls = running
    marker = tmp_path / "started"
    call = asyncio.create_task(
        _http_call(urls["tool"], {"text": "slow", "marker": str(marker), "gate": str(tmp_path / "never")})
    )
    await _until(lambda: asyncio.sleep(0, marker.exists()), what="the HTTP call running in the worker")

    await asyncio.wait_for(executor.dispose(), timeout=60)

    with pytest.raises(httpx.HTTPStatusError, match="500"):
        await call
    assert not _listening(urls["tool"])


@pytest.mark.parametrize("partial", [False, True])
async def test_a_dispose_whose_data_source_close_fails_still_stops_the_front(launch, partial):
    manager, executor = await launch(
        data_source=CloseFailsDataSource, rollout_fn=BrokenRolloutFn if partial else PoolHookFn
    )
    if partial:
        with pytest.raises(RuntimeError, match="rollout function failed to build"):
            await executor.init()
    else:
        await executor.init()
    urls = (await executor.records())["urls"]

    with pytest.raises(RuntimeError, match="data source close failed"):
        await executor.dispose()

    assert not _listening(urls["tool"])
    assert (await executor.records())["method"]["pid"] > 0


async def test_an_init_that_fails_after_the_front_started_stops_it_without_a_dispose(launch):
    manager, executor = await launch(rollout_fn=BrokenRolloutFn)

    with pytest.raises(RuntimeError, match="rollout function failed to build"):
        await executor.init()
    records = await executor.records()

    assert records["urls"] and not _listening(records["urls"]["tool"])
    assert records["front_loop"] is None and records["method"]["pid"] > 0


class _UpperPool:
    async def call(self, payload: dict) -> dict:
        return {"upper": payload["text"].upper()}


async def _agent_calls_the_tool(**kwargs) -> dict:
    """An agent function: it has no args, so it finds the pool through the environment it inherited."""
    async with httpx.AsyncClient(timeout=10) as client:
        response = await client.post(f"{service_pool_url('tool')}/call", json={"text": kwargs["prompt"]})
    return response.json()


async def test_an_agent_in_a_child_process_finds_the_pool_by_name_and_calls_it(monkeypatch):
    monkeypatch.setenv("MILES_HOST_IP", "127.0.0.1")
    monkeypatch.delenv("MILES_NODE_EXTERNAL_IP", raising=False)
    monkeypatch.setenv(SERVICE_POOLS_ENV_VAR, "{}")
    front = await ServicePoolFront.start({"tool": _UpperPool()}, bind_host=None, port=None)
    try:
        result = await call_agent_function(_agent_calls_the_tool, mode="subproc", prompt="child")
    finally:
        await front.stop()

    assert result == {"result": {"upper": "CHILD"}}
