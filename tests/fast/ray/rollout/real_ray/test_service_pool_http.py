"""A service pool's real Ray worker, served over HTTP by a real rollout executor on its dedicated loop, beside the
reward calls its rollout functions make on that loop."""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path

import httpx
import pytest
import ray
from tests.ci.ci_register import register_cpu_ci
from tests.fast.ray.rollout.conftest import FakeInferenceTopologyProvider, make_rollout_config
from tests.fast.utils.workers.conftest import worker_manager_args
from tests.fast.utils.workers.real_ray.conftest import (
    kill_named_worker_manager,
    kill_quietly,
    wait_until_named_manager_is_gone,
)

import miles.ray.rollout.rollout_executor as rexec
from miles.ray.rollout.reward_pool import RewardPoolClient
from miles.ray.rollout.rollout_executor import RolloutExecutor
from miles.ray.specs.reward import RewardPoolSpec, reward_pool_id, reward_worker_name
from miles.utils.args.component_rollout import InferenceRuntimeImmutState
from miles.utils.args.configs.reward_pool import RewardPoolConfig
from miles.utils.workers.backend_capability.ray import RayBackendCapability
from miles.utils.workers.ray_worker_manager import RayWorkerManager
from miles.utils.workers.rpc.server.worker_loop import _DedicatedWorkerLoop
from miles.utils.workers.types import WorkerCommBackend
from miles.utils.workers.worker_provider.ray import RayWorkerProvider

register_cpu_ci(est_time=120, suite="stage-b-cpu", labels=["rollout"])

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


class ScoreOnly:
    def __init__(self, *, device) -> None:
        pass

    def score_batch(self, outputs, prompts):
        return [0.0 for _ in outputs]


class SlowTool:
    """Answers each call and score with the batch it came in and this process's pid."""

    def __init__(self, *, device) -> None:
        pass

    def call_batch(self, payloads):
        for payload in payloads:
            if marker := payload.get("marker"):
                Path(marker).write_text(str(os.getpid()))
            time.sleep(payload.get("sleep", 0))
        return [{"text": p["text"].upper(), "batch": len(payloads), "pid": os.getpid()} for p in payloads]

    def score_batch(self, outputs, prompts):
        return [float(len(outputs)) for _ in outputs]


@pytest.fixture
def worker_manager(ray_local_mode):
    kill_named_worker_manager()
    wait_until_named_manager_is_gone()
    handle = RayWorkerManager.launch(
        worker_manager_args(env_report_interval_seconds=0.0),
        RewardPoolSpec.create(make_rollout_config().model_copy(update={"reward_pools": [_CONFIG, _SCORER_CONFIG]})),
        {},
        comm_backend=WorkerCommBackend.RAY,
    )
    yield handle
    kill_quietly(handle)
    kill_named_worker_manager()
    wait_until_named_manager_is_gone()


class _Executor:
    """A real RolloutExecutor driven on its own dedicated loop, as the RPC server drives it in a run."""

    def __init__(self, executor: RolloutExecutor, loop: _DedicatedWorkerLoop, rollout_inputs: list) -> None:
        self.executor, self.loop, self.rollout_inputs = executor, loop, rollout_inputs

    async def run(self, method, **kwargs):
        return await self.loop.call(method=method, kwargs=kwargs, is_async=True)

    @property
    def pool(self) -> RewardPoolClient:
        return self.rollout_inputs[0].reward_pools["tool"]


class _NoRollout:
    def dispose(self) -> None:
        pass


@pytest.fixture
def stub_executor_setup(monkeypatch) -> list:
    rollout_inputs: list = []

    async def _no_router(args, **kwargs):
        return {}

    def _capture_rollout_input(input, path):
        rollout_inputs.append(input)
        return _NoRollout()

    monkeypatch.setattr(rexec, "configure_logger", lambda *args, **kwargs: None)
    monkeypatch.setattr(rexec, "init_tracking", lambda *args, **kwargs: None)
    monkeypatch.setattr(rexec, "init_http_client", lambda args: None)
    monkeypatch.setattr(rexec, "resolve_router_addrs", _no_router)
    monkeypatch.setattr(rexec, "wait_session_server_ready", _no_router)
    monkeypatch.setattr(rexec, "load_function", lambda path: lambda *args, **kwargs: None)
    monkeypatch.setattr(rexec, "load_rollout_function", _capture_rollout_input)
    monkeypatch.setattr("miles.ray.rollout.service_pool_front._SHUTDOWN_GRACE_SECONDS", 0.5)
    monkeypatch.setenv("MILES_HOST_IP", "127.0.0.1")
    monkeypatch.setenv("MILES_SERVICE_POOLS", "{}")
    return rollout_inputs


@pytest.fixture
async def executor(worker_manager, stub_executor_setup):
    capability = RayBackendCapability(worker_manager_handle=worker_manager)
    executor = RolloutExecutor(
        args=_args(),
        router_providers=[],
        session_server_provider=None,
        inference_controller_provider=FakeInferenceTopologyProvider(
            InferenceRuntimeImmutState(engine_count=1, gpu_count=1)
        ),
        reward_pools={
            config.name: RewardPoolClient(config=config, capability=capability, ready_timeout=120.0)
            for config in (_CONFIG, _SCORER_CONFIG)
        },
    )
    loop = _DedicatedWorkerLoop()
    wrapped = _Executor(executor, loop, stub_executor_setup)
    await wrapped.run(executor.init)
    yield wrapped
    await wrapped.run(executor.dispose)
    await loop.close()


def _args(**overrides):
    return make_rollout_config(
        sglang_router_ip="127.0.0.1",
        sglang_router_port=30000,
        use_wandb=False,
        use_tensorboard=False,
        use_mlflow=False,
        use_distributed_post=False,
        **overrides,
    )


def _actor(worker_manager, name: str = _CONFIG.name) -> ray.actor.ActorHandle:
    provider = RayWorkerProvider(worker_manager_handle=worker_manager, pool_ids=[reward_pool_id(name)])
    return provider.get_handle(reward_worker_name(name, cell_index=0))._actor_handle


async def _http_call(url: str, payload: dict) -> dict:
    async with httpx.AsyncClient(timeout=120) as client:
        response = await client.post(f"{url}/call", json=payload)
    response.raise_for_status()
    return response.json()["result"]


async def test_http_calls_and_reward_calls_share_the_rollouts_pool_client_and_batch_by_kind(executor):
    url = executor.rollout_inputs[0].args.service_pool_urls["tool"]
    assert executor.pool is executor.executor._reward_pools["tool"]

    first, second, scores_a, scores_b = await asyncio.gather(
        _http_call(url, {"text": "a"}),
        _http_call(url, {"text": "b"}),
        executor.run(executor.pool.score, outputs=["x"], prompts=["p"]),
        executor.run(executor.pool.score, outputs=["y"], prompts=["q"]),
    )

    assert (first["text"], second["text"]) == ("A", "B") and first["batch"] == second["batch"] == 2
    assert scores_a == scores_b == [2.0]


async def test_a_worker_killed_mid_call_is_restarted_and_the_http_and_reward_calls_both_succeed(
    executor, worker_manager, tmp_path
):
    url = executor.rollout_inputs[0].args.service_pool_urls["tool"]
    marker = tmp_path / "started"
    call = asyncio.create_task(_http_call(url, {"text": "slow", "sleep": 5, "marker": str(marker)}))
    for _ in range(600):
        if marker.exists():
            break
        await asyncio.sleep(0.1)
    killed_pid = int(marker.read_text())
    killed = _actor(worker_manager)
    score = asyncio.create_task(executor.run(executor.pool.score, outputs=["x"], prompts=["p"]))

    ray.kill(killed, no_restart=True)
    result, scores = await asyncio.gather(call, score)

    assert result["text"] == "SLOW" and result["pid"] != killed_pid
    assert scores == [1.0] and _actor(worker_manager) != killed


async def test_a_typed_call_to_a_pool_without_call_batch_is_refused_and_its_worker_left_alone(
    executor, worker_manager
):
    url = executor.rollout_inputs[0].args.service_pool_urls["scorer"]
    before = _actor(worker_manager, "scorer")

    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(f"{url}/call", json={"image_path": "/x.png"})

    assert response.status_code == 501 and "ScoreOnly has no call_batch" in response.json()["detail"]
    assert _actor(worker_manager, "scorer") == before


async def test_dispose_stops_the_front_while_a_call_is_still_running(executor, tmp_path):
    url = executor.rollout_inputs[0].args.service_pool_urls["tool"]
    marker = tmp_path / "started"
    call = asyncio.create_task(_http_call(url, {"text": "slow", "sleep": 10, "marker": str(marker)}))
    for _ in range(600):
        if marker.exists():
            break
        await asyncio.sleep(0.1)

    await asyncio.wait_for(executor.run(executor.executor.dispose), timeout=10)

    with pytest.raises(httpx.HTTPError):
        await call
    with pytest.raises(httpx.ConnectError):
        await _http_call(url, {"text": "late"})


async def test_dispose_after_an_init_that_failed_past_the_front_stops_it(
    worker_manager, stub_executor_setup, monkeypatch
):
    def _broken_data_source(path):
        raise RuntimeError("data source failed to load")

    monkeypatch.setattr(rexec, "load_function", _broken_data_source)
    client = RewardPoolClient(config=_CONFIG, capability=RayBackendCapability(worker_manager_handle=worker_manager))
    executor = RolloutExecutor(
        args=_args(),
        router_providers=[],
        session_server_provider=None,
        inference_controller_provider=FakeInferenceTopologyProvider(
            InferenceRuntimeImmutState(engine_count=1, gpu_count=1)
        ),
        reward_pools={"tool": client},
    )
    loop = _DedicatedWorkerLoop()
    try:
        with pytest.raises(RuntimeError, match="data source failed to load"):
            await loop.call(method=executor.init, kwargs={}, is_async=True)
        url = executor.args.service_pool_urls["tool"]
        await loop.call(method=executor.dispose, kwargs={}, is_async=True)
    finally:
        await loop.close()

    with pytest.raises(httpx.ConnectError):
        await _http_call(url, {"text": "late"})
