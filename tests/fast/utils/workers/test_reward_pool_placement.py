"""Service pool workers placed through the worker manager's shared placement code, on a fake Ray cluster."""

import pytest
from tests.fast.ray.rollout.conftest import make_rollout_config
from tests.fast.utils.workers.conftest import worker_manager_args
from tests.fast.utils.workers.fake_ray import FakeRayCluster

from miles.ray.placement_group import PlacementGroupInfo
from miles.ray.specs.reward import RewardPoolSpec, reward_cell_id
from miles.utils.args.configs.reward_pool import RewardPoolConfig, RewardScalingConfig
from miles.utils.workers.ray_worker_manager import RayWorkerManager
from miles.utils.workers.types import WorkerCommBackend


def _pool(name: str, *, num_workers: int, num_gpus_per_worker: int = 1, uses_gpu: bool = True) -> RewardPoolConfig:
    return RewardPoolConfig(
        name=name,
        scorer_path="unused.Tool",
        num_workers=num_workers,
        uses_gpu=uses_gpu,
        num_gpus_per_worker=num_gpus_per_worker,
        batch_size=1,
        num_gpus_per_node=8,
    )


def _pgs(*, gpu_ids: list[int], node_ips: list[str]) -> dict[str, PlacementGroupInfo]:
    return {"rollout": PlacementGroupInfo("fake-pg", list(range(len(gpu_ids))), gpu_ids, node_ips)}


async def _launch(pools: list[RewardPoolConfig], pgs: dict[str, PlacementGroupInfo], *, rollout_gpus: int):
    scaling = RewardScalingConfig.resolve(pools, gpu_offset=rollout_gpus)
    specs = RewardPoolSpec.create(make_rollout_config().model_copy(update={"reward_pools": pools}))
    manager = RayWorkerManager()
    await manager.init(worker_manager_args(reward_scaling=scaling), specs, pgs, comm_backend=WorkerCommBackend.RAY)
    return manager


def _gpu_ids_by_pool(cluster: FakeRayCluster) -> list[tuple[str, list[int]]]:
    """Each worker's pool and GPUs, as its spec's ctor_kwargs would hand them to RewardWorker."""
    return [(kwargs["ctor_kwargs"].__self__.pool.name, kwargs["context"].gpu_ids) for kwargs in cluster.ctor_kwargs]


async def test_each_worker_gets_the_gpus_of_its_own_slots_after_the_rollout_gpus(fake_ray_cluster: FakeRayCluster):
    pools = [
        _pool("depth", num_workers=2, num_gpus_per_worker=2),
        _pool("ocr", num_workers=1, uses_gpu=False),
        _pool("pick", num_workers=1),
    ]

    await _launch(pools, _pgs(gpu_ids=list(range(8)), node_ips=["a"] * 8), rollout_gpus=2)

    assert sorted(_gpu_ids_by_pool(fake_ray_cluster)) == [
        ("depth", [2, 3]),
        ("depth", [4, 5]),
        ("ocr", []),
        ("pick", [6]),
    ]


async def test_a_restarted_multi_gpu_worker_comes_back_on_the_same_gpus(fake_ray_cluster: FakeRayCluster):
    manager = await _launch(
        [_pool("depth", num_workers=2, num_gpus_per_worker=2)],
        _pgs(gpu_ids=list(range(8)), node_ips=["a"] * 8),
        rollout_gpus=4,
    )
    cell = reward_cell_id("depth", cell_index=1)

    await manager.stop_cells([cell])
    await manager.start_cells([cell])

    assert _gpu_ids_by_pool(fake_ray_cluster) == [("depth", [4, 5]), ("depth", [6, 7]), ("depth", [6, 7])]


async def test_a_worker_whose_gpus_span_two_nodes_is_refused(fake_ray_cluster: FakeRayCluster):
    with pytest.raises(ValueError, match=r"GPUs \[7, 0\] on nodes \['a', 'b'\]"):
        await _launch(
            [_pool("depth", num_workers=1, num_gpus_per_worker=2)],
            _pgs(gpu_ids=[*range(8), *range(8)], node_ips=["a"] * 8 + ["b"] * 8),
            rollout_gpus=7,
        )
