"""Bound the Ray recipe's node-local SGLang disk cache to one synchronous rollout.

With a directory SGLang uses disk instead of the size-limited LRU. Each node needs
enough shared memory for one rollout. The media and checkpoints live elsewhere.
"""

import asyncio
import shutil
from pathlib import Path

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from miles.ray.checkpointer import CheckpointerContext, PeriodicCheckpointer
from miles.utils.run_uuid import validate_run_uuid

_SHM = Path("/dev/shm")


def directory(run_uuid: str) -> Path:
    return _SHM / f"{validate_run_uuid(run_uuid)}_mm_cache"


def _clear_local(run_uuid: str) -> None:
    path = directory(run_uuid)
    if path.exists():
        shutil.rmtree(path)


class _CacheCheckpointer(PeriodicCheckpointer):
    async def _clear_cache(self) -> None:
        clear = ray.remote(num_cpus=0)(_clear_local)
        jobs = []
        for node in ray.nodes():
            if node["Alive"]:
                pin = NodeAffinitySchedulingStrategy(node_id=node["NodeID"], soft=False)
                jobs.append(clear.options(scheduling_strategy=pin).remote(self._args.run_uuid))
        await asyncio.gather(*jobs)

    async def after_train(self, rollout_id: int) -> None:
        # All ranks have finished their lazy builds, including on non-save rollouts.
        await self._clear_cache()
        await super().after_train(rollout_id)

    async def close(self, succeeded: bool) -> None:
        if not succeeded:
            await self._clear_cache()


def create_checkpointer(args, context: CheckpointerContext) -> PeriodicCheckpointer:
    if args.sglang.actor_value("token_space_preprocess_cache_dir") != str(directory(args.run_uuid)):
        raise ValueError("The OSWorld preprocess cache must use this launch's shared-memory directory")
    return _CacheCheckpointer(
        args,
        save_parts=context.save_parts,
        num_rollout_per_epoch=context.num_rollout_per_epoch,
        trainers=context.trainers,
    )
