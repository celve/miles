"""One service pool worker: loads its pool's object on the GPUs its bundles name, or on the CPU, and serves batches."""

import torch

from miles.platforms import current_platform
from miles.utils.args.configs.reward_pool import RewardPoolConfig
from miles.utils.audit_utils.process_identity import SimpleProcessIdentity
from miles.utils.function_registry import load_function
from miles.utils.logging_utils import configure_logger
from miles.utils.misc import _to_local_gpu_id


class RewardWorker:
    def __init__(self, *, args, pool: RewardPoolConfig, gpu_ids: list[int]) -> None:
        configure_logger(args, source=SimpleProcessIdentity(component="reward_worker"))
        # gpu_ids are the bundles' physical GPU ids; an inherited visible-device mask renumbers them in this process.
        devices = [torch.device(current_platform.device_type, _to_local_gpu_id(gpu_id)) for gpu_id in gpu_ids]
        if devices:
            torch.accelerator.set_device_index(devices[0].index)
        # A one-GPU or CPU object keeps the single `device` keyword; only a multi-GPU worker's object gets them all.
        device_kwargs = {"devices": devices} if len(devices) > 1 else {}
        self._service = load_function(pool.scorer_path)(
            device=devices[0] if devices else torch.device("cpu"), **device_kwargs, **pool.scorer_kwargs
        )

    def score_batch(self, outputs: list, prompts: list[str]) -> list[float | None]:
        return self._service.score_batch(outputs, prompts)

    def call_batch(self, payloads: list[dict]) -> list:
        call_batch = getattr(self._service, "call_batch", None)  # config-access-exempt: an object may only score
        if call_batch is None:
            # Refused, not retried: the client restarts a worker only when it is unreachable.
            raise NotImplementedError(f"pool object {type(self._service).__name__} has no call_batch for typed calls")
        return call_batch(payloads)
