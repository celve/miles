import pytest
import torch

from miles.ray.rollout import reward_worker
from miles.ray.rollout.reward_worker import RewardWorker
from miles.utils.args.configs.reward_pool import RewardPoolConfig


class _Tool:
    built: list[dict] = []

    def __init__(self, **kwargs) -> None:
        _Tool.built.append(kwargs)

    def call_batch(self, payloads):
        return [{"echo": payload} for payload in payloads]


class _Scorer:
    built: list[dict] = []

    def __init__(self, **kwargs) -> None:
        _Scorer.built.append(kwargs)

    def score_batch(self, outputs, prompts):
        return [1.0 for _ in outputs]


def _worker(
    monkeypatch, *, scorer_path: str, gpu_ids: list[int], num_gpus_per_worker: int | None = None
) -> RewardWorker:
    monkeypatch.setattr(reward_worker, "configure_logger", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.accelerator, "set_device_index", lambda index: None)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    pool = RewardPoolConfig(
        name="tool",
        scorer_path=scorer_path,
        scorer_kwargs={"size": 3},
        num_workers=1,
        uses_gpu=bool(gpu_ids),
        # Left out unless set, so the default config is also one the code before this field accepts.
        **({} if num_gpus_per_worker is None else {"num_gpus_per_worker": num_gpus_per_worker}),
        batch_size=4,
        num_gpus_per_node=8,
    )
    return RewardWorker(args=None, pool=pool, gpu_ids=gpu_ids)


def test_a_multi_gpu_worker_hands_its_object_every_gpu_in_slot_order(monkeypatch):
    _worker(monkeypatch, scorer_path=f"{__name__}._Tool", gpu_ids=[5, 3], num_gpus_per_worker=2)

    kwargs = _Tool.built[-1]
    assert kwargs["device"].index == 5 and [device.index for device in kwargs["devices"]] == [5, 3]
    assert kwargs["size"] == 3


@pytest.mark.parametrize("gpu_ids, device", [([2], "2"), ([], "cpu")])
def test_a_one_gpu_or_cpu_worker_keeps_the_single_device_keyword(monkeypatch, gpu_ids, device):
    """A compatibility check, which passes on the code before multi-GPU workers too."""
    _worker(monkeypatch, scorer_path=f"{__name__}._Scorer", gpu_ids=gpu_ids)

    assert set(_Scorer.built[-1]) == {"device", "size"}
    assert str(_Scorer.built[-1]["device"]).endswith(device)


def test_typed_calls_reach_the_object_and_one_without_call_batch_refuses_them(monkeypatch):
    tool = _worker(monkeypatch, scorer_path=f"{__name__}._Tool", gpu_ids=[])
    scorer = _worker(monkeypatch, scorer_path=f"{__name__}._Scorer", gpu_ids=[])

    assert tool.call_batch([{"a": 1}]) == [{"echo": {"a": 1}}]
    assert scorer.score_batch(["x"], ["p"]) == [1.0]
    with pytest.raises(NotImplementedError, match="_Scorer has no call_batch"):
        scorer.call_batch([{"a": 1}])
