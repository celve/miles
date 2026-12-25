"""The PLE layer's input gradient with its sequence split over two ranks, against the same layer whole."""

import sys
from functools import partial
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from tests.ci.ci_register import register_cpu_ci
from tests.fast.dist_utils import init_gloo, run_multiprocess

register_cpu_ci(est_time=20, suite="stage-a-cpu", labels=[])

TOKENS, WIDTH, KERNEL, DILATION = 32, 8, 4, 3


class _CausalConv(torch.nn.Module):
    """PLE's token mixing: a dilated causal convolution that never crosses a sample's start."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(WIDTH, 1, KERNEL, generator=torch.Generator().manual_seed(1)))

    def forward(self, state, ngram_ids, cu_seqlens):
        samples = state.split(cu_seqlens.diff().tolist())
        padded = [F.pad(sample.t(), (DILATION * (KERNEL - 1), 0)) for sample in samples]
        return torch.cat(
            [F.silu(F.conv1d(sample, self.weight, groups=WIDTH, dilation=DILATION)).t() for sample in padded]
        )


def _run(rank: int, world_size: int, port: int, *, bounds: list[int]) -> None:
    init_gloo(rank, world_size, port=port)
    torch.cuda.current_device = lambda: "cpu"
    try:
        import megatron.core.extensions.transformer_engine  # noqa: F401
    except ImportError:
        engine = ModuleType("megatron.core.extensions.transformer_engine")
        engine.TELinear = torch.nn.Linear
        sys.modules[engine.__name__] = engine
    from miles_plugins.models.qwen3_8_next import hyper_connection as hc
    from miles_plugins.models.qwen3_8_next.ops.ple import publish_ple_batch

    hc.get_tensor_model_parallel_group = lambda: dist.group.WORLD
    hc.get_tensor_model_parallel_world_size = lambda: world_size
    hc.get_tensor_model_parallel_rank = lambda: rank
    # What follows PLE in the layer works on one token at a time and runs on the GPU only.
    hc.Qwen38NextHyperConnection.forward = lambda self, hidden_states, **kwargs: hidden_states
    layer = hc.Qwen38NextPLEHyperConnection.__new__(hc.Qwen38NextPLEHyperConnection)
    torch.nn.Module.__init__(layer)
    layer.ple = _CausalConv()

    generator = torch.Generator().manual_seed(4439)
    state = torch.randn(TOKENS, 1, WIDTH, generator=generator)
    loss_weight = torch.randn(TOKENS, 1, WIDTH, generator=generator)
    publish_ple_batch(torch.zeros(1, TOKENS, 1, dtype=torch.long), torch.tensor(bounds))

    whole = state.clone().requires_grad_()
    layer.config = SimpleNamespace(sequence_parallel=False)
    expected = layer(whole)
    (expected * loss_weight).sum().backward()

    mine = slice(rank * TOKENS // world_size, (rank + 1) * TOKENS // world_size)
    split = state[mine].clone().requires_grad_()
    layer.config = SimpleNamespace(sequence_parallel=True)
    output = layer(split)
    (output * loss_weight[mine]).sum().backward()

    torch.testing.assert_close(output, expected[mine])
    torch.testing.assert_close(split.grad, whole.grad[mine])
    dist.destroy_process_group()


@pytest.mark.parametrize("bounds", [[0, 8, 32], [0, 16, 32]], ids=["sample-crosses-the-split", "sample-ends-at-it"])
def test_each_rank_gets_the_whole_gradient_of_its_tokens(bounds: list[int]) -> None:
    run_multiprocess(partial(_run, bounds=bounds))
