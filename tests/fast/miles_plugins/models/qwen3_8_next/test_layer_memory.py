"""What a decoder layer still holds once its recomputed forward has been through backward."""

import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace

import pytest
import torch
from megatron.core.transformer.transformer_layer import HyperConnectionTransformerLayer
from torch.multiprocessing.reductions import StorageWeakRef

TOKENS, WIDTH, STREAMS = 6, 8, 4


class _MeanOfStreams(torch.nn.Module):
    """Stands in for the hyper-connection's GPU kernels: mean over the streams in, one gate a stream out."""

    def forward(self, hidden_states, mhc_recompute_manager=None):
        mixed = hidden_states.view(TOKENS, 1, STREAMS, WIDTH).mean(dim=2)
        return mixed, None, mixed.new_ones(TOKENS, 1, STREAMS), hidden_states

    def fused_h_res_h_post_bda(self, h_res, residual, h_post, output_with_bias, *args):
        return residual + (h_post.unsqueeze(-1) * output_with_bias[0].unsqueeze(2)).flatten(2)


class _MLP(torch.nn.Linear):
    def forward(self, hidden_states, padding_mask=None):
        return super().forward(hidden_states), None


@pytest.fixture
def layer(monkeypatch: pytest.MonkeyPatch) -> HyperConnectionTransformerLayer:
    try:
        import megatron.core.extensions.transformer_engine  # noqa: F401
    except ImportError:
        engine = ModuleType("megatron.core.extensions.transformer_engine")
        engine.TELinear = torch.nn.Linear
        monkeypatch.setitem(sys.modules, engine.__name__, engine)
    from megatron.core.transformer.transformer_layer import _get_offloading_interface

    from miles_plugins.models.qwen3_8_next.hyper_connection import Qwen38NextTransformerLayer

    layer = Qwen38NextTransformerLayer.__new__(Qwen38NextTransformerLayer)
    torch.nn.Module.__init__(layer)
    layer.config = SimpleNamespace(
        params_dtype=torch.float32,
        mlp_chunks_for_prefill=1,
        cuda_graph_impl="none",
        bias_dropout_fusion=False,
    )
    layer.is_moe_layer = layer.recompute_mlp = layer.recompute_pre_mlp_layernorm = layer.offload_mlp_norm = False
    layer.hidden_dropout = 0.0
    layer.bias_dropout_add_exec_handler = nullcontext
    layer.off_interface = _get_offloading_interface()
    layer.mlp_hyper_connection = _MeanOfStreams()
    layer.pre_mlp_layernorm = torch.nn.Identity()
    layer.mlp = _MLP(WIDTH, WIDTH)
    return layer


def test_a_finished_layer_releases_its_input_and_gradient(layer: HyperConnectionTransformerLayer) -> None:
    # Megatron's recompute runs the layer on a detached copy of its input and calls backward on the output.
    recomputed = torch.randn(TOKENS, 1, STREAMS * WIDTH, requires_grad=True)
    layer._forward_mlp(recomputed).sum().backward()
    held = [StorageWeakRef(t.untyped_storage()) for t in (recomputed, recomputed.grad)]

    del recomputed

    assert [ref.expired() for ref in held] == [True, True]
