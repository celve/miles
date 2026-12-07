"""A --model-kind diffusion run's own engine: a frozen generator's launch plus what merging a trained LoRA needs."""

from __future__ import annotations

import json
import shlex
from types import SimpleNamespace

import pytest
from tests.fast.backends.sglang_utils.test_sglang_diffusion_engine import _run_entry_point
from tests.fast.ray.specs.test_inference_engine_kind import _DIFFUSION_YAML, _launch_ctx, _make_case_args, _specs

from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient
from miles.backends.sglang_utils.sglang_config import EngineKind, ModelRole
from miles.backends.sglang_utils.sglang_diffusion_api_client import DiffusionApiClient
from miles.ray.rollout.server_cell import ServerCell

_TRAINED = dict(
    model_kind="diffusion",
    router="miles",
    diffusion_lora_target_modules=["attn.to_q", "attn.to_k"],
    diffusion_dit_precision="fp16",
    diffusion_forward_dtype="fp16",
)


def _server_args(args, spec) -> dict:
    argv = shlex.split(spec.launch_command(_launch_ctx(args, spec)))
    return json.loads(argv[argv.index("--server-args") + 1])


def test_the_default_model_of_a_diffusion_run_is_a_trained_diffusion_policy(tmp_path):
    args = _make_case_args(tmp_path, rollout_num_gpus=2, **_TRAINED)

    (model,) = args.sglang.models
    assert model.engine_kind == EngineKind.DIFFUSION and model.update_weights and model.role == ModelRole.POLICY


def test_the_trained_engine_merges_the_lora_into_its_dit(tmp_path):
    args = _make_case_args(tmp_path, rollout_num_gpus=2, **_TRAINED)

    server_args = [_server_args(args, spec) for spec in _specs(args)]

    assert server_args == [
        {
            "model_path": "/models/policy",
            "trust_remote_code": True,
            "host": "10.0.0.5",
            "port": 30000,
            "master_port": 9000,
            "num_gpus": 1,
            "warmup_mode": "off",
            "performance_mode": "manual",
            "lora_merge_mode": "merge",
            "lora_target_modules": ["attn.to_q", "attn.to_k"],
            "dit_precision": "fp16",
        }
    ]


def test_a_group_override_wins_over_the_trained_args(tmp_path):
    yaml = (
        "sglang:\n  - name: default\n    server_groups:\n"
        "      - {worker_type: regular, engine_kind: diffusion, num_gpus: 1, overrides: {dit_precision: bf16}}\n"
    )
    args = _make_case_args(tmp_path, yaml=yaml, rollout_num_gpus=1, **_TRAINED)

    (spec,) = _specs(args)

    assert _server_args(args, spec)["dit_precision"] == "bf16"


@pytest.mark.parametrize("forward_dtype, merge_fp32", [("fp16", "0"), ("bf16", "0"), ("fp32", "1")])
def test_the_trained_engine_merges_in_the_trainer_forward_dtype(tmp_path, forward_dtype, merge_fp32):
    args = _make_case_args(tmp_path, rollout_num_gpus=1, **(_TRAINED | dict(diffusion_forward_dtype=forward_dtype)))
    (spec,) = _specs(args)

    assert spec.env_var(_launch_ctx(args, spec))["SGLANG_DIFFUSION_LORA_MERGE_FP32"] == merge_fp32


def test_a_frozen_generator_takes_none_of_the_trained_args(tmp_path):
    args = _make_case_args(tmp_path, yaml=_DIFFUSION_YAML, rollout_num_gpus=3, router="miles")
    _, generator = _specs(args)

    assert "lora_merge_mode" not in _server_args(args, generator)
    assert "SGLANG_DIFFUSION_LORA_MERGE_FP32" not in generator.env_var(_launch_ctx(args, generator))


@pytest.mark.parametrize("engine_kind, client_class", [("diffusion", DiffusionApiClient), ("text", SGLangApiClient)])
def test_a_cell_talks_to_its_engine_through_the_client_of_its_kind(engine_kind, client_class):
    cell = SimpleNamespace(
        engine_kind=EngineKind(engine_kind), meta=SimpleNamespace(sglang_api_key=None, sglang_admin_api_key=None)
    )

    assert type(ServerCell._build_api_client(cell, "http://engine:1")) is client_class


def test_the_entry_point_takes_the_lora_targets_sglang_has_no_cli_option_for():
    """`lora_target_modules` is a ServerArgs field its `serve` command registers no option for."""
    result = _run_entry_point({"model_path": "/m", "lora_target_modules": ["attn.to_q"], "typo": 1})

    assert "sglang.multimodal_gen has no server option named: ['typo']" in result.stderr


def test_a_full_parameter_engine_takes_its_weights_whole_with_no_lora_merge(tmp_path):
    full = _TRAINED | dict(diffusion_lora_rank=0, diffusion_lora_target_modules=None, diffusion_dit_precision="bf16")
    args = _make_case_args(tmp_path, rollout_num_gpus=1, **full)
    (spec,) = _specs(args)

    server_args = _server_args(args, spec)
    assert "lora_merge_mode" not in server_args and "lora_target_modules" not in server_args
    assert server_args["dit_precision"] == "bf16"
    assert "SGLANG_DIFFUSION_LORA_MERGE_FP32" not in spec.env_var(_launch_ctx(args, spec))
