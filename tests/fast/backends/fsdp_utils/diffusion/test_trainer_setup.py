from types import SimpleNamespace

import pytest
import torch
import torch.distributed.fsdp as fsdp
from tests.fast.backends.fsdp_utils.checkpoint_fixtures import cpu_checkpoint_actor
from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler

from miles.backends.fsdp_utils import checkpoint
from miles.backends.fsdp_utils.config import FsdpArgsNamespace
from miles.backends.fsdp_utils.diffusion import actor as dit_actor
from miles.backends.fsdp_utils.diffusion import model as dit_model

__all__ = ["cpu_checkpoint_actor"]


class _PeftDiT(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.block = torch.nn.Linear(2, 2)
        self.block_norm = torch.nn.LayerNorm(2)

    def get_base_model(self):
        return SimpleNamespace(_no_split_modules=["Linear"])


def _load(monkeypatch, *, cpu_offload=False, lora_rank=32, frozen=False, gradient_checkpointing=False):
    calls = []
    monkeypatch.setattr(fsdp, "fully_shard", lambda module, **kwargs: calls.append((module, kwargs)))
    monkeypatch.setattr(dit_model.dist, "get_rank", lambda: 1)
    monkeypatch.setattr(dit_model, "_load_component", lambda *a, **k: _PeftDiT() if lora_rank else _PlainDiT())
    monkeypatch.setattr(dit_model, "_apply_lora", lambda model, args, materialize: setattr(model, "lora", 1) or model)
    monkeypatch.setattr(dit_model, "_sync_dtypes_from_rank0", lambda model: None)
    loaded = []
    monkeypatch.setattr(
        dit_model,
        "fsdp2_load_full_state_dict",
        lambda model, state, *, cpu_offload: loaded.append(cpu_offload) or model,
    )
    args = SimpleNamespace(
        hf_checkpoint="/ckpt",
        diffusion_forward_dtype="fp16",
        diffusion_lora_rank=lora_rank,
        backend=SimpleNamespace(
            gradient_checkpointing=gradient_checkpointing, fp16=False, optimizer_cpu_offload=cpu_offload
        ),
    )

    with pytest.raises(AttributeError, match="_get_fsdp_state"):
        dit_model.load_fsdp_dit(args, mesh="mesh", frozen=frozen)
    return calls, loaded


@pytest.mark.parametrize("cpu_offload", [False, True])
def test_the_dit_is_sharded_by_miles_apply_fsdp2_without_casting_inputs(monkeypatch, cpu_offload):
    calls, loaded = _load(monkeypatch, cpu_offload=cpu_offload)

    assert [type(module).__name__ for module, _ in calls] == ["Linear", "_PeftDiT"]
    assert all(
        kwargs["mesh"] == "mesh"
        and kwargs["mp_policy"].param_dtype is torch.float16
        and kwargs["mp_policy"].reduce_dtype is torch.float32
        and not kwargs["mp_policy"].cast_forward_inputs
        and isinstance(kwargs["offload_policy"], fsdp.CPUOffloadPolicy) == cpu_offload
        for _, kwargs in calls
    )
    assert loaded == [cpu_offload]


class _PlainDiT(torch.nn.Module):
    _no_split_modules = ["Linear"]

    def __init__(self):
        super().__init__()
        self.block = torch.nn.Linear(2, 2)
        self.checkpointing = False

    def enable_gradient_checkpointing(self):
        self.checkpointing = True


def test_a_full_parameter_dit_trains_every_weight_without_lora(monkeypatch):
    calls, _ = _load(monkeypatch, lora_rank=0, gradient_checkpointing=True)

    ((block, _), (model, _)) = calls
    assert not hasattr(model, "lora")
    assert type(block).__name__ == "Linear" and model.checkpointing and model.training
    assert all(p.requires_grad for p in model.parameters())


def test_the_frozen_reference_dit_has_no_grad_lora_or_checkpointing(monkeypatch):
    calls, _ = _load(monkeypatch, lora_rank=0, frozen=True, gradient_checkpointing=True)

    model = calls[-1][0]
    assert not hasattr(model, "lora") and not model.checkpointing and not model.training
    assert not any(p.requires_grad for p in model.parameters())


@pytest.mark.parametrize(
    "save_optim, load_optim, saved_scaler_enabled, resumed_scale",
    [
        (True, True, True, 1024.0),
        (False, False, True, 65536.0),
        (True, False, True, 65536.0),
        (True, True, False, 65536.0),
    ],
)
def test_a_resumed_fp16_run_keeps_its_loss_scale_with_its_optimizer(
    cpu_checkpoint_actor, tmp_path, save_optim, load_optim, saved_scaler_enabled, resumed_scale
):
    actor = cpu_checkpoint_actor
    del actor.lr_scheduler
    actor.args.backend = FsdpArgsNamespace(
        load=str(tmp_path),
        save=str(tmp_path),
        no_save_optim=not save_optim,
        no_load_optim=not load_optim,
        no_load_rng=True,
        ckpt_step=None,
    )
    actor.scaler = ShardedGradScaler(device="cpu", enabled=saved_scaler_enabled)
    actor.scaler.scale(torch.ones(1))
    actor.scaler.update(new_scale=1024.0)
    checkpoint.save(actor=actor, iteration=0)
    scaler_file = tmp_path / "iter_0000001" / checkpoint.GRAD_SCALER_FILENAME
    assert scaler_file.exists() is (save_optim and saved_scaler_enabled)

    actor.scaler = ShardedGradScaler(device="cpu")
    checkpoint.finalize_load(actor=actor, checkpoint_payload=checkpoint.load(actor=actor))

    assert actor.scaler.get_scale() == resumed_scale


def _init_diffusion_actor(monkeypatch, parts, args, reference=None):
    monkeypatch.setattr(
        dit_actor.TorchNativeTrainRayActor, "_init_common", lambda self, args, *a, **k: setattr(self, "args", args)
    )
    monkeypatch.setattr(dit_actor.DiffusionFSDPTrainRayActor, "_build_diffusion_weight_updater", lambda self: None)
    stubs = {
        "Timer": lambda: SimpleNamespace(start=lambda name: None),
        "create_fsdp_parallel_state": lambda args: None,
        "set_parallel_state": lambda state: None,
        "get_parallel_state": lambda: SimpleNamespace(get_mesh=lambda name: None),
        "init_tracking": lambda *a, **k: None,
        "TrainProfiler": lambda args: SimpleNamespace(on_init_end=lambda: None),
        "get_train_pipeline_config": lambda family, args: None,
        "get_diffusion_loss_function": lambda loss_type: None,
        "load_fsdp_dit": lambda args, mesh, frozen=False, **kwargs: reference if frozen else parts.model,
        "build_optimizer": lambda args, params: parts.optimizer,
        "get_lr_scheduler": lambda args, optimizer: parts.lr_scheduler,
    }
    for name, stub in stubs.items():
        monkeypatch.setattr(dit_actor, name, stub)
    actor = object.__new__(dit_actor.DiffusionFSDPTrainRayActor)
    actor.init(args, "actor", indep_dp_info=None, indep_dp_store_addr=None)
    return actor


@pytest.mark.parametrize("lora_rank", [32, 0])
def test_a_diffusion_run_checkpoints_and_resumes_its_step_counters(
    cpu_checkpoint_actor, tmp_path, monkeypatch, lora_rank
):
    args = SimpleNamespace(
        backend=FsdpArgsNamespace(
            load=str(tmp_path),
            save=str(tmp_path),
            no_save_optim=False,
            no_load_optim=False,
            no_load_rng=True,
            ckpt_step=None,
            deterministic_mode=False,
            seed=0,
        ),
        debug_rollout_only=False,
        start_rollout_id=None,
        diffusion_forward_dtype="fp32",
        diffusion_model_family="sd3",
        diffusion_lora_rank=lora_rank,
        diffusion_kl_beta=0.04,
        loss_type="flow_grpo",
        offload_train=False,
    )
    reference = torch.nn.Linear(2, 2)
    actor = _init_diffusion_actor(monkeypatch, cpu_checkpoint_actor, args, reference)
    actor.global_step = 5
    checkpoint.save(actor=actor, iteration=0)

    resumed = _init_diffusion_actor(monkeypatch, cpu_checkpoint_actor, args, reference)

    assert (resumed.global_step, resumed.micro_step, args.start_rollout_id) == (5, 0, 1)
    assert (resumed.ref_model is reference) is (lora_rank == 0)
