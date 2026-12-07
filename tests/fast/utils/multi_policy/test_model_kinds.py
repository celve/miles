from argparse import Namespace
from types import SimpleNamespace

import pytest
from tests.fast.fixtures.args_fixtures import _RESOLVED_AFTER_PARSING, parser_defaults

from miles.backends.fsdp_utils.arguments import FSDPArgs
from miles.backends.megatron_utils.megatron_config import MegatronConfig, MegatronTrainerConfig
from miles.backends.sglang_utils.sglang_api_client import WorkerType
from miles.backends.sglang_utils.sglang_config import EngineKind
from miles.utils.multi_policy.model_kinds import validate_multi_policy_model_kinds

_FLUX = dict(
    model_kind="diffusion",
    loss_type="flow_grpo",
    hf_checkpoint="/models/FLUX.1-dev",
    use_kl_loss=False,
    global_batch_size=64,
    eps_clip=1e-4,
)


def _text_run(**overrides) -> Namespace:
    """A refiner's run-wide args: the text flags a diffusion run alone would refuse as never read."""
    defaults = {k: v for k, v in parser_defaults().items() if k not in _RESOLVED_AFTER_PARSING}
    refiner = dict(
        train_backend="fsdp",
        colocate=True,
        router="miles",
        rollout_batch_size=8,
        n_samples_per_prompt=8,
        global_batch_size=48,
        hf_checkpoint="/models/Qwen2.5-VL-3B-Instruct",
        optimizer_cpu_offload=False,
        micro_batch_size=1,
        use_kl_loss=True,
        kl_loss_coef=0.01,
        rollout_top_k=50,
        rollout_max_response_len=512,
        apply_chat_template=True,
        over_sampling_batch_size=8,
        diffusion_guidance_scale=3.5,
    )
    return Namespace(**(defaults | vars(FSDPArgs()) | refiner | overrides))


def _megatron(*trainers: tuple[str, dict]) -> MegatronConfig:
    return MegatronConfig(
        trainers=[
            MegatronTrainerConfig(
                trainer_id=f"{model_id}-actor", model_id=model_id, role="actor", actor_index=i, overrides=overrides
            )
            for i, (model_id, overrides) in enumerate(trainers)
        ]
    )


def _sglang(**update_weights: bool) -> SimpleNamespace:
    group = SimpleNamespace(
        engine_kind=EngineKind.DIFFUSION, worker_type=WorkerType.REGULAR, num_gpus_per_engine=1, overrides={}
    )
    return SimpleNamespace(
        models=[
            SimpleNamespace(name=name, update_weights=u, server_groups=[group]) for name, u in update_weights.items()
        ]
    )


def test_a_diffusion_policy_beside_a_text_one_resolves_its_family_into_the_run():
    args = _text_run()

    validate_multi_policy_model_kinds(
        args, sglang=_sglang(flux=True), megatron=_megatron(("refiner", {}), ("flux", _FLUX))
    )

    assert args.diffusion_model_family == "flux"


def test_the_text_policy_s_reference_checkpoint_is_not_the_diffusion_policy_s():
    """--ref-load is the refiner's KL reference; the DiT loads its own frozen copy and never reads it."""
    args = _text_run(ref_load="/models/Qwen2.5-VL-3B-Instruct")

    validate_multi_policy_model_kinds(
        args, sglang=_sglang(flux=True), megatron=_megatron(("refiner", {}), ("flux", _FLUX))
    )


def test_a_run_of_text_policies_is_left_alone():
    args = _text_run()

    validate_multi_policy_model_kinds(args, sglang=_sglang(), megatron=_megatron(("a", {}), ("b", {})))

    assert args.diffusion_model_family is None


@pytest.mark.parametrize(
    "run, flux, message",
    [
        (dict(model_kind="diffusion"), _FLUX, "must be its text policy's"),
        (dict(), {k: v for k, v in _FLUX.items() if k != "loss_type"}, "must set its loss_type"),
        (dict(), {k: v for k, v in _FLUX.items() if k != "use_kl_loss"}, "reference"),
        (dict(colocate=False), _FLUX, "colocate"),
        (dict(), _FLUX | dict(global_batch_size=60), "--global-batch-size"),
    ],
)
def test_a_diffusion_policy_breaking_its_trainer_rules_is_refused(run, flux, message):
    with pytest.raises((AssertionError, ValueError), match=message):
        validate_multi_policy_model_kinds(
            _text_run(**run), sglang=_sglang(flux=True), megatron=_megatron(("refiner", {}), ("flux", flux))
        )


def test_a_frozen_diffusion_policy_is_refused():
    with pytest.raises(ValueError, match="update_weights: true"):
        validate_multi_policy_model_kinds(
            _text_run(), sglang=_sglang(flux=False), megatron=_megatron(("refiner", {}), ("flux", _FLUX))
        )


def test_two_diffusion_policies_are_refused():
    with pytest.raises(AssertionError, match="one diffusion policy"):
        validate_multi_policy_model_kinds(
            _text_run(), sglang=_sglang(a=True, b=True), megatron=_megatron(("a", _FLUX), ("b", _FLUX))
        )
