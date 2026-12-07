"""Multi policy runs whose policies differ in model kind: a text policy beside a diffusion one.

The run's own arguments are its text policy's, since its data source and rollout read them; a diffusion policy sets
`model_kind: diffusion` and its trainer's settings in its `--megatron-config` overrides. The `--diffusion-*` flags stay
run-wide, so a run has at most one diffusion policy.
"""

from argparse import Namespace

from miles.backends.megatron_utils.megatron_config import MegatronConfig, compute_trainer_args
from miles.utils.diffusion.algorithms import ALGORITHMS
from miles.utils.diffusion.arguments import (
    validate_diffusion_args,
    validate_diffusion_batch_size,
    validate_trained_diffusion_model,
)

DIFFUSION_MODEL_KIND = "diffusion"


def validate_multi_policy_model_kinds(args: Namespace, *, sglang, megatron: MegatronConfig) -> None:
    trainers = [t for t in megatron.trainers if t.overrides.get("model_kind") == DIFFUSION_MODEL_KIND]
    if not trainers:
        return
    ids = [t.model_id for t in trainers]
    assert megatron.is_multi_policy, f"--megatron-config sets model_kind diffusion on {ids} of a one policy run"
    assert args.model_kind != DIFFUSION_MODEL_KIND, (
        f"--megatron-config makes {ids} a diffusion policy, so the run's own arguments must be its text policy's "
        f"(--model-kind text): its data source and rollout read them"
    )
    assert len(trainers) == 1, f"the --diffusion-* flags are run-wide, so a run has one diffusion policy, got {ids}"
    [trainer] = trainers
    assert trainer.overrides.get("loss_type") in ALGORITHMS, (
        f"diffusion policy {trainer.model_id!r} must set its loss_type to one of {sorted(ALGORITHMS)} in its "
        f"--megatron-config overrides, since the run's own is its text policy's"
    )
    models = {model.name: model for model in sglang.models}
    assert trainer.model_id in models, f"--sglang-config serves no model for diffusion policy {trainer.model_id!r}"

    view = compute_trainer_args(args, trainer)
    validate_diffusion_args(view, owns_rollout=False)
    validate_diffusion_batch_size(view)
    validate_trained_diffusion_model(models[trainer.model_id])
    # Derived from the policy's own checkpoint into run-wide flags, which every component then reads.
    args.diffusion_model_family = view.diffusion_model_family
    args.diffusion_lora_target_modules = view.diffusion_lora_target_modules
