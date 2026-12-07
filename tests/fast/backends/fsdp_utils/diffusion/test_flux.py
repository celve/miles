"""The FLUX.1 train forward feeds the DiT what PromptRL's release does (unirl/qwenflux/flux_pipeline.py sde_sampling
and geneval_grpo_trainer.py diffusion_loss_computation): packed latents, sigma timesteps, embedded guidance, no CFG;
its time embedding sees the engine's fp32 timestep, as SGLang's FLUX embeds it."""

from types import SimpleNamespace

import pytest
import torch
from diffusers import FluxPipeline, FluxTransformer2DModel

from miles.backends.fsdp_utils.diffusion.losses.flow_grpo import collate_pairs
from miles.backends.fsdp_utils.diffusion.pipeline_config import get_train_pipeline_config, resolve_model_family
from miles.utils.diffusion.types import CondKwargs, DenoisingEnv

HEIGHT, WIDTH = 64, 32
TEXT_LEN, TEXT_DIM, POOLED_DIM = 7, 32, 8


def _tiny_flux() -> FluxTransformer2DModel:
    torch.manual_seed(0)
    return FluxTransformer2DModel(
        patch_size=1,
        in_channels=16,
        num_layers=1,
        num_single_layers=1,
        attention_head_dim=16,
        num_attention_heads=2,
        joint_attention_dim=TEXT_DIM,
        pooled_projection_dim=POOLED_DIM,
        guidance_embeds=True,
        axes_dims_rope=(4, 6, 6),
    ).eval()


def _config():
    return get_train_pipeline_config("flux", SimpleNamespace(diffusion_height=HEIGHT, diffusion_width=WIDTH))


def _pair(timestep):
    tokens = (HEIGHT // 16) * (WIDTH // 16)
    env = DenoisingEnv(
        pos_cond_kwargs=CondKwargs(
            encoder_hidden_states=[torch.randn(TEXT_LEN, TEXT_DIM)], pooled_projections=[torch.randn(POOLED_DIM)]
        )
    )
    keys = ("latent", "next_latent")
    return {
        **{key: torch.randn(tokens, 16) for key in keys},
        **{key: torch.tensor(0.5) for key in ("sigma", "next_sigma", "sigma_max", "log_prob_old")},
        "timestep": torch.tensor(timestep),
        "advantage": 1.0,
        "denoising_env": env,
    }


def _batch(config, timesteps):
    pairs = [_pair(t) for t in timesteps]
    batch = collate_pairs(
        pairs, config=config, use_cfg=config.uses_cfg(3.5), adv_clip_max=5.0, device=torch.device("cpu")
    )
    return pairs, batch


def _engine_timestep(model, timesteps):
    return model.time_text_embed.register_forward_pre_hook(lambda module, inputs: (timesteps, *inputs[1:]))


def test_the_train_forward_is_the_releases_dit_call():
    model, config = _tiny_flux(), _config()
    pairs, batch = _batch(config, [1000.0, 731.25])

    with torch.no_grad():
        got = config.compute_noise_pred(
            model=model,
            latents=batch.latents,
            timesteps=batch.timesteps,
            pos_cond=batch.pos_cond,
            neg_cond=batch.neg_cond,
            guidance_scale=3.5,
        )
        # The release: timestep t / 1000, guidance 3.5 per image, ids from diffusers' FluxPipeline.
        rows, cols = HEIGHT // 16, WIDTH // 16
        hook = _engine_timestep(model, batch.timesteps)
        want = model(
            hidden_states=batch.latents,
            timestep=batch.timesteps / 1000.0,
            guidance=torch.full([2], 3.5, dtype=torch.float32),
            pooled_projections=torch.stack([p["denoising_env"].pos_cond_kwargs.pooled_projections[0] for p in pairs]),
            encoder_hidden_states=torch.stack(
                [p["denoising_env"].pos_cond_kwargs.encoder_hidden_states[0] for p in pairs]
            ),
            txt_ids=torch.zeros(TEXT_LEN, 3),
            img_ids=FluxPipeline._prepare_latent_image_ids(2, rows, cols, "cpu", torch.float32),
            return_dict=False,
        )[0]
        hook.remove()
    assert batch.neg_cond is None
    torch.testing.assert_close(got, want, rtol=0.0, atol=0.0)


def test_under_bf16_autocast_the_time_embedding_sees_the_engines_timestep():
    model, config = _tiny_flux(), _config()
    _, batch = _batch(config, [1000.0, 914.0909])
    seen = []
    model.time_text_embed.time_proj.register_forward_pre_hook(lambda module, inputs: seen.append(inputs[0].clone()))

    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        config.compute_noise_pred(
            model=model,
            latents=batch.latents,
            timesteps=batch.timesteps,
            pos_cond=batch.pos_cond,
            neg_cond=None,
            guidance_scale=3.5,
        )

    timestep, guidance = seen
    torch.testing.assert_close(timestep, batch.timesteps, rtol=0.0, atol=0.0)
    torch.testing.assert_close(guidance, torch.full((2,), 3504.0, dtype=torch.bfloat16), rtol=0.0, atol=0.0)
    assert not model.time_text_embed._forward_pre_hooks


def test_image_ids_are_diffusers_row_and_column_ids():
    ids = _config().image_ids(num_tokens=8, device=torch.device("cpu"))

    torch.testing.assert_close(ids, FluxPipeline._prepare_latent_image_ids(1, 4, 2, "cpu", torch.float32))


def test_a_token_count_that_does_not_tile_the_image_is_rejected():
    with pytest.raises(AssertionError, match="do not tile"):
        _config().image_ids(num_tokens=9, device=torch.device("cpu"))


def test_flux_dev_checkpoints_resolve_to_the_flux_family_and_sd3_stays_sd3():
    assert resolve_model_family("/root/models/FLUX.1-dev") == "flux"
    assert resolve_model_family("/root/models/stable-diffusion-3.5-medium") == "sd3"
    assert not _config().uses_cfg(3.5) and get_train_pipeline_config("sd3").uses_cfg(4.5)
