"""Model-family adapters for the DiT training forward: conditioning kwargs, collation and CFG."""

import abc

import torch

from miles.utils.diffusion.types import CondKwargs

_REGISTRY: dict[str, type["TrainPipelineConfig"]] = {}


def register_train_pipeline_config(family: str):
    def wrapper(cls):
        cls.model_family = family
        _REGISTRY[family] = cls
        return cls

    return wrapper


def resolve_model_family(hf_checkpoint: str) -> str:
    """The family whose longest name pattern occurs in the checkpoint path."""
    ref = hf_checkpoint.lower()
    matches = [
        (len(pattern), family) for family, cls in _REGISTRY.items() for pattern in cls.name_patterns if pattern in ref
    ]
    if not matches:
        raise ValueError(f"Cannot resolve the diffusion family of {hf_checkpoint!r}; set --diffusion-model-family")
    return max(matches)[1]


def get_train_pipeline_config(family: str, args=None) -> "TrainPipelineConfig":
    if family not in _REGISTRY:
        raise ValueError(f"No train pipeline config for family {family!r}; known: {sorted(_REGISTRY)}")
    return _REGISTRY[family](args)


class TrainPipelineConfig(abc.ABC):
    model_family: str
    name_patterns: tuple[str, ...] = ()
    lora_target_modules: list[str] = []
    num_train_timesteps: int = 1000
    # The guidance scale the engine embeds in the DiT's input, or None for a family guided by true CFG.
    embedded_guidance_scale: float | None = None

    def __init__(self, args=None) -> None:
        # The rollout image's (height, width); None when built for its class attributes only.
        self.image_size = None if args is None else (args.diffusion_height, args.diffusion_width)

    def uses_cfg(self, guidance_scale: float) -> bool:
        """Whether rollout and training run a separate negative forward, as the engine does above scale 1."""
        return guidance_scale > 1.0

    def compute_noise_pred(
        self,
        *,
        model: torch.nn.Module,
        latents: torch.Tensor,
        timesteps: torch.Tensor,
        pos_cond: dict,
        neg_cond: dict | None,
        guidance_scale: float,
    ) -> torch.Tensor:
        """Diffusers forward; with CFG, separate positive and negative forwards as the engine serves them."""

        def forward(cond: dict) -> torch.Tensor:
            return model(hidden_states=latents, timestep=timesteps, return_dict=False, **cond)[0]

        if neg_cond is None:
            return forward(pos_cond)
        return self.cfg_combine(forward(pos_cond), forward(neg_cond), guidance_scale)

    def process_sigma_as_timesteps_input(self, sigmas: torch.Tensor) -> torch.Tensor:
        """A sigma in [0, 1] as this family's DiT takes its timestep input."""
        return sigmas * float(self.num_train_timesteps)

    @abc.abstractmethod
    def prepare_cond_kwargs(self, cond: CondKwargs | None, device: torch.device) -> dict:
        """One sample's conditioning as model forward kwargs."""

    @abc.abstractmethod
    def collate_cond(self, per_sample: list[dict], device: torch.device) -> dict:
        """Stack per-sample forward kwargs into one batch."""

    @abc.abstractmethod
    def cfg_combine(self, pred_pos: torch.Tensor, pred_neg: torch.Tensor, guidance_scale: float) -> torch.Tensor:
        """Classifier-free guidance as this family's engine applies it."""


@register_train_pipeline_config("sd3")
class SD3TrainPipelineConfig(TrainPipelineConfig):
    """diffusers SD3Transformer2DModel."""

    name_patterns = ("stable-diffusion-3", "sd3")
    lora_target_modules = [
        "attn.to_q",
        "attn.to_k",
        "attn.to_v",
        "attn.to_out.0",
        "attn.add_q_proj",
        "attn.add_k_proj",
        "attn.add_v_proj",
        "attn.to_add_out",
    ]

    def prepare_cond_kwargs(self, cond: CondKwargs | None, device: torch.device) -> dict:
        return _text_cond_kwargs(cond, device)

    def collate_cond(self, per_sample: list[dict], device: torch.device) -> dict:
        return _concat_cond(per_sample, device)

    def cfg_combine(self, pred_pos: torch.Tensor, pred_neg: torch.Tensor, guidance_scale: float) -> torch.Tensor:
        return pred_neg + guidance_scale * (pred_pos - pred_neg)


@register_train_pipeline_config("flux")
class FluxTrainPipelineConfig(TrainPipelineConfig):
    """diffusers FluxTransformer2DModel (FLUX.1): 2x2-packed latents, T5 sequence and CLIP pooled conditioning,
    rotary text and image ids, and guidance embedded in the input instead of a negative forward."""

    name_patterns = ("flux.1", "flux1")
    lora_target_modules = [
        "attn.to_q",
        "attn.to_k",
        "attn.to_v",
        "attn.to_out.0",
        "attn.add_q_proj",
        "attn.add_k_proj",
        "attn.add_v_proj",
        "attn.to_add_out",
    ]
    # sglang.multimodal_gen's FluxPipelineConfig.embedded_cfg_scale; the engine takes no per-request value.
    embedded_guidance_scale = 3.5
    # VAE downsampling (8) times the 2x2 latent packing.
    latent_patch = 16

    def uses_cfg(self, guidance_scale: float) -> bool:
        return False

    def compute_noise_pred(
        self,
        *,
        model: torch.nn.Module,
        latents: torch.Tensor,
        timesteps: torch.Tensor,
        pos_cond: dict,
        neg_cond: dict | None,
        guidance_scale: float,
    ) -> torch.Tensor:
        assert neg_cond is None, "FLUX.1 embeds its guidance and runs no negative forward"
        batch, device = latents.shape[0], latents.device
        # SGLang's FLUX embeds the scheduler's fp32 timestep, which the engine records; diffusers would scale sigma
        # back by 1000 in x_embedder's output dtype, bf16 under autocast, turning 914.09 into 916.
        engine_timestep = model.time_text_embed.register_forward_pre_hook(
            lambda module, inputs: (timesteps.float(), *inputs[1:])
        )
        try:
            return model(
                hidden_states=latents,
                timestep=timesteps / float(self.num_train_timesteps),
                guidance=torch.full((batch,), guidance_scale, device=device, dtype=torch.float32),
                txt_ids=torch.zeros(pos_cond["encoder_hidden_states"].shape[1], 3, device=device),
                img_ids=self.image_ids(num_tokens=latents.shape[1], device=device),
                return_dict=False,
                **pos_cond,
            )[0]
        finally:
            engine_timestep.remove()

    def image_ids(self, *, num_tokens: int, device: torch.device) -> torch.Tensor:
        """diffusers FluxPipeline._prepare_latent_image_ids: (row, column) of each packed latent token."""
        assert self.image_size is not None, "FLUX.1 image ids need the rollout height and width"
        rows, cols = (side // self.latent_patch for side in self.image_size)
        assert rows * cols == num_tokens, f"{num_tokens} latent tokens do not tile a {self.image_size} image"
        ids = torch.zeros(rows, cols, 3, device=device)
        ids[..., 1] = torch.arange(rows, device=device)[:, None]
        ids[..., 2] = torch.arange(cols, device=device)[None, :]
        return ids.reshape(rows * cols, 3)

    def prepare_cond_kwargs(self, cond: CondKwargs | None, device: torch.device) -> dict:
        return _text_cond_kwargs(cond, device)

    def collate_cond(self, per_sample: list[dict], device: torch.device) -> dict:
        return _concat_cond(per_sample, device)

    def cfg_combine(self, pred_pos: torch.Tensor, pred_neg: torch.Tensor, guidance_scale: float) -> torch.Tensor:
        raise AssertionError("FLUX.1 embeds its guidance and runs no negative forward")


def _text_cond_kwargs(cond: CondKwargs | None, device: torch.device) -> dict:
    """One sample's text-encoder sequence and pooled embedding, each with a batch dim of 1."""
    if cond is None:
        return {}
    kwargs = {}
    if cond.encoder_hidden_states:
        encoder_hidden_states = torch.cat(cond.encoder_hidden_states).to(device)
        kwargs["encoder_hidden_states"] = (
            encoder_hidden_states.unsqueeze(0) if encoder_hidden_states.ndim == 2 else encoder_hidden_states
        )
    if cond.pooled_projections:
        pooled_projections = torch.cat(cond.pooled_projections).to(device)
        kwargs["pooled_projections"] = (
            pooled_projections.unsqueeze(0) if pooled_projections.ndim == 1 else pooled_projections
        )
    return kwargs


def _concat_cond(per_sample: list[dict], device: torch.device) -> dict:
    return {key: torch.cat([kwargs[key] for kwargs in per_sample], dim=0).to(device) for key in per_sample[0]}
