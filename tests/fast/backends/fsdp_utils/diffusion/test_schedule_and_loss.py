import math

import pytest
import torch

from miles.backends.fsdp_utils.diffusion.losses.flow_grpo import PairBatch, flow_grpo_loss
from miles.backends.fsdp_utils.diffusion.metric_buffer import MetricBuffer
from miles.backends.fsdp_utils.diffusion.schedule import tile_train_pairs


def _rows(num_images, num_steps):
    return [[(image, step) for step in range(num_steps)] for image in range(num_images)]


def test_tiles_take_the_step_chunk_outermost_and_flatten_image_major():
    steps = tile_train_pairs(_rows(4, 4), num_optim_steps=2, sample_microbatch=2, tstep_microbatch=2)

    assert len(steps) == 2
    assert steps[1] == [
        [(2, 0), (2, 1), (3, 0), (3, 1)],
        [(2, 2), (2, 3), (3, 2), (3, 3)],
    ]


def test_the_recipe_schedule_is_two_steps_of_four_80_pair_tiles():
    steps = tile_train_pairs(_rows(64, 10), num_optim_steps=2, sample_microbatch=16, tstep_microbatch=5)

    assert [[len(tile) for tile in step] for step in steps] == [[80] * 4] * 2
    assert sorted(pair for step in steps for tile in step for pair in tile) == sorted(
        pair for row in _rows(64, 10) for pair in row
    )


def test_ragged_tiles_are_rejected():
    with pytest.raises(AssertionError, match="uniform"):
        tile_train_pairs(_rows(6, 10), num_optim_steps=1, sample_microbatch=4, tstep_microbatch=5)


def _batch(advantage, log_prob_old):
    n = len(advantage)
    return PairBatch(
        latents=torch.zeros(n, 2),
        next_latents=torch.zeros(n, 2),
        timesteps=torch.full((n,), 500.0),
        sigmas=torch.full((n,), 0.5),
        next_sigmas=torch.full((n,), 0.25),
        sigma_max=torch.full((n,), 0.75),
        log_prob_old=torch.tensor(log_prob_old),
        advantage=torch.tensor(advantage),
        pos_cond={},
        neg_cond=None,
    )


def _loss(batch, *, new_pred, ref_pred=None, kl_beta=0.0, clip_range=1e-4):
    metrics = MetricBuffer(group=None, device=torch.device("cpu"))
    loss = flow_grpo_loss(
        batch,
        new_pred=new_pred,
        ref_pred=ref_pred,
        noise_level=0.7,
        clip_range=clip_range,
        kl_beta=kl_beta,
        metrics=metrics,
    )
    return loss, metrics


def _on_policy_log_prob(pred):
    from miles.backends.fsdp_utils.diffusion.sde import sde_step_log_prob

    batch = _batch([0.0], [0.0])
    log_prob, _, _ = sde_step_log_prob(
        pred,
        batch.latents,
        prev_sample=batch.next_latents,
        noise_level=0.7,
        sigmas=batch.sigmas,
        next_sigmas=batch.next_sigmas,
        sigma_max=batch.sigma_max,
    )
    return log_prob.item()


def test_on_policy_the_loss_is_minus_the_advantage_sum():
    pred = torch.ones(2, 2)
    old = _on_policy_log_prob(pred[:1])
    loss, metrics = _loss(_batch([1.0, -3.0], [old, old]), new_pred=pred)

    torch.testing.assert_close(loss, torch.tensor(2.0))
    assert metrics._counts["loss"] == 2.0


def test_the_ratio_is_clipped_against_the_advantage():
    pred = torch.ones(1, 2)
    old = _on_policy_log_prob(pred) - 0.5
    loss, _ = _loss(_batch([1.0], [old]), new_pred=pred, clip_range=0.1)

    # ratio e^0.5 > 1.1: a positive advantage takes the clipped (larger) loss -1.1
    torch.testing.assert_close(loss, torch.tensor(-1.1))


def test_the_kl_term_vanishes_against_an_identical_reference():
    pred = torch.ones(1, 2)
    old = _on_policy_log_prob(pred)
    with_kl, _ = _loss(_batch([1.0], [old]), new_pred=pred, ref_pred=pred.clone(), kl_beta=0.04)
    with_shifted_ref, _ = _loss(_batch([1.0], [old]), new_pred=pred, ref_pred=pred + 1, kl_beta=0.04)

    torch.testing.assert_close(with_kl, torch.tensor(-1.0))
    assert with_shifted_ref > with_kl


def _promptrl_sde_step(sigmas, step, model_output, sample, prev_sample, noise_scale):
    """unirl/qwenflux/flux_pipeline.py sde_step_with_logprob given prev_sample: (log_prob, mean, noise std)."""
    sigma, sigma_prev = sigmas[step].view(-1, 1, 1), sigmas[step + 1].view(-1, 1, 1)
    dt = sigma_prev - sigma
    std_dev_t = torch.sqrt(sigma / (1 - torch.where(sigma == 1, sigmas[1].item(), sigma))) * noise_scale
    mean = (
        sample * (1 + std_dev_t**2 / (2 * sigma) * dt)
        + model_output * (1 + std_dev_t**2 * (1 - sigma) / (2 * sigma)) * dt
    )
    variance = (std_dev_t * torch.sqrt(-1 * dt)) ** 2
    log_prob = (
        -((prev_sample - mean) ** 2) / (2 * variance)
        - torch.log(torch.sqrt(variance))
        - torch.log(torch.sqrt(2 * torch.as_tensor(math.pi)))
    )
    return log_prob.mean(dim=(1, 2)), mean, std_dev_t * torch.sqrt(-1 * dt)


def test_noise_std_kl_is_the_promptrl_release_generator_loss():
    torch.manual_seed(0)
    sigmas = torch.cat([torch.linspace(1.0, 0.05, 20), torch.zeros(1)])
    step = torch.tensor([0, 7, 19])
    latents, next_latents, new_pred, ref_pred = (torch.randn(3, 4, 6) for _ in range(4))
    advantage = torch.tensor([1.5, -0.5, 0.25])
    old = _promptrl_sde_step(sigmas, step, new_pred, latents, next_latents, 0.8)[0] + torch.tensor([1e-5, -2e-4, 0.0])
    batch = PairBatch(
        latents=latents,
        next_latents=next_latents,
        timesteps=sigmas[step] * 1000,
        sigmas=sigmas[step],
        next_sigmas=sigmas[step + 1],
        sigma_max=sigmas[1].expand(3),
        log_prob_old=old,
        advantage=advantage,
        pos_cond={},
        neg_cond=None,
    )
    beta = 4e-3

    loss_sum = flow_grpo_loss(
        batch,
        new_pred=new_pred,
        ref_pred=ref_pred,
        noise_level=0.8,
        clip_range=1e-4,
        kl_beta=beta,
        metrics=MetricBuffer(group=None, device=torch.device("cpu")),
        kl_std="noise_std",
    )

    # unirl/trainer/geneval_grpo_trainer.py diffusion_loss_computation
    log_prob, mean, std = _promptrl_sde_step(sigmas, step, new_pred, latents, next_latents, 0.8)
    _, ref_mean, _ = _promptrl_sde_step(sigmas, step, ref_pred, latents, next_latents, 0.8)
    kl = ((mean - ref_mean) ** 2 / (2 * std**2)).mean(dim=(1, 2))
    ratio = torch.exp(log_prob - old)
    want = torch.maximum(-advantage * ratio, -advantage * torch.clamp(ratio, 1 - 1e-4, 1 + 1e-4)).mean()
    want = want + beta * kl.mean()
    torch.testing.assert_close(loss_sum / 3, want, rtol=1e-6, atol=0.0)


def test_the_default_kl_scale_is_flow_grpos_std_dev_t():
    pred, ref = torch.ones(1, 2), torch.zeros(1, 2)
    old = _on_policy_log_prob(pred)
    batch = _batch([0.0], [old])
    loss, _ = _loss(batch, new_pred=pred, ref_pred=ref, kl_beta=1.0)

    noise_std_loss = flow_grpo_loss(
        batch,
        new_pred=pred,
        ref_pred=ref,
        noise_level=0.7,
        clip_range=1e-4,
        kl_beta=1.0,
        metrics=MetricBuffer(group=None, device=torch.device("cpu")),
        kl_std="noise_std",
    )
    # sigma 0.5 -> 0.25: the transition's noise variance is std_dev_t^2 * 0.25
    torch.testing.assert_close(noise_std_loss, loss / 0.25)


def test_a_trainer_old_log_prob_makes_the_ratio_one_and_logs_the_engine_gap(monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 1)
    pred = torch.ones(2, 2)
    on_policy = float(_on_policy_log_prob(pred[:1]))
    batch = _batch([1.0, -3.0], [on_policy + 3e-4, on_policy - 5e-5])
    metrics = MetricBuffer(group=None, device=torch.device("cpu"))

    loss = flow_grpo_loss(
        batch,
        new_pred=pred,
        ref_pred=None,
        noise_level=0.7,
        clip_range=1e-4,
        kl_beta=0.0,
        metrics=metrics,
        old_log_prob="trainer",
    )

    torch.testing.assert_close(loss, torch.tensor(2.0))
    reduced = metrics.reduce()
    assert reduced["clipfrac"] == 0.0 and reduced["ratio_abs_minus_1"] == 0.0
    assert reduced["log_prob_mean_abs_diff"] == pytest.approx(1.75e-4, rel=1e-3)
    assert reduced["log_prob_max_abs_diff"] == pytest.approx(3e-4, rel=1e-3)
    assert reduced["engine_ratio_clipfrac"] == 0.5


def test_a_trainer_old_log_prob_keeps_the_score_function_gradient():
    from miles.backends.fsdp_utils.diffusion.sde import sde_step_log_prob

    pred = torch.tensor([[1.0, -0.5], [0.3, 2.0]], requires_grad=True)
    batch = _batch([1.0, -3.0], [0.0, 0.0])

    loss = flow_grpo_loss(
        batch,
        new_pred=pred,
        ref_pred=None,
        noise_level=0.7,
        clip_range=1e-4,
        kl_beta=0.0,
        metrics=MetricBuffer(group=None, device=torch.device("cpu")),
        old_log_prob="trainer",
    )
    (got,) = torch.autograd.grad(loss, pred)

    log_prob, _, _ = sde_step_log_prob(
        pred,
        batch.latents,
        prev_sample=batch.next_latents,
        noise_level=0.7,
        sigmas=batch.sigmas,
        next_sigmas=batch.next_sigmas,
        sigma_max=batch.sigma_max,
    )
    (want,) = torch.autograd.grad(-(batch.advantage * log_prob.reshape(-1)).sum(), pred)
    assert want.abs().sum() > 0
    torch.testing.assert_close(got, want)


def test_the_engine_gap_max_spans_micro_batches(monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 1)
    pred = torch.ones(1, 2)
    on_policy = float(_on_policy_log_prob(pred))
    metrics = MetricBuffer(group=None, device=torch.device("cpu"))
    for gap in (2e-4, -7e-4, 1e-5):
        flow_grpo_loss(
            _batch([1.0], [on_policy + gap]),
            new_pred=pred,
            ref_pred=None,
            noise_level=0.7,
            clip_range=1e-4,
            kl_beta=0.0,
            metrics=metrics,
        )

    reduced = metrics.reduce()
    assert reduced["log_prob_max_abs_diff"] == pytest.approx(7e-4, rel=1e-3)
    assert reduced["engine_ratio_clipfrac"] == pytest.approx(2 / 3)
    assert reduced["clipfrac"] == reduced["engine_ratio_clipfrac"]
