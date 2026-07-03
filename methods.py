from __future__ import annotations

import time
import warnings
from typing import Callable

import torch

from models import FLUX
from whitening import WhiteningConfig, make_whitener

Tensor = torch.Tensor;


def squared_schedule(num_steps: int) -> list[float]:
    u = torch.linspace(0.0, 1.0, num_steps + 1, dtype=torch.float64);
    return (1.0 - u.square()).tolist();


def randn_like(x: Tensor, generator: torch.Generator) -> Tensor:
    return torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator);


def base_kernel_mean_from_clean(x: Tensor, clean: Tensor, t: float, target_t: float, sigma: float) -> Tensor:
    velocity = (x - clean) / t;
    negative_score = (x + (1.0 - t) * velocity) / t;
    dt = t - target_t;
    return x - velocity * dt - 0.5 * sigma**2 * negative_score;


def sample_noisetilt(
    *,
    flux: FLUX,
    reward_model: Callable[[Tensor], Tensor],
    prompt: str,
    seed: int,
    num_samples: int,
    num_steps: int,
    g_coeff: float,
    g_exp: float,
    rho: float,
    guidance: float,
    whitening_alpha: float,
    fast_whitening: bool = False,
    whitening_config: WhiteningConfig | None = None,
) -> dict[str, object]:
    """ECCV 2026 NoiseTilt sampler with Best-of-N over independent trajectories.""";
    if num_samples < 1:
        raise ValueError("num_samples must be at least 1");
    condition = flux.prepare_prompt(prompt);
    try:
        whitener = make_whitener(
            condition.latent_shape,
            device=flux.device,
            alpha=whitening_alpha,
            fast=fast_whitening,
            config=whitening_config,
        );
    except RuntimeError as exc:
        if not fast_whitening:
            raise;
        warnings.warn(f"{exc} Falling back to the PyTorch whitening operator.", stacklevel=2);
        whitener = make_whitener(
            condition.latent_shape,
            device=flux.device,
            alpha=whitening_alpha,
            fast=False,
            config=whitening_config,
        );
    generator = torch.Generator(device=flux.device).manual_seed(seed);
    times = squared_schedule(num_steps);
    sqrt_rho = rho**0.5;
    sqrt_residual = (1.0 - rho) ** 0.5;
    best_reward = -float("inf");
    best_image: Tensor | None = None;
    best_sample = -1;
    start = time.perf_counter();

    for sample_idx in range(num_samples):
        x = torch.randn(condition.latent_shape, device=flux.device, dtype=torch.float32, generator=generator);
        for t, target_t in zip(times[:-1], times[1:]):
            dt = t - target_t;
            g_t = g_coeff * t**g_exp;
            sigma = g_t * dt**0.5;
            signal = flux.reward_gradient(x, reward_model, t=t, condition=condition, guidance=guidance);
            gradient = signal.gradient.detach().to(torch.float32);
            clean = signal.clean_latent.detach().to(torch.float32);
            grad_rms = gradient.square().mean().sqrt();
            if torch.isfinite(grad_rms) and grad_rms > 0:
                whitened = whitener.whiten(gradient / grad_rms.clamp_min(1e-12));
            else:
                whitened = torch.randn_like(gradient);

            with torch.no_grad():
                mean = base_kernel_mean_from_clean(x, clean, t, target_t, sigma);
                epsilon = randn_like(x, generator);
                x = mean + sigma * (sqrt_rho * whitened + sqrt_residual * epsilon);

        with torch.no_grad():
            final_image = flux.decode(x);
            final_reward = float(reward_model(final_image).mean().item());
        if final_reward > best_reward:
            best_reward = final_reward;
            best_image = final_image.detach();
            best_sample = sample_idx;

    if best_image is None:
        raise RuntimeError("NoiseTilt sampling did not produce an image");

    return {
        "image": best_image,
        "target_reward": best_reward,
        "best_sample": best_sample,
        "seconds": time.perf_counter() - start,
    };
