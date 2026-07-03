from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch

Tensor = torch.Tensor;


@dataclass
class FluxCondition:
    prompt: str | list[str];
    prompt_embeds: Tensor;
    pooled_prompt_embeds: Tensor;
    text_ids: Tensor;
    image_ids: Tensor;
    latent_shape: tuple[int, ...];


@dataclass
class FluxRewardGradient:
    reward: Tensor;
    gradient: Tensor;
    image: Tensor;
    clean_latent: Tensor;


class FLUX:
    """Differentiable FLUX wrapper for reward-gradient sampling.""";

    MODEL_IDS = {
        "schnell": "black-forest-labs/FLUX.1-schnell",
        "dev": "black-forest-labs/FLUX.1-dev",
    };

    def __init__(
        self,
        variant: str = "schnell",
        *,
        model_id: str | None = None,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        height: int = 512,
        width: int = 512,
        pipeline: Any | None = None,
        enable_gradient_checkpointing: bool = False,
        local_files_only: bool = False,
        cache_dir: str | Path | None = None,
    ) -> None:
        if variant not in self.MODEL_IDS and model_id is None:
            raise ValueError(f"unknown FLUX variant: {variant}");
        self.variant = variant;
        self.model_id = model_id or self.MODEL_IDS[variant];
        self.device = torch.device(device);
        self.dtype = dtype;
        self.height = height;
        self.width = width;

        if pipeline is None:
            from diffusers import FluxPipeline

            pipeline = FluxPipeline.from_pretrained(
                self.model_id,
                torch_dtype=dtype,
                local_files_only=local_files_only,
                cache_dir=str(cache_dir) if cache_dir is not None else None,
            );

        self.pipe = pipeline.to(self.device);
        self.pipe.set_progress_bar_config(disable=True);
        self._freeze_models();
        if enable_gradient_checkpointing:
            self.pipe.transformer.enable_gradient_checkpointing();
        self.condition: FluxCondition | None = None;

    def _freeze_models(self) -> None:
        for name in ("text_encoder", "text_encoder_2", "transformer", "vae"):
            module = getattr(self.pipe, name, None);
            if module is not None:
                module.eval();
                module.requires_grad_(False);

    def prepare_prompt(
        self,
        prompt: str | list[str],
        *,
        height: int | None = None,
        width: int | None = None,
        max_sequence_length: int = 512,
    ) -> FluxCondition:
        height = height or self.height;
        width = width or self.width;
        prompts = [prompt] if isinstance(prompt, str) else prompt;
        prompt_embeds, pooled, text_ids = self.pipe.encode_prompt(
            prompt=prompts,
            prompt_2=None,
            device=self.device,
            num_images_per_prompt=1,
            max_sequence_length=max_sequence_length,
        );
        channels = self.pipe.transformer.config.in_channels // 4;
        latents, image_ids = self.pipe.prepare_latents(
            len(prompts),
            channels,
            height,
            width,
            prompt_embeds.dtype,
            self.device,
            generator=None,
            latents=None,
        );
        condition = FluxCondition(
            prompt=prompt,
            prompt_embeds=prompt_embeds,
            pooled_prompt_embeds=pooled,
            text_ids=text_ids,
            image_ids=image_ids,
            latent_shape=tuple(latents.shape),
        );
        self.condition = condition;
        self.height, self.width = height, width;
        return condition;

    def _condition(self, condition: FluxCondition | None) -> FluxCondition:
        condition = condition or self.condition;
        if condition is None:
            raise RuntimeError("call prepare_prompt() or pass condition= first");
        return condition;

    def _velocity(
        self,
        latent: Tensor,
        t: float | Tensor,
        *,
        condition: FluxCondition | None = None,
        guidance: float = 1.0,
    ) -> Tensor:
        condition = self._condition(condition);
        model_latent = latent.to(self.dtype);
        timestep = torch.as_tensor(t, device=latent.device, dtype=model_latent.dtype).flatten();
        if timestep.numel() == 1:
            timestep = timestep.expand(latent.shape[0]);
        use_guidance = self.variant == "dev" or getattr(
            self.pipe.transformer.config,
            "guidance_embeds",
            False,
        );
        guidance_tensor = None;
        if use_guidance:
            guidance_tensor = torch.full(
                (latent.shape[0],),
                guidance,
                device=latent.device,
                dtype=torch.float32,
            );
        return self.pipe.transformer(
            hidden_states=model_latent,
            timestep=timestep,
            guidance=guidance_tensor,
            img_ids=condition.image_ids.to(model_latent.dtype),
            joint_attention_kwargs=None,
            return_dict=False,
            encoder_hidden_states=condition.prompt_embeds.to(model_latent.dtype),
            pooled_projections=condition.pooled_prompt_embeds.to(model_latent.dtype),
            txt_ids=condition.text_ids.to(model_latent.dtype),
        )[0].to(latent.dtype);

    def kernel_mean(
        self,
        latent: Tensor,
        current_t: float,
        target_t: float,
        *,
        sigma: float | Tensor = 0.0,
        condition: FluxCondition | None = None,
        guidance: float = 1.0,
    ) -> Tensor:
        velocity = self._velocity(latent, current_t, condition=condition, guidance=guidance);
        dt = current_t - target_t;
        mean = latent - velocity * dt;
        sigma = torch.as_tensor(sigma, device=latent.device, dtype=latent.dtype);
        if bool(torch.any(sigma != 0).item()):
            t_tensor = torch.as_tensor(current_t, device=latent.device, dtype=latent.dtype).clamp_min(1e-5);
            negative_score = (latent + (1.0 - t_tensor) * velocity) / t_tensor;
            mean = mean - 0.5 * sigma.square() * negative_score;
        return mean;

    def reward_gradient(
        self,
        latent: Tensor,
        reward_model: Callable[[Tensor], Tensor],
        *,
        t: float | None = None,
        condition: FluxCondition | None = None,
        guidance: float = 1.0,
        normalize_image: bool = True,
        create_graph: bool = False,
    ) -> FluxRewardGradient:
        if not latent.requires_grad:
            latent = latent.detach().requires_grad_(True);
        current_t = 1.0 if t is None else float(t);
        clean_latent = self.kernel_mean(
            latent,
            current_t=current_t,
            target_t=0.0,
            sigma=0.0,
            condition=condition,
            guidance=guidance,
        );
        image = self.decode(clean_latent, normalize=normalize_image);
        reward = reward_model(image);
        gradient = torch.autograd.grad(
            reward.sum(),
            latent,
            create_graph=create_graph,
            retain_graph=create_graph,
        )[0];
        return FluxRewardGradient(reward, gradient, image, clean_latent);

    def decode(self, latent: Tensor, *, normalize: bool = True) -> Tensor:
        image = self.pipe._unpack_latents(
            latent,
            self.height,
            self.width,
            self.pipe.vae_scale_factor,
        );
        image = image / self.pipe.vae.config.scaling_factor + self.pipe.vae.config.shift_factor;
        image = self.pipe.vae.decode(image.to(self.pipe.vae.dtype), return_dict=False)[0];
        if normalize:
            image = (image * 0.5 + 0.5).clamp(0, 1);
        return image.to(torch.float32);


MODEL_REGISTRY = {
    "flux": FLUX,
};


def build_model(
    name: str,
    *,
    variant: str = "schnell",
    model_id: str | None = None,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    height: int = 512,
    width: int = 512,
    enable_gradient_checkpointing: bool = False,
    local_files_only: bool = False,
    cache_dir: str | Path | None = None,
) -> FLUX:
    key = name.lower();
    if key not in MODEL_REGISTRY:
        choices = ", ".join(sorted(MODEL_REGISTRY));
        raise ValueError(f"unknown model '{name}'. Available models: {choices}");
    return MODEL_REGISTRY[key](
        variant,
        model_id=model_id,
        device=device,
        dtype=dtype,
        height=height,
        width=width,
        enable_gradient_checkpointing=enable_gradient_checkpointing,
        local_files_only=local_files_only,
        cache_dir=cache_dir,
    );
