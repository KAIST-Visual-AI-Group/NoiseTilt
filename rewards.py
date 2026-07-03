from __future__ import annotations

from pathlib import Path
from urllib.request import urlretrieve

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms.functional import to_pil_image

Tensor = torch.Tensor;


class AestheticMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__();
        self.layers = nn.Sequential(
            nn.Linear(768, 1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.Linear(16, 1),
        );

    def forward(self, embedding: Tensor) -> Tensor:
        return self.layers(embedding);


class AestheticScorer(nn.Module):
    """Aesthetic Score reward.""";

    DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "assets" / "sac+logos+ava1-l14-linearMSE.pth";
    WEIGHTS_URL = (
        "https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/main/"
        "sac%2Blogos%2Bava1-l14-linearMSE.pth"
    );

    def __init__(
        self,
        *,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float32,
        local_files_only: bool = False,
        cache_dir: str | Path | None = None,
    ) -> None:
        super().__init__();
        path = self.DEFAULT_WEIGHTS;
        if not path.exists():
            if local_files_only:
                raise FileNotFoundError(
                    f"Aesthetic Score weights not found at {path}. Download sac+logos+ava1-l14-linearMSE.pth "
                    "from https://github.com/christophschuhmann/improved-aesthetic-predictor "
                    "or run without --local-files-only to download it automatically."
                );
            path.parent.mkdir(parents=True, exist_ok=True);
            urlretrieve(self.WEIGHTS_URL, path);

        from transformers import CLIPModel

        self.device = torch.device(device);
        self.dtype = dtype;
        self.clip = CLIPModel.from_pretrained(
            "openai/clip-vit-large-patch14",
            local_files_only=local_files_only,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
        ).to(self.device, dtype=dtype);
        self.mlp = AestheticMLP().to(self.device, dtype=dtype);
        state = torch.load(path, map_location=self.device, weights_only=True);
        self.mlp.load_state_dict(state);
        self.requires_grad_(False);
        self.eval();
        self.register_buffer(
            "mean",
            torch.tensor([0.48145466, 0.4578275, 0.40821073], device=self.device).view(1, 3, 1, 1),
        );
        self.register_buffer(
            "std",
            torch.tensor([0.26862954, 0.26130258, 0.27577711], device=self.device).view(1, 3, 1, 1),
        );

    def forward(self, images: Tensor, prompts: str | list[str] | None = None) -> Tensor:
        images = F.interpolate(images, size=(224, 224), mode="bilinear", align_corners=False);
        images = images.to(self.dtype);
        images = (images - self.mean.to(self.dtype)) / self.std.to(self.dtype);
        embedding = self.clip.get_image_features(pixel_values=images);
        embedding = F.normalize(embedding, dim=-1);
        return self.mlp(embedding).squeeze(-1);


class PickScoreScorer(nn.Module):
    """PickScore reward for image-text pairs.""";

    MODEL_ID = "yuvalkirstain/PickScore_v1";
    PROCESSOR_ID = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K";

    def __init__(
        self,
        *,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float32,
        model_id: str = MODEL_ID,
        processor_id: str = PROCESSOR_ID,
        local_files_only: bool = False,
        cache_dir: str | Path | None = None,
    ) -> None:
        super().__init__();
        from transformers import AutoModel, AutoProcessor

        self.device = torch.device(device);
        self.dtype = dtype;
        self.processor = AutoProcessor.from_pretrained(
            processor_id,
            local_files_only=local_files_only,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
        );
        self.model = AutoModel.from_pretrained(
            model_id,
            local_files_only=local_files_only,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
        ).to(self.device, dtype=dtype);
        self.requires_grad_(False);
        self.eval();

    @torch.no_grad()
    def forward(self, images: Tensor, prompts: str | list[str]) -> Tensor:
        prompts = [prompts] if isinstance(prompts, str) else prompts;
        pil_images = [to_pil_image(image.detach().cpu().clamp(0, 1)) for image in images];
        if len(prompts) == 1 and len(pil_images) > 1:
            prompts = prompts * len(pil_images);
        if len(prompts) != len(pil_images):
            raise ValueError("PickScore expects one prompt per image, or one prompt for all images");

        image_inputs = self.processor(
            images=pil_images,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        ).to(self.device);
        text_inputs = self.processor(
            text=prompts,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        ).to(self.device);
        image_embeds = self.model.get_image_features(pixel_values=image_inputs["pixel_values"].to(self.dtype));
        text_kwargs = {
            "input_ids": text_inputs["input_ids"],
            "attention_mask": text_inputs.get("attention_mask"),
        };
        text_kwargs = {key: value for key, value in text_kwargs.items() if value is not None};
        text_embeds = self.model.get_text_features(**text_kwargs);
        image_embeds = F.normalize(image_embeds, dim=-1);
        text_embeds = F.normalize(text_embeds, dim=-1);
        logit_scale = self.model.logit_scale.exp() if hasattr(self.model, "logit_scale") else 1.0;
        return (logit_scale * image_embeds * text_embeds).sum(dim=-1).to(torch.float32);


def build_aesthetic(
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.float32,
    local_files_only: bool = False,
    cache_dir: str | Path | None = None,
) -> nn.Module:
    return AestheticScorer(
        device=device,
        dtype=dtype,
        local_files_only=local_files_only,
        cache_dir=cache_dir,
    );


def build_pickscore(
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.float32,
    local_files_only: bool = False,
    cache_dir: str | Path | None = None,
) -> nn.Module:
    return PickScoreScorer(
        device=device,
        dtype=dtype,
        local_files_only=local_files_only,
        cache_dir=cache_dir,
    );


REWARD_REGISTRY = {
    "aesthetic": build_aesthetic,
    "pickscore": build_pickscore,
};


def _choices(registry: dict[str, object]) -> str:
    return ", ".join(sorted(registry));


def reward_choices() -> list[str]:
    return sorted(REWARD_REGISTRY);


def build_reward(
    name: str,
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.float32,
    local_files_only: bool = False,
    cache_dir: str | Path | None = None,
) -> nn.Module:
    key = name.lower();
    if key not in REWARD_REGISTRY:
        raise ValueError(f"unknown reward '{name}'. Available rewards: {_choices(REWARD_REGISTRY)}");
    return REWARD_REGISTRY[key](
        device=device,
        dtype=dtype,
        local_files_only=local_files_only,
        cache_dir=cache_dir,
    );
