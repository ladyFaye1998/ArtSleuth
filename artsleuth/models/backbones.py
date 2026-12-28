"""Loading DINOv2 and CLIP from the Hugging Face Hub."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from artsleuth.config import BackboneSize, BackboneType

DINO_MODELS = {
    "small": "facebook/dinov2-small",
    "base": "facebook/dinov2-base",
    "large": "facebook/dinov2-large",
}
CLIP_MODELS = {
    "small": "openai/clip-vit-base-patch32",
    "base": "openai/clip-vit-large-patch14",
    "large": "openai/clip-vit-large-patch14-336",
}
_DINO_DIMS = {"small": 384, "base": 768, "large": 1024}
_CLIP_DIMS = {"small": 512, "base": 768, "large": 768}
_CACHE: dict[tuple[str, str, str], nn.Module] = {}


class DinoBackbone(nn.Module):
    """DINOv2 returning one vector per image, or its patch tokens."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: Tensor) -> Tensor:
        """Return the class token, ``(B, D)``."""
        return self.model(pixel_values=x).last_hidden_state[:, 0].float()

    def patch_tokens(self, x: Tensor) -> Tensor:
        """Return the patch tokens, ``(B, N, D)``."""
        return self.model(pixel_values=x).last_hidden_state[:, 1:].float()


class ClipBackbone(nn.Module):
    """CLIP returning projected image vectors, with access to the text side."""

    def __init__(self, model: nn.Module, name: str, cache_dir: Path | None) -> None:
        super().__init__()
        self.model = model
        self._name = name
        self._cache_dir = cache_dir
        self._tokenizer = None

    def forward(self, x: Tensor) -> Tensor:
        """Return projected image embeddings, ``(B, D)``."""
        pooled = self.model.vision_model(pixel_values=x)[1]
        return self.model.visual_projection(pooled).float()

    @torch.no_grad()
    def encode_text(self, texts: list[str]) -> Tensor:
        """Return unit-length text embeddings, ``(len(texts), D)``."""
        if self._tokenizer is None:
            from transformers import CLIPTokenizerFast

            self._tokenizer = CLIPTokenizerFast.from_pretrained(
                self._name, cache_dir=self._cache_dir
            )
        device = next(self.model.parameters()).device
        tokens = self._tokenizer(texts, return_tensors="pt", padding=True, truncation=True)
        pooled = self.model.text_model(**tokens.to(device))[1]
        return nn.functional.normalize(self.model.text_projection(pooled).float(), dim=-1)


def load_backbone(
    backbone_type: BackboneType,
    *,
    size: BackboneSize | None = None,
    device: str = "cpu",
    cache_dir: Path | None = None,
) -> nn.Module:
    """Load a pretrained backbone, reusing it if it is already in memory."""
    from artsleuth.config import BackboneType

    key = size.value if size is not None else "base"
    kind = BackboneType(backbone_type)
    cached = _CACHE.get((kind.value, key, device))
    if cached is not None:
        return cached

    backbone: nn.Module
    if kind is BackboneType.DINO_V2:
        from transformers import AutoModel

        backbone = DinoBackbone(AutoModel.from_pretrained(DINO_MODELS[key], cache_dir=cache_dir))
    else:
        from transformers import CLIPModel

        name = CLIP_MODELS[key]
        model = CLIPModel.from_pretrained(name, cache_dir=cache_dir)
        backbone = ClipBackbone(model, name, cache_dir)

    backbone = backbone.eval().requires_grad_(False).to(device)
    _CACHE[(kind.value, key, device)] = backbone
    return backbone


def embedding_dim(backbone_type: BackboneType, size: BackboneSize | None = None) -> int:
    """Return the length of the vector a backbone produces."""
    from artsleuth.config import BackboneType

    key = size.value if size is not None else "base"
    dims = _DINO_DIMS if BackboneType(backbone_type) is BackboneType.DINO_V2 else _CLIP_DIMS
    return dims[key]
