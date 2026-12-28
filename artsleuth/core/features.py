"""One place that turns an image into numbers.

Style, artist matching, screening and the stress test all use the same
:class:`Embedding`, so they are always looking at the same picture prepared in
the same way.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np
import torch

if TYPE_CHECKING:
    from PIL import Image

    from artsleuth.config import AnalysisConfig


@dataclass(frozen=True)
class Embedding:
    """CLIP and DINOv2 vectors for one image."""

    clip: np.ndarray
    dino: np.ndarray

    @property
    def joint(self) -> np.ndarray:
        """Both vectors, each scaled to unit length, joined into one."""
        return join(self.clip, self.dino)


class Embedder(Protocol):
    """Anything that can turn an image into an :class:`Embedding`."""

    def __call__(self, image: Image.Image) -> Embedding:
        """Embed one image."""
        ...


def unit(x: np.ndarray) -> np.ndarray:
    """Scale vectors to unit length along the last axis."""
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def join(clip: np.ndarray, dino: np.ndarray) -> np.ndarray:
    """Join CLIP and DINOv2 vectors after scaling each to unit length."""
    return np.concatenate([unit(clip), unit(dino)], axis=-1)


class ImageEmbedder:
    """Embeds images with the pretrained backbones named in the config."""

    def __init__(self, config: AnalysisConfig) -> None:
        self._config = config

    def __call__(self, image: Image.Image) -> Embedding:
        """Embed one image."""
        from artsleuth.config import BackboneType

        return Embedding(
            clip=self._run(image, BackboneType.CLIP), dino=self._run(image, BackboneType.DINO_V2)
        )

    def _run(self, image: Image.Image, kind: object) -> np.ndarray:
        from artsleuth.config import BackboneType
        from artsleuth.models.backbones import load_backbone
        from artsleuth.preprocessing.transforms import prepare_for_backbone

        config, device = self._config, self._config.resolve_device()
        backbone_type = BackboneType(kind)
        backbone = load_backbone(
            backbone_type, size=config.backbone_size, device=device, cache_dir=config.cache_dir
        )
        tensor = prepare_for_backbone(
            image,
            backbone_type,
            size=config.backbone_size,
            enable_art_preprocessing=config.enable_art_preprocessing,
        )
        with torch.inference_mode():
            return backbone(tensor.unsqueeze(0).to(device))[0].cpu().numpy()
