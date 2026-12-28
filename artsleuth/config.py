"""Settings shared by every analysis stage."""

from __future__ import annotations

from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field


class BackboneType(str, Enum):
    """The two pretrained vision transformers ArtSleuth uses."""

    DINO_V2 = "dinov2"
    CLIP = "clip"


class BackboneSize(str, Enum):
    """Model size. Only ``base`` has trained classifiers and references."""

    SMALL = "small"
    BASE = "base"
    LARGE = "large"


class PatchStrategy(str, Enum):
    """How analysis patches are chosen from an image."""

    GRID = "grid"
    SALIENT = "salient"
    ADAPTIVE = "adaptive"


class AnalysisConfig(BaseModel):
    """Settings for one analysis run.

    Attributes
    ----------
    backbone_size:
        Model size. The shipped classifiers and reference statistics were
        built with ``base``; other sizes fall back to zero-shot style labels
        and need references of your own.
    patch_size:
        Side length in pixels of brushstroke patches.
    patch_strategy:
        Which patches are analysed.
    screening_alpha:
        Share of genuine works the reference screen is allowed to flag.
    max_regions:
        Upper limit on the number of regions in the region map.
    device:
        PyTorch device, or ``None`` to pick one automatically.
    cache_dir:
        Where backbone weights are stored. ``None`` uses the Hugging Face cache.
    max_resolution:
        Images with a longer side than this are scaled down for patch analysis.
    enable_art_preprocessing:
        Apply the experimental varnish, crack and canvas filters first. The
        published results do not use them.
    """

    model_config = {"frozen": True, "extra": "forbid"}

    backbone_size: BackboneSize = BackboneSize.BASE
    patch_size: int = Field(default=224, ge=56, le=1024)
    patch_strategy: PatchStrategy = PatchStrategy.ADAPTIVE
    screening_alpha: float = Field(default=0.05, gt=0.0, lt=0.5)
    max_regions: int = Field(default=6, ge=2, le=12)
    device: str | None = None
    cache_dir: Path | None = None
    max_resolution: int = Field(default=2048, ge=256, le=8192)
    enable_art_preprocessing: bool = False

    def resolve_device(self) -> str:
        """Return the device to use, detecting one if none was set."""
        if self.device is not None:
            return self.device
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
