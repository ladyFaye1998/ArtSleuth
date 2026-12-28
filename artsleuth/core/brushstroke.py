"""Measuring surface texture patch by patch.

Every number here comes from a photograph. Coherence and energy describe
brightness changes in the image, not the thickness of the paint, and they
change with resolution, lighting and compression. Compare only photographs
taken and scaled the same way.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from PIL import Image

    from artsleuth.config import AnalysisConfig
    from artsleuth.preprocessing.patches import Patch


@dataclass(frozen=True)
class StrokeStats:
    """Texture measurements of one patch.

    Attributes
    ----------
    orientation:
        Main direction of the marks in radians, measured anticlockwise from
        horizontal: 0 is horizontal, ``pi / 2`` is vertical.
    coherence:
        How strongly the marks share one direction, from 0 to 1.
    energy:
        Average strength of brightness changes.
    curvature:
        Average second derivative relative to ``energy``.
    """

    orientation: float
    coherence: float
    energy: float
    curvature: float


@dataclass(frozen=True)
class StrokeDescriptor:
    """Measurements, DINOv2 vector and position of one patch."""

    stats: StrokeStats
    embedding: np.ndarray
    bbox: tuple[int, int, int, int]


@dataclass
class BrushstrokeReport:
    """Texture measurements for a whole image."""

    descriptors: list[StrokeDescriptor] = field(default_factory=list)
    mean_coherence: float = 0.0
    orientation_histogram: np.ndarray = field(default_factory=lambda: np.zeros(18, np.float32))
    energy_map: np.ndarray | None = None

    @property
    def embeddings(self) -> np.ndarray:
        """Patch vectors as a ``(patches, D)`` array."""
        return np.stack([d.embedding for d in self.descriptors])

    @property
    def bboxes(self) -> list[tuple[int, int, int, int]]:
        """Patch boxes in pixels of the original image."""
        return [d.bbox for d in self.descriptors]


def stroke_stats(grey: np.ndarray) -> StrokeStats:
    """Measure one greyscale patch with values from 0 to 1.

    The structure tensor gives the direction in which brightness changes
    most. Marks run at a right angle to that, so the result is turned by 90
    degrees.
    """
    gy, gx = np.gradient(np.asarray(grey, dtype=np.float64))
    jxx, jyy, jxy = (gx * gx).mean(), (gy * gy).mean(), (gx * gy).mean()
    total = jxx + jyy
    spread = float(np.hypot(jxx - jyy, 2 * jxy))
    # Image rows count downwards, so the sign flips to give a normal angle.
    gradient_angle = -0.5 * np.arctan2(2 * jxy, jxx - jyy)
    orientation = float((gradient_angle + np.pi / 2) % np.pi)
    energy = float(np.sqrt(total))
    laplacian = np.gradient(gy, axis=0) + np.gradient(gx, axis=1)
    return StrokeStats(
        orientation=orientation,
        coherence=spread / total if total > 1e-12 else 0.0,
        energy=energy,
        curvature=float(np.abs(laplacian).mean()) / energy if energy > 1e-6 else 0.0,
    )


class BrushstrokeAnalyzer:
    """Cuts an image into patches and measures each one."""

    def __init__(self, config: AnalysisConfig) -> None:
        self._config = config

    def analyze(self, image: Image.Image) -> BrushstrokeReport:
        """Measure an image."""
        from artsleuth.preprocessing.patches import extract_patches

        patches = extract_patches(
            image,
            patch_size=self._config.patch_size,
            strategy=self._config.patch_strategy,
            max_resolution=self._config.max_resolution,
        )
        vectors = self._embed(patches)
        descriptors = [
            StrokeDescriptor(
                stats=stroke_stats(np.asarray(p.image.convert("L"), dtype=np.float64) / 255.0),
                embedding=v,
                bbox=p.bbox,
            )
            for p, v in zip(patches, vectors, strict=True)
        ]
        return _summarise(descriptors, image.size)

    def _embed(self, patches: list[Patch], batch_size: int = 16) -> np.ndarray:
        """Return one DINOv2 vector per patch."""
        from torchvision.transforms import functional as tf

        from artsleuth.config import BackboneType
        from artsleuth.models.backbones import load_backbone
        from artsleuth.preprocessing.transforms import NORMALISATION

        config, device = self._config, self._config.resolve_device()
        backbone = load_backbone(
            BackboneType.DINO_V2,
            size=config.backbone_size,
            device=device,
            cache_dir=config.cache_dir,
        )
        mean, std = NORMALISATION["dinov2"]
        tensors = [
            tf.normalize(tf.to_tensor(p.image.resize((224, 224), 3)), list(mean), list(std))
            for p in patches
        ]
        with torch.inference_mode():
            parts = [
                backbone(torch.stack(tensors[i : i + batch_size]).to(device)).cpu().numpy()
                for i in range(0, len(tensors), batch_size)
            ]
        return np.concatenate(parts)


def _summarise(
    descriptors: list[StrokeDescriptor], image_size: tuple[int, int]
) -> BrushstrokeReport:
    if not descriptors:
        return BrushstrokeReport()
    width, height = image_size
    total = np.zeros((height, width), dtype=np.float32)
    count = np.zeros((height, width), dtype=np.float32)
    for d in descriptors:
        x, y, w, h = d.bbox
        total[y : y + h, x : x + w] += d.stats.energy
        count[y : y + h, x : x + w] += 1
    histogram, _ = np.histogram(
        [d.stats.orientation for d in descriptors],
        bins=18,
        range=(0, np.pi),
        weights=[d.stats.coherence for d in descriptors],
    )
    return BrushstrokeReport(
        descriptors=descriptors,
        mean_coherence=float(np.mean([d.stats.coherence for d in descriptors])),
        orientation_histogram=histogram.astype(np.float32),
        energy_map=total / np.maximum(count, 1),
    )
