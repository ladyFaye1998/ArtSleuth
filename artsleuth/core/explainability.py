"""Showing which parts of a picture an answer depends on.

Each square of a grid is covered in turn and the picture is classified again.
Squares that lower the probability of the chosen label when covered are the
ones the answer leans on.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from artsleuth.models.heads import load_heads

if TYPE_CHECKING:
    from pathlib import Path

    from PIL import Image

    from artsleuth.core.features import Embedder


@dataclass(frozen=True)
class ExplanationMap:
    """How much each part of a picture supports one label.

    Attributes
    ----------
    heatmap:
        One value per pixel from 0 to 1; 1 marks the strongest support.
    composite:
        The heatmap drawn over the picture.
    task:
        ``style``, ``genre`` or ``artist``.
    label:
        The label being explained.
    probability:
        Probability of that label for the untouched picture.
    largest_drop:
        How far the probability falls when the most important square is covered.
    """

    heatmap: np.ndarray
    composite: np.ndarray
    task: str
    label: str
    probability: float
    largest_drop: float

    def save(self, path: str | Path) -> None:
        """Save the drawn heatmap as an image."""
        from PIL import Image

        Image.fromarray(self.composite).save(path)


def explain(
    image: Image.Image,
    embed: Embedder,
    *,
    task: str = "style",
    label: str | None = None,
    grid: int = 6,
) -> ExplanationMap:
    """Map which parts of a picture support a label.

    The picture is embedded ``grid * grid + 1`` times, so this is slow on a CPU.
    """
    from PIL import Image as PILImage

    if grid < 2:
        raise ValueError("grid must be at least 2.")
    heads = load_heads()
    if task not in heads:
        raise ValueError(f"task must be one of {sorted(heads)}.")
    head = heads[task]
    image = image.convert("RGB")
    base = head.probabilities(embed(image).joint)
    index = int(np.argmax(base)) if label is None else head.labels.index(label)

    pixels = np.asarray(image)
    fill = pixels.reshape(-1, 3).mean(axis=0).astype(np.uint8)
    xs = np.linspace(0, image.width, grid + 1).round().astype(int)
    ys = np.linspace(0, image.height, grid + 1).round().astype(int)
    drops = np.zeros((grid, grid), dtype=np.float32)
    for row in range(grid):
        for col in range(grid):
            covered = pixels.copy()
            covered[ys[row] : ys[row + 1], xs[col] : xs[col + 1]] = fill
            probs = head.probabilities(embed(PILImage.fromarray(covered)).joint)
            drops[row, col] = base[index] - probs[index]

    support = np.asarray(np.maximum(drops, 0), dtype=np.float32)
    top = float(np.max(support))
    if top > 0:
        support = support / top
    resized = PILImage.fromarray(support).resize(image.size, PILImage.Resampling.BILINEAR)
    heatmap = np.clip(np.asarray(resized, dtype=np.float32), 0, 1)
    return ExplanationMap(
        heatmap=heatmap,
        composite=_overlay(pixels, heatmap),
        task=task,
        label=head.labels[index],
        probability=float(base[index]),
        largest_drop=top,
    )


def _overlay(pixels: np.ndarray, heatmap: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    from matplotlib import colormaps

    colours = colormaps["inferno"](heatmap)[..., :3] * 255
    return ((1 - alpha) * pixels + alpha * colours).round().astype(np.uint8)
