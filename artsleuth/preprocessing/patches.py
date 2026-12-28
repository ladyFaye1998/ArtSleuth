"""Cutting an image into patches for brushstroke analysis.

* ``grid`` covers the whole image evenly.
* ``salient`` keeps the patches with the most detail.
* ``adaptive`` (default) is the grid plus extra patches where detail is highest.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from artsleuth.preprocessing.transforms import clamp_resolution

if TYPE_CHECKING:
    from PIL import Image

    from artsleuth.config import PatchStrategy

Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class Patch:
    """A square crop and where it came from.

    ``bbox`` is ``(x, y, width, height)`` in pixels of the original image.
    """

    image: Image.Image
    bbox: Box


def extract_patches(
    image: Image.Image,
    *,
    patch_size: int = 224,
    strategy: PatchStrategy | str = "adaptive",
    max_resolution: int = 2048,
    overlap: float = 0.25,
    salient_count: int = 16,
) -> list[Patch]:
    """Cut an image into square patches.

    Large images are scaled down to ``max_resolution`` first, and images
    smaller than one patch are scaled up, so every image gives at least one.
    """
    from artsleuth.config import PatchStrategy

    if not 0 <= overlap < 1:
        raise ValueError("overlap must be at least 0 and below 1.")
    kind = PatchStrategy(strategy)
    original_size = image.size
    work = clamp_resolution(image.convert("RGB"), max_resolution)
    if min(work.size) < patch_size:
        scale = patch_size / min(work.size)
        work = work.resize(
            (
                max(patch_size, round(work.width * scale)),
                max(patch_size, round(work.height * scale)),
            ),
            3,
        )

    corners: list[tuple[int, int]] = []
    if kind is not PatchStrategy.SALIENT:
        corners += _grid(work.size, patch_size, max(1, round(patch_size * (1 - overlap))))
    if kind is not PatchStrategy.GRID:
        limit = salient_count if kind is PatchStrategy.ADAPTIVE else 4 * salient_count
        corners += _most_detailed(work, patch_size, limit)

    fx, fy = original_size[0] / work.width, original_size[1] / work.height
    return [
        Patch(
            image=work.crop((x, y, x + patch_size, y + patch_size)),
            bbox=(
                round(x * fx),
                round(y * fy),
                max(1, round(patch_size * fx)),
                max(1, round(patch_size * fy)),
            ),
        )
        for x, y in dict.fromkeys(corners)
    ]


def _starts(length: int, patch: int, step: int) -> list[int]:
    """Start positions covering ``length``, including the far edge."""
    last = length - patch
    starts = list(range(0, last + 1, step))
    if starts[-1] != last:
        starts.append(last)
    return starts


def _grid(size: tuple[int, int], patch: int, step: int) -> list[tuple[int, int]]:
    return [(x, y) for y in _starts(size[1], patch, step) for x in _starts(size[0], patch, step)]


def _most_detailed(image: Image.Image, patch: int, limit: int) -> list[tuple[int, int]]:
    gy, gx = np.gradient(np.asarray(image.convert("L"), dtype=np.float32))
    detail = np.hypot(gx, gy)
    corners = _grid(image.size, patch, max(1, patch // 2))
    corners.sort(key=lambda c: -float(detail[c[1] : c[1] + patch, c[0] : c[0] + patch].mean()))
    return corners[:limit]
