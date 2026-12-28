"""Preparing images for the backbones, plus optional filters for old paintings.

The filters reduce varnish yellowing, crack lines and canvas weave. They are
experimental, off by default, and not used for any published result.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from torchvision import transforms

if TYPE_CHECKING:
    from PIL import Image

    from artsleuth.config import BackboneSize, BackboneType


# --- Backbone input ----------------------------------------------------------

# Each backbone expects the colour statistics it was trained with.
NORMALISATION: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {
    "dinov2": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "clip": ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
}
_INPUT_SIZE = {"dinov2": 518, "clip": 224}


def input_size(backbone_type: BackboneType, size: BackboneSize | None = None) -> int:
    """Return the side length in pixels a backbone takes."""
    from artsleuth.config import BackboneSize, BackboneType

    if BackboneType(backbone_type) is BackboneType.CLIP and size is BackboneSize.LARGE:
        return 336
    return _INPUT_SIZE[BackboneType(backbone_type).value]


def prepare_for_backbone(
    image: Image.Image,
    backbone_type: BackboneType,
    *,
    size: BackboneSize | None = None,
    enable_art_preprocessing: bool = False,
) -> torch.Tensor:
    """Resize, centre-crop and normalise an image for one backbone.

    Returns
    -------
    torch.Tensor
        Tensor of shape ``(3, S, S)``.
    """
    from artsleuth.config import BackboneType

    image = image.convert("RGB")
    if enable_art_preprocessing:
        image = normalise_canvas_texture(suppress_craquelure(correct_varnish(image)))

    side = input_size(backbone_type, size)
    mean, std = NORMALISATION[BackboneType(backbone_type).value]
    pipeline = transforms.Compose(
        [
            transforms.Resize(side, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(side),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return pipeline(image)


# --- Corrective Transforms -------------------------------------------------


def correct_varnish(
    image: Image.Image,
    strength: float = 0.3,
) -> Image.Image:
    """Attenuate warm-shifted varnish yellowing.

    Applies a channel-wise correction that reduces the red-yellow bias
    introduced by aged varnish layers, approximating the painting's
    original colour temperature.

    Parameters
    ----------
    image:
        RGB input image.
    strength:
        Correction intensity (0 = no change, 1 = aggressive).

    Returns
    -------
    Image.Image
        Colour-corrected image.
    """
    from PIL import Image as PILImage

    arr = np.array(image, dtype=np.float32)

    # Pull back the warm amber shift — most old varnish pushes R and G up
    arr[..., 0] *= 1.0 - 0.15 * strength  # red
    arr[..., 1] *= 1.0 - 0.05 * strength  # green
    arr[..., 2] *= 1.0 + 0.10 * strength  # blue

    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return PILImage.fromarray(arr)


def suppress_craquelure(
    image: Image.Image,
    kernel_size: int = 3,
) -> Image.Image:
    """Reduce craquelure (crack) noise via selective median filtering.

    A median filter suppresses the thin, high-contrast crack lines
    without blurring broader brushstroke edges — unlike Gaussian
    smoothing, which indiscriminately attenuates both.

    Parameters
    ----------
    image:
        RGB input image.
    kernel_size:
        Median filter kernel size (must be odd).

    Returns
    -------
    Image.Image
        Filtered image with reduced crack visibility.
    """
    from PIL import ImageFilter

    return image.filter(ImageFilter.MedianFilter(size=kernel_size))


def normalise_canvas_texture(
    image: Image.Image,
    frequency_cutoff: float = 0.1,
) -> Image.Image:
    """Attenuate periodic canvas-weave texture via frequency-domain filtering.

    The canvas weave produces a regular grid pattern at a frequency
    determined by thread count.  We suppress this band in the Fourier
    domain while preserving the lower-frequency brushstroke information.

    Parameters
    ----------
    image:
        RGB input image.
    frequency_cutoff:
        Normalised cutoff frequency (0–1) below which spatial frequencies
        are preserved.

    Returns
    -------
    Image.Image
        Image with attenuated canvas texture.
    """
    from PIL import Image as PILImage

    arr = np.array(image, dtype=np.float32)
    result = np.zeros_like(arr)

    for c in range(3):
        channel = arr[..., c]
        f_transform = np.fft.fft2(channel)
        f_shifted = np.fft.fftshift(f_transform)

        rows, cols = channel.shape
        crow, ccol = rows // 2, cols // 2
        r = int(min(rows, cols) * frequency_cutoff)

        # Create a soft low-pass mask
        y, x = np.ogrid[-crow : rows - crow, -ccol : cols - ccol]
        mask = np.exp(-(x * x + y * y) / (2 * (r**2 + 1e-6)))

        # Blend: preserve low frequencies, attenuate high
        f_filtered = f_shifted * (0.3 + 0.7 * mask)
        result[..., c] = np.abs(np.fft.ifft2(np.fft.ifftshift(f_filtered)))

    result = np.clip(result, 0, 255).astype(np.uint8)
    return PILImage.fromarray(result)


# --- Helpers ----------------------------------------------------------------


def clamp_resolution(image: Image.Image, max_side: int) -> Image.Image:
    """Scale an image down if its longer side exceeds ``max_side``."""
    width, height = image.size
    if max(width, height) <= max_side:
        return image
    scale = max_side / max(width, height)
    return image.resize((max(1, round(width * scale)), max(1, round(height * scale))), 3)
