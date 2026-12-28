"""Testing whether the reference screen notices edited pictures.

The edits below change a digital photograph: tint, cracks, colour, sharpness
and an added weave. They are inspired by things forgers do, but they are image
filters, not forgeries. No real forgery has been tested. A good result here
says the screen is sensitive to such changes, not that it finds fakes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from artsleuth.core.screening import ScreeningStatus

if TYPE_CHECKING:
    from collections.abc import Sequence

    from artsleuth.core.features import Embedder
    from artsleuth.core.screening import ReferenceLibrary

EDITS: dict[str, str] = {
    "artificial_aging": "Yellow tint, crack lines and slight blur.",
    "style_transfer_perturbation": "Colours pulled towards a warm average, detail softened.",
    "material_anachronism": "Small colour shift and a regular weave pattern.",
    "composite_forgery": "All three edits together.",
}


@dataclass(frozen=True)
class EditResult:
    """Screening result for one edited version of a picture."""

    edit: str
    severity: float
    p_value: float
    flagged: bool


@dataclass(frozen=True)
class RobustnessReport:
    """Screening results before and after each edit.

    If ``original_flagged`` is true the untouched picture was already unusual,
    and ``newly_flagged`` is ``None`` because the edits prove nothing.
    """

    artist: str
    original_p_value: float
    original_flagged: bool
    results: list[EditResult]

    @property
    def newly_flagged(self) -> float | None:
        """Share of edits the screen noticed."""
        if self.original_flagged or not self.results:
            return None
        return sum(r.flagged for r in self.results) / len(self.results)


class ForgerySimulator:
    """Applies repeatable image edits, to test how stable an answer is.

    The edits are loosely inspired by things forgers do. They are image
    filters, not forgeries.

    Parameters
    ----------
    random_state:
        Seed for reproducible perturbations.
    """

    def __init__(self, *, random_state: int = 42) -> None:
        self._rng = np.random.RandomState(random_state)

    # --- Public Techniques --------------------------------------------------

    def artificial_aging(self, image: Image.Image, severity: float = 0.5) -> Image.Image:
        """Add a yellow tint, fine cracks and a slight blur.

        Parameters
        ----------
        image:
            Input RGB image.
        severity:
            Intensity of the aging effect (0–1).

        Returns
        -------
        Image.Image
            Aged version of the input.
        """
        severity = float(np.clip(severity, 0.0, 1.0))
        arr = np.array(image, dtype=np.float64) / 255.0

        # -- Varnish overlay: warm yellow-brown tint
        varnish_color = np.array([0.85, 0.72, 0.45])
        varnish_alpha = 0.15 + 0.35 * severity
        arr = arr * (1.0 - varnish_alpha) + varnish_color * varnish_alpha

        # -- Simulated craquelure
        arr = self._add_craquelure(arr, severity)

        # -- Surface wear blur
        blur_sigma = 0.3 + 1.2 * severity
        for ch in range(arr.shape[2]):
            arr[:, :, ch] = gaussian_filter(arr[:, :, ch], sigma=blur_sigma)

        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    def style_transfer_perturbation(self, image: Image.Image, severity: float = 0.5) -> Image.Image:
        """Shift the colours and the fine detail.

        Parameters
        ----------
        image:
            Input RGB image.
        severity:
            Intensity of the perturbation (0–1).

        Returns
        -------
        Image.Image
            Style-perturbed version of the input.
        """
        severity = float(np.clip(severity, 0.0, 1.0))
        arr = np.array(image, dtype=np.float64) / 255.0

        # -- Histogram shift toward a warm, desaturated target palette
        target_means = np.array([0.55, 0.45, 0.35])
        target_stds = np.array([0.18, 0.16, 0.14])
        blend = 0.2 + 0.5 * severity

        for ch in range(3):
            ch_data = arr[:, :, ch]
            src_mean = ch_data.mean()
            src_std = ch_data.std() + 1e-12
            shifted = (ch_data - src_mean) / src_std * target_stds[ch] + target_means[ch]
            arr[:, :, ch] = ch_data * (1.0 - blend) + shifted * blend

        # -- Frequency-domain texture manipulation
        arr = self._perturb_frequencies(arr, severity)

        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    def material_anachronism(self, image: Image.Image, severity: float = 0.5) -> Image.Image:
        """Shift the colours slightly towards blue and add a faint regular weave.

        Parameters
        ----------
        image:
            Input RGB image.
        severity:
            Strength of the edit (0–1).

        Returns
        -------
        Image.Image
            The edited image.
        """
        severity = float(np.clip(severity, 0.0, 1.0))
        arr = np.array(image, dtype=np.float64) / 255.0

        # -- Colour shift: boost blue channel, suppress red slightly
        spectral_shift = np.zeros_like(arr)
        spectral_shift[:, :, 0] = -0.03 * severity
        spectral_shift[:, :, 2] = 0.05 * severity
        arr = arr + spectral_shift

        # -- Uniform weave texture (periodic grid)
        h, w = arr.shape[:2]
        y_coords = np.arange(h)
        x_coords = np.arange(w)
        yy, xx = np.meshgrid(y_coords, x_coords, indexing="ij")

        period = max(4, int(12 - 6 * severity))
        weave = np.sin(2.0 * np.pi * yy / period) * np.sin(2.0 * np.pi * xx / period)
        weave_intensity = 0.01 + 0.04 * severity
        for ch in range(3):
            arr[:, :, ch] = arr[:, :, ch] + weave * weave_intensity

        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    def composite_forgery(self, image: Image.Image, severity: float = 0.5) -> Image.Image:
        """Apply all three edits, one after the other, at the same strength.

        Parameters
        ----------
        image:
            Input RGB image.
        severity:
            Intensity of the composite attack (0–1).

        Returns
        -------
        Image.Image
            Compositely attacked image.
        """
        result = self.artificial_aging(image, severity)
        result = self.style_transfer_perturbation(result, severity)
        result = self.material_anachronism(result, severity)
        return result

    def apply(self, name: str, image: Image.Image, severity: float = 0.5) -> Image.Image:
        """Apply the edit called ``name`` from :data:`EDITS`."""
        if name not in EDITS:
            raise ValueError(f"Unknown edit {name!r}. Choose from {', '.join(EDITS)}.")
        edited: Image.Image = getattr(self, name)(image.convert("RGB"), severity)
        return edited

    def _add_craquelure(self, arr: np.ndarray, severity: float) -> np.ndarray:
        """Draw random Voronoi-like dark lines to simulate paint cracking."""
        h, w = arr.shape[:2]
        n_seeds = int(20 + 80 * severity)

        seed_y = self._rng.randint(0, h, size=n_seeds)
        seed_x = self._rng.randint(0, w, size=n_seeds)

        # Build a rough Voronoi boundary map via a distance-label approach:
        # assign each pixel to its nearest seed, then mark pixels whose
        # neighbours belong to a different region.
        yy, xx = np.mgrid[:h, :w]
        distances = np.full((h, w), np.inf, dtype=np.float64)
        labels = np.zeros((h, w), dtype=np.int32)

        for i in range(n_seeds):
            d = (yy - seed_y[i]) ** 2 + (xx - seed_x[i]) ** 2
            closer = d < distances
            distances[closer] = d[closer]
            labels[closer] = i

        # Detect boundaries: pixels adjacent to a different label
        boundary = np.zeros((h, w), dtype=bool)
        boundary[:-1, :] |= labels[:-1, :] != labels[1:, :]
        boundary[:, :-1] |= labels[:, :-1] != labels[:, 1:]

        # Darken boundary pixels
        crack_darkness = 0.3 + 0.4 * severity
        crack_mask = boundary.astype(np.float64) * crack_darkness
        crack_mask = gaussian_filter(crack_mask, sigma=0.6)

        for ch in range(arr.shape[2]):
            arr[:, :, ch] = arr[:, :, ch] * (1.0 - crack_mask)

        return arr

    def _perturb_frequencies(self, arr: np.ndarray, severity: float) -> np.ndarray:
        """Manipulate frequency bands to obscure brushwork texture.

        Boosts low frequencies (broad tonal structure) and attenuates
        high frequencies (fine texture detail) in the spatial-frequency
        domain via the 2-D DFT.
        """
        h, w = arr.shape[:2]
        result = arr.copy()

        # Build radial frequency mask
        cy, cx = h // 2, w // 2
        yy, xx = np.mgrid[:h, :w]
        radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        max_radius = np.sqrt(cy**2 + cx**2) + 1e-12

        # Normalise radius to [0, 1]
        r_norm = radius / max_radius

        # Low-pass boost, high-frequency attenuation
        boost_factor = 1.0 + 0.3 * severity
        attenuate_factor = 1.0 - 0.5 * severity
        freq_weight = np.where(
            r_norm < 0.3,
            boost_factor,
            np.where(r_norm > 0.7, attenuate_factor, 1.0),
        )

        # Smooth transition between regions
        freq_weight = gaussian_filter(freq_weight, sigma=5.0)

        for ch in range(3):
            f = np.fft.fft2(arr[:, :, ch])
            f_shifted = np.fft.fftshift(f)
            f_shifted *= freq_weight
            result[:, :, ch] = np.real(np.fft.ifft2(np.fft.ifftshift(f_shifted)))

        return result


def check_robustness(
    image: Image.Image,
    artist: str,
    *,
    embed: Embedder,
    library: ReferenceLibrary,
    edits: Sequence[str] = tuple(EDITS),
    severities: Sequence[float] = (0.3, 0.5, 0.7),
    alpha: float = 0.05,
    random_state: int = 42,
) -> RobustnessReport:
    """Screen a picture and its edited versions, embedding each one afresh."""
    original = library.screen(embed(image), artist, alpha=alpha)
    if original.p_value is None:
        raise ValueError(original.note)
    simulator = ForgerySimulator(random_state=random_state)
    results = []
    for edit in edits:
        for severity in severities:
            edited = simulator.apply(edit, image, severity)
            report = library.screen(embed(edited), artist, alpha=alpha)
            assert report.p_value is not None
            results.append(
                EditResult(edit, severity, report.p_value, report.status is ScreeningStatus.UNUSUAL)
            )
    return RobustnessReport(
        artist=original.artist,
        original_p_value=original.p_value,
        original_flagged=original.status is ScreeningStatus.UNUSUAL,
        results=results,
    )
