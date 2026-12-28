"""Running every analysis on one picture."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from artsleuth.core.attribution import attribute_embedding
from artsleuth.core.brushstroke import BrushstrokeAnalyzer
from artsleuth.core.features import ImageEmbedder
from artsleuth.core.regions import map_regions
from artsleuth.core.screening import ReferenceLibrary
from artsleuth.core.style import classify_embedding
from artsleuth.utils.io import load_image

if TYPE_CHECKING:
    from pathlib import Path

    from artsleuth.config import AnalysisConfig
    from artsleuth.core.attribution import AttributionReport
    from artsleuth.core.brushstroke import BrushstrokeReport
    from artsleuth.core.explainability import ExplanationMap
    from artsleuth.core.features import Embedding
    from artsleuth.core.regions import RegionReport
    from artsleuth.core.screening import ScreeningReport
    from artsleuth.core.style import StyleReport


@dataclass(frozen=True)
class AnalysisResult:
    """Everything ArtSleuth found in one picture.

    ``screening`` is ``None`` unless a reference artist was given.
    """

    image_path: str
    config: AnalysisConfig
    embedding: Embedding
    style: StyleReport
    attribution: AttributionReport
    brushstrokes: BrushstrokeReport
    regions: RegionReport
    screening: ScreeningReport | None = None

    def explain(self, task: str = "style", *, grid: int = 6) -> ExplanationMap:
        """Map which parts of the picture an answer depends on."""
        from artsleuth.core.explainability import explain

        return explain(
            load_image(self.image_path), ImageEmbedder(self.config), task=task, grid=grid
        )

    def summary(self) -> str:
        """Return the result as plain text."""
        best = self.attribution.best
        if self.attribution.fits_known_artist:
            fit = f"does not stand out from {best.artist}'s reference works"
        elif best.p_value is None:
            fit = f"not checked: too few reference works by {best.artist}"
        else:
            fit = "stands out from this artist's reference works; may be someone not in the list"
        lines = [
            f"ArtSleuth: {self.image_path}",
            f"  Style      : {self.style.style.label} ({self.style.style.confidence:.0%})",
            f"  Genre      : {self.style.genre.label} ({self.style.genre.confidence:.0%})",
            f"  Resembles  : {best.artist} ({best.probability:.0%} among "
            f"{self.attribution.n_known_artists} known artists)",
            f"               {fit}",
            f"  Texture    : direction coherence {self.brushstrokes.mean_coherence:.2f} "
            f"over {len(self.brushstrokes.descriptors)} patches",
            f"  Regions    : {len(self.regions.regions)} visually distinct "
            "(content, not separate painters)",
        ]
        if self.screening is not None:
            lines.append(f"  Screening  : {self.screening.note}")
        return "\n".join(lines)


def run_pipeline(
    image_path: str | Path,
    *,
    config: AnalysisConfig,
    reference_artist: str | None = None,
    library: ReferenceLibrary | None = None,
) -> AnalysisResult:
    """Analyse one picture.

    Parameters
    ----------
    image_path:
        Path to the picture.
    config:
        Settings.
    reference_artist:
        Compare the picture with this artist's references.
    library:
        References to use. Defaults to the ones that ship with ArtSleuth.
    """
    image = load_image(image_path)
    library = library or ReferenceLibrary.shipped()
    embedding = ImageEmbedder(config)(image)
    brushstrokes = BrushstrokeAnalyzer(config).analyze(image)
    regions = map_regions(
        brushstrokes.embeddings,
        brushstrokes.bboxes,
        image.size,
        max_regions=config.max_regions,
        coherences=np.array([d.stats.coherence for d in brushstrokes.descriptors]),
        energies=np.array([d.stats.energy for d in brushstrokes.descriptors]),
    )
    screening = None
    if reference_artist:
        screening = library.screen(embedding, reference_artist, alpha=config.screening_alpha)
    return AnalysisResult(
        image_path=str(image_path),
        config=config,
        embedding=embedding,
        style=classify_embedding(embedding),
        attribution=attribute_embedding(embedding, library, alpha=config.screening_alpha),
        brushstrokes=brushstrokes,
        regions=regions,
        screening=screening,
    )
