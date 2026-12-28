"""Finding which known artist a picture resembles most.

The classifier only knows the artists in its list and always spreads its
probability over them, so it names someone even when the real painter is
missing. Each candidate therefore also carries a check against that artist's
reference works.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from artsleuth.core.screening import ReferenceLibrary, ScreeningStatus
from artsleuth.models.heads import load_heads

if TYPE_CHECKING:
    from PIL import Image

    from artsleuth.config import AnalysisConfig
    from artsleuth.core.features import Embedding


@dataclass(frozen=True)
class ArtistCandidate:
    """One artist the picture resembles.

    ``probability`` compares the artists in the list with each other.
    ``p_value`` is the share of the artist's references at least as unusual as
    the picture, or ``None`` if the artist has too few references.
    """

    artist: str
    probability: float
    p_value: float | None


@dataclass(frozen=True)
class AttributionReport:
    """Ranked candidates, and whether the picture is typical of the first one."""

    candidates: list[ArtistCandidate]
    n_known_artists: int
    fits_known_artist: bool

    @property
    def best(self) -> ArtistCandidate:
        """The most probable candidate."""
        return self.candidates[0]


def attribute_embedding(
    embedding: Embedding, library: ReferenceLibrary, *, top_k: int = 5, alpha: float = 0.05
) -> AttributionReport:
    """Rank the known artists for a picture that is already embedded."""
    head = load_heads()["artist"]
    candidates = []
    fits = False
    for rank, (artist, probability) in enumerate(head.top(embedding.joint, top_k)):
        screen = library.screen(embedding, artist, alpha=alpha)
        if rank == 0:
            fits = screen.status is ScreeningStatus.TYPICAL
        candidates.append(ArtistCandidate(artist, probability, screen.p_value))
    return AttributionReport(candidates, len(head.labels), fits)


class AttributionAnalyzer:
    """Embeds pictures and ranks the known artists for them."""

    def __init__(self, config: AnalysisConfig, library: ReferenceLibrary | None = None) -> None:
        from artsleuth.core.features import ImageEmbedder

        self._alpha = config.screening_alpha
        self._embed = ImageEmbedder(config)
        self._library = library or ReferenceLibrary.shipped()

    def attribute(self, image: Image.Image, top_k: int = 5) -> AttributionReport:
        """Rank the known artists for one picture."""
        return attribute_embedding(
            self._embed(image), self._library, top_k=top_k, alpha=self._alpha
        )
