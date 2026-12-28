"""Naming the style and genre of a picture."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from artsleuth.models.heads import load_heads

if TYPE_CHECKING:
    from PIL import Image

    from artsleuth.config import AnalysisConfig
    from artsleuth.core.features import Embedding

# Approximate dates of the WikiArt style labels. They describe the movement,
# not the picture: a later artist can paint in an earlier style.
STYLE_DATES: dict[str, tuple[int, int]] = {
    "Abstract Expressionism": (1940, 1965),
    "Action Painting": (1945, 1960),
    "Analytical Cubism": (1909, 1912),
    "Art Nouveau": (1890, 1910),
    "Baroque": (1590, 1750),
    "Color Field Painting": (1950, 1975),
    "Contemporary Realism": (1970, 2020),
    "Cubism": (1907, 1925),
    "Early Renaissance": (1400, 1500),
    "Expressionism": (1905, 1935),
    "Fauvism": (1900, 1910),
    "High Renaissance": (1490, 1530),
    "Impressionism": (1860, 1890),
    "Mannerism Late Renaissance": (1520, 1600),
    "Minimalism": (1960, 1975),
    "Naive Art Primitivism": (1880, 1940),
    "New Realism": (1960, 1970),
    "Northern Renaissance": (1430, 1570),
    "Pointillism": (1884, 1910),
    "Pop Art": (1955, 1975),
    "Post Impressionism": (1880, 1910),
    "Realism": (1840, 1900),
    "Rococo": (1720, 1780),
    "Romanticism": (1780, 1850),
    "Symbolism": (1880, 1910),
    "Synthetic Cubism": (1912, 1925),
    "Ukiyo-e": (1670, 1900),
}


@dataclass(frozen=True)
class Prediction:
    """The most probable label and the runners-up."""

    label: str
    confidence: float
    top_k: list[tuple[str, float]]


@dataclass(frozen=True)
class StyleReport:
    """Style and genre of one picture.

    ``style_dates`` gives the usual years of the predicted style. It is a
    property of the movement, not a dating of the picture.
    """

    style: Prediction
    genre: Prediction

    @property
    def style_dates(self) -> tuple[int, int] | None:
        """Usual first and last year of the predicted style."""
        return STYLE_DATES.get(self.style.label)


def classify_embedding(embedding: Embedding, top_k: int = 5) -> StyleReport:
    """Classify a picture that is already embedded."""
    heads = load_heads()

    def predict(task: str) -> Prediction:
        top = heads[task].top(embedding.joint, top_k)
        return Prediction(label=top[0][0], confidence=top[0][1], top_k=top)

    return StyleReport(style=predict("style"), genre=predict("genre"))


class StyleClassifier:
    """Embeds and classifies pictures."""

    def __init__(self, config: AnalysisConfig) -> None:
        from artsleuth.core.features import ImageEmbedder

        self._embed = ImageEmbedder(config)

    def classify(self, image: Image.Image, top_k: int = 5) -> StyleReport:
        """Classify one picture."""
        return classify_embedding(self._embed(image), top_k)
