"""Comparing two pictures.

A raw cosine similarity means little by itself. The comparison therefore also
says how often two pictures by *different* artists are at least this similar,
measured on WikiArt test images.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from artsleuth.models import heads

if TYPE_CHECKING:
    from artsleuth.core.features import Embedding


@dataclass(frozen=True)
class Similarity:
    """Similarity of two pictures.

    ``different_artists`` and ``same_artist`` are the shares of picture pairs
    of that kind that are at least this similar.
    """

    cosine: float
    different_artists: float
    same_artist: float

    @property
    def note(self) -> str:
        """The result in plain words."""
        different = _share(self.different_artists)
        same = _share(self.same_artist).lower()
        return (
            f"{different} of picture pairs by different artists, and {same} of pairs by the "
            "same artist, are at least this similar. Similarity reflects subject and period "
            "as well as the painter, so it does not show who painted either picture."
        )


def _share(value: float) -> str:
    return "Fewer than 1%" if value < 0.01 else f"{value:.0%}"


def compare_embeddings(a: Embedding, b: Embedding) -> Similarity:
    """Compare two embedded pictures."""
    x, y = a.joint, b.joint
    cosine = float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))
    with np.load(heads.CLASSIFIERS_FILE, allow_pickle=False) as data:
        different, same = data["pairs_different"], data["pairs_same"]
    return Similarity(cosine, float((different >= cosine).mean()), float((same >= cosine).mean()))
