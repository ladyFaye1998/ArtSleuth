"""Checking whether a picture stands out from an artist's known works.

The screen answers one question: *of this artist's reference works, how many
look at least as unusual as this picture?* A small share means the picture is
unlike the references. It does not mean the picture is a forgery. A late work,
an unusual subject or a poor photograph will also look unusual, and a good
imitation can look normal.

Without references there is no answer, and the report says so.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from artsleuth.core.features import unit
from artsleuth.models import heads

if TYPE_CHECKING:
    from artsleuth.core.features import Embedding

NEIGHBOURS = 5
MEASURED = Path(__file__).parents[1] / "benchmarks" / "screening_by_artist.csv"


class ScreeningStatus(str, Enum):
    """Whether a screening result exists."""

    NOT_SCREENED = "not_screened"
    TYPICAL = "typical"
    UNUSUAL = "unusual"


@dataclass(frozen=True)
class ScreeningReport:
    """Result of comparing a picture with one artist's references.

    Attributes
    ----------
    artist:
        The artist asked for.
    status:
        ``not_screened``, ``typical`` or ``unusual``.
    p_value:
        Share of reference works at least as unusual as this picture, or
        ``None`` if it was not screened.
    n_references:
        Number of reference works used.
    note:
        The result in one or two plain sentences.
    """

    artist: str
    status: ScreeningStatus
    p_value: float | None
    n_references: int
    note: str


class ReferenceSet:
    """Reference works of one artist, with each one's distance to the others."""

    def __init__(self, vectors: np.ndarray) -> None:
        self.vectors = np.asarray(vectors, dtype=np.float32)
        if self.vectors.ndim != 2 or len(self.vectors) < 2:
            raise ValueError("Give at least two reference vectors, one per row.")
        gaps = _distances(self.vectors, self.vectors)
        np.fill_diagonal(gaps, np.inf)
        self._own = _nearest_mean(gaps)

    def __len__(self) -> int:
        return len(self.vectors)

    def distance(self, vectors: np.ndarray) -> np.ndarray:
        """Mean distance from each vector to its nearest references."""
        vectors = np.atleast_2d(vectors)
        if vectors.shape[1] != self.vectors.shape[1]:
            raise ValueError(
                f"References have {self.vectors.shape[1]} features, the picture has "
                f"{vectors.shape[1]}. Build both with the same backbone size."
            )
        return _nearest_mean(_distances(vectors, self.vectors))

    def p_values(self, vectors: np.ndarray) -> np.ndarray:
        """Share of references at least as far from the rest as each vector."""
        distance = self.distance(vectors)
        at_least = (self._own[None, :] >= distance[:, None]).sum(axis=1)
        return (1 + at_least) / (len(self) + 1)


class ReferenceLibrary:
    """References for many artists, looked up by name."""

    def __init__(self) -> None:
        self._sets: dict[str, ReferenceSet] = {}
        self._mean: np.ndarray | None = None
        self._axes: np.ndarray | None = None
        # Measured share of works by other artists that do not stand out, per artist.
        self._missed: dict[str, float] = {}

    @classmethod
    def shipped(cls) -> ReferenceLibrary:
        """Load the library that comes with ArtSleuth."""
        library = cls()
        with np.load(heads.REFERENCES_FILE, allow_pickle=False) as data:
            library._mean = data["mean"].astype(np.float32)
            library._axes = data["axes"].astype(np.float32)
            vectors, owner = data["vectors"].astype(np.float32), data["owner"]
            for i, name in enumerate(data["artists"]):
                library._sets[str(name)] = ReferenceSet(vectors[owner == i])
        with MEASURED.open(encoding="utf-8", newline="") as rows:
            library._missed = {
                row["artist"]: 1 - float(row["others_flagged"]) for row in csv.DictReader(rows)
            }
        return library

    @property
    def artists(self) -> list[str]:
        """Names of the artists with references."""
        return sorted(self._sets)

    def add(self, artist: str, embeddings: Iterable[Embedding]) -> None:
        """Add an artist from embeddings of works known to be theirs."""
        joint = np.stack([e.joint for e in embeddings])
        self._sets[artist] = ReferenceSet(self._project(joint))
        self._missed.pop(artist, None)  # measured on the old references

    def find(self, artist: str) -> str | None:
        """Return the stored spelling of a name, ignoring case and accents."""
        wanted = _plain(artist)
        exact = [name for name in self._sets if _plain(name) == wanted]
        if exact:
            return exact[0]
        partial = [name for name in self._sets if wanted and f" {wanted} " in f" {_plain(name)} "]
        return partial[0] if len(partial) == 1 else None

    def screen(self, embedding: Embedding, artist: str, *, alpha: float = 0.05) -> ScreeningReport:
        """Compare a picture with an artist's references."""
        name = self.find(artist)
        if name is None:
            return _not_screened(artist, 0, f"There are no reference works for {artist!r}.")
        references = self._sets[name]
        count = len(references)
        if 1 / (count + 1) > alpha:
            needed = int(np.ceil(1 / alpha)) - 1
            return _not_screened(
                name, count, f"{name} has {count} reference works; at least {needed} are needed."
            )
        p = float(references.p_values(self._project(embedding.joint[None]))[0])
        unusual = p <= alpha
        note = (
            f"{p:.0%} of the {count} reference works by {name} "
            "look at least as unusual as this one."
        )
        if unusual:
            note += (
                " It stands out from them. That is a reason to look closer, not proof of forgery."
            )
        else:
            note += " It does not stand out. That does not show who painted it."
            if name in self._missed:
                note += (
                    f" In tests, {self._missed[name]:.0%} of works by other artists "
                    "did not stand out either."
                )
        status = ScreeningStatus.UNUSUAL if unusual else ScreeningStatus.TYPICAL
        return ScreeningReport(name, status, p, count, note)

    def _project(self, joint: np.ndarray) -> np.ndarray:
        if self._mean is None or self._axes is None:
            return unit(joint)
        if joint.shape[-1] != self._mean.shape[0]:
            raise ValueError("The shipped references only work with backbone_size='base'.")
        return (joint - self._mean) @ self._axes.T


def _not_screened(artist: str, count: int, reason: str) -> ScreeningReport:
    return ScreeningReport(
        artist, ScreeningStatus.NOT_SCREENED, None, count, f"Not screened. {reason}"
    )


def references_from_folder(folder: str | Path, embed: object) -> list[Embedding]:
    """Embed every image in a folder, for :meth:`ReferenceLibrary.add`."""
    from pathlib import Path

    from artsleuth.utils.io import SUPPORTED_EXTENSIONS, load_image

    files = [p for p in sorted(Path(folder).iterdir()) if p.suffix.lower() in SUPPORTED_EXTENSIONS]
    if not files:
        raise ValueError(f"No images found in {folder}.")
    return [embed(load_image(p)) for p in files]  # type: ignore[operator]


def _distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    squared = (a**2).sum(1)[:, None] + (b**2).sum(1)[None, :] - 2 * a @ b.T
    return np.sqrt(np.maximum(squared, 0))


def _nearest_mean(gaps: np.ndarray) -> np.ndarray:
    k = min(NEIGHBOURS, gaps.shape[1] - 1) or 1
    return np.partition(gaps, k - 1, axis=1)[:, :k].mean(axis=1)


def _plain(name: str) -> str:
    import unicodedata

    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return " ".join(text.lower().replace("-", " ").replace("_", " ").split())
