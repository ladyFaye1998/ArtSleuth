"""Estimating a date from an artist's dated works.

There is no built-in dating model. You supply dated works by the artist, and
the width of the answer comes from how badly the model dates those same works
when each is left out in turn.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from artsleuth.core.features import Embedding

MIN_WORKS = 10


@dataclass(frozen=True)
class DateEstimate:
    """An estimated year with its uncertainty.

    Attributes
    ----------
    year:
        Estimated year.
    interval:
        Years that should contain the true date in ``coverage`` of cases.
    coverage:
        Intended share of cases, for example 0.8.
    typical_error:
        Mean error in years on the reference works.
    baseline_error:
        Mean error of always answering the average reference year. If
        ``typical_error`` is not clearly smaller, the estimate is worthless.
    """

    year: float
    interval: tuple[float, float]
    coverage: float
    typical_error: float
    baseline_error: float

    @property
    def is_informative(self) -> bool:
        """Whether the model beats guessing the average year by 10% or more."""
        return self.typical_error < 0.9 * self.baseline_error


class DateModel:
    """Ridge regression from picture to year, checked by leaving works out."""

    def __init__(self, embeddings: Sequence[Embedding], years: Sequence[float]) -> None:
        if len(embeddings) != len(years):
            raise ValueError("Give one year per work.")
        if len(years) < MIN_WORKS:
            raise ValueError(f"At least {MIN_WORKS} dated works are needed, got {len(years)}.")
        x = np.stack([e.joint for e in embeddings]).astype(np.float64)
        y = np.asarray(years, dtype=np.float64)
        self._x, self._year_mean = x, float(y.mean())
        self._x_mean = x.mean(axis=0)
        gram = (x - self._x_mean) @ (x - self._x_mean).T
        scale = np.trace(gram) / len(y)
        fits = [self._fit(gram, y - self._year_mean, scale * s) for s in np.logspace(-3, 2, 16)]
        self._alpha, residuals = min(fits, key=lambda fit: float(np.mean(fit[1] ** 2)))
        self._residuals = np.sort(np.abs(residuals))
        n = len(y)
        self._baseline = float(np.mean(np.abs(y - (y.sum() - y) / (n - 1))))

    @staticmethod
    def _fit(gram: np.ndarray, y: np.ndarray, penalty: float) -> tuple[np.ndarray, np.ndarray]:
        """Return dual weights and leave-one-out errors."""
        n = len(y)
        inverse = np.linalg.inv(gram + penalty * np.eye(n))
        hat = gram @ inverse + 1.0 / n
        return inverse @ y, (y - gram @ inverse @ y) / (1 - np.diag(hat))

    def predict(self, embedding: Embedding, coverage: float = 0.8) -> DateEstimate:
        """Estimate the year of one picture."""
        if not 0 < coverage < 1:
            raise ValueError("coverage must be between 0 and 1.")
        centred = embedding.joint.astype(np.float64) - self._x_mean
        year = self._year_mean + float((self._x - self._x_mean) @ centred @ self._alpha)
        n = len(self._residuals)
        rank = min(n, int(np.ceil(coverage * (n + 1))))
        half = float(self._residuals[rank - 1])
        return DateEstimate(
            year=year,
            interval=(year - half, year + half),
            coverage=coverage,
            typical_error=float(self._residuals.mean()),
            baseline_error=self._baseline,
        )
