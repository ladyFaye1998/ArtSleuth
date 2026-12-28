"""Grouping parts of a painting that look alike.

This is a map of visual similarity. It is **not** a detector of different
painters. Earlier versions called these groups "hands" and reported workshop
production; tested on paintings by a single artist, that verdict was almost
always wrong, because sky, faces and drapery look different from each other no
matter who painted them. See ``docs/methodology.md`` for the measurement.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Region:
    """One group of similar patches."""

    region_id: int
    patch_count: int
    share: float
    mean_coherence: float | None = None
    mean_energy: float | None = None


@dataclass(frozen=True)
class RegionReport:
    """Groups of visually similar patches in one image.

    Attributes
    ----------
    regions:
        The groups, largest first.
    patch_labels:
        Group number of every patch.
    region_map:
        Group number of every pixel, or -1 where no patch lies.
    separation:
        Silhouette score from -1 to 1. Values near 0 mean the groups blend
        into each other.
    """

    regions: list[Region]
    patch_labels: np.ndarray
    region_map: np.ndarray
    separation: float


def map_regions(
    embeddings: np.ndarray,
    bboxes: list[tuple[int, int, int, int]],
    image_size: tuple[int, int],
    *,
    max_regions: int = 6,
    min_separation: float = 0.05,
    coherences: np.ndarray | None = None,
    energies: np.ndarray | None = None,
    random_state: int = 42,
) -> RegionReport:
    """Group patches by visual similarity.

    The number of groups is the one with the best silhouette score. If no
    grouping separates the patches by at least ``min_separation``, the whole
    image is one region.
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    from artsleuth.core.features import unit

    count = len(embeddings)
    if count == 0 or count != len(bboxes):
        raise ValueError("Give at least one patch, and one box per patch.")
    vectors = unit(embeddings)
    labels, separation = np.zeros(count, dtype=np.int64), 0.0
    for k in range(2, min(max_regions, count - 1) + 1):
        candidate = KMeans(n_clusters=k, n_init=5, random_state=random_state).fit_predict(vectors)
        if len(set(candidate.tolist())) < 2:
            break
        score = float(silhouette_score(vectors, candidate))
        if score > max(separation, min_separation):
            labels, separation = candidate, score

    order = np.argsort(-np.bincount(labels), kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    labels = rank[labels].astype(np.int32)

    regions = []
    for region_id in range(len(order)):
        mask = labels == region_id
        regions.append(
            Region(
                region_id=region_id,
                patch_count=int(mask.sum()),
                share=float(mask.mean()),
                mean_coherence=None if coherences is None else float(coherences[mask].mean()),
                mean_energy=None if energies is None else float(energies[mask].mean()),
            )
        )
    return RegionReport(
        regions=regions,
        patch_labels=labels,
        region_map=_paint(labels, bboxes, image_size, len(order)),
        separation=separation,
    )


def _paint(
    labels: np.ndarray,
    bboxes: list[tuple[int, int, int, int]],
    image_size: tuple[int, int],
    n_regions: int,
) -> np.ndarray:
    """Give every pixel the group that most of its patches belong to."""
    width, height = image_size
    votes = np.zeros((n_regions, height, width), dtype=np.uint16)
    for label, (x, y, w, h) in zip(labels, bboxes, strict=True):
        votes[label, y : y + h, x : x + w] += 1
    return np.where(votes.any(axis=0), votes.argmax(axis=0), -1).astype(np.int32)
