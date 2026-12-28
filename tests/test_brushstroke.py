"""Texture measurements, patches and regions."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from artsleuth.config import AnalysisConfig, PatchStrategy
from artsleuth.core.brushstroke import BrushstrokeAnalyzer, stroke_stats
from artsleuth.core.regions import map_regions
from artsleuth.preprocessing.patches import extract_patches


def stripes(angle_degrees: float, size: int = 128) -> np.ndarray:
    """Stripes running at an angle measured anticlockwise from horizontal."""
    rows, cols = np.mgrid[:size, :size]
    angle = np.deg2rad(angle_degrees)
    across = cols * np.sin(angle) + rows * np.cos(angle)
    return 0.5 + 0.5 * np.sin(across * 0.6)


@pytest.mark.parametrize("angle", [0, 30, 45, 90, 120, 160])
def test_orientation_follows_the_stripes(angle) -> None:
    stats = stroke_stats(stripes(angle))
    error = abs((np.rad2deg(stats.orientation) - angle + 90) % 180 - 90)
    assert error < 3
    assert stats.coherence > 0.95


def test_flat_and_random_patches_have_no_direction(rng) -> None:
    assert stroke_stats(np.full((64, 64), 0.5)).coherence == 0
    assert stroke_stats(rng.rand(128, 128)).coherence < 0.1


@pytest.mark.parametrize("strategy", list(PatchStrategy))
@pytest.mark.parametrize("size", [(300, 200), (60, 40), (500, 224), (4000, 3000)])
def test_every_picture_gives_patches_inside_its_borders(strategy, size) -> None:
    patches = extract_patches(Image.new("RGB", size), strategy=strategy)
    assert patches
    for patch in patches:
        x, y, w, h = patch.bbox
        assert patch.image.size == (224, 224)
        assert x >= 0 and y >= 0 and x + w <= size[0] + 1 and y + h <= size[1] + 1


def test_grid_reaches_the_far_edges_of_a_large_picture() -> None:
    boxes = [p.bbox for p in extract_patches(Image.new("RGB", (5000, 3000)), strategy="grid")]
    assert max(x + w for x, _, w, _ in boxes) >= 4999
    assert max(y + h for _, y, _, h in boxes) >= 2999


def test_energy_map_matches_a_picture_larger_than_the_limit(monkeypatch, rng) -> None:
    pixels = np.full((900, 1200), 128, dtype=np.uint8)
    pixels[:, 800:] = rng.randint(0, 255, (900, 400))
    monkeypatch.setattr(BrushstrokeAnalyzer, "_embed", lambda self, p: np.zeros((len(p), 4)))
    report = BrushstrokeAnalyzer(AnalysisConfig(max_resolution=600, device="cpu")).analyze(
        Image.fromarray(pixels).convert("RGB")
    )
    assert report.energy_map is not None and report.energy_map.shape == (900, 1200)
    assert report.energy_map[:, 1000:].mean() > 5 * report.energy_map[:, :300].mean()


def boxes(n: int) -> list[tuple[int, int, int, int]]:
    return [(i * 10, 0, 10, 10) for i in range(n)]


def test_uniform_patches_form_one_region(rng) -> None:
    for _ in range(10):
        report = map_regions(rng.normal(size=(30, 64)), boxes(30), (300, 10))
        assert len(report.regions) == 1


def test_clear_groups_are_found_and_drawn(rng) -> None:
    centres = rng.normal(size=(2, 64)) * 5
    vectors = np.r_[centres[[0] * 20], centres[[1] * 10]] + rng.normal(size=(30, 64))
    report = map_regions(vectors, boxes(30), (320, 10))
    assert [r.patch_count for r in report.regions] == [20, 10]
    assert (report.region_map[:, :200] == 0).all()
    assert (report.region_map[:, 200:300] == 1).all()
    assert (report.region_map[:, 300:] == -1).all()


def test_few_patches_do_not_crash(rng) -> None:
    for n in (1, 2, 3):
        assert map_regions(rng.normal(size=(n, 8)), boxes(n), (30, 10)).regions
    with pytest.raises(ValueError):
        map_regions(np.zeros((0, 8)), [], (30, 10))
