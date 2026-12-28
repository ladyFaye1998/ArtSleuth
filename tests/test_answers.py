"""Style, artist, similarity, explanation, dating and summary text."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from artsleuth import AnalysisConfig, analyze
from artsleuth.core import pipeline
from artsleuth.core.attribution import attribute_embedding
from artsleuth.core.brushstroke import BrushstrokeAnalyzer
from artsleuth.core.explainability import explain
from artsleuth.core.features import Embedding
from artsleuth.core.screening import ReferenceLibrary
from artsleuth.core.similarity import compare_embeddings
from artsleuth.core.style import classify_embedding
from artsleuth.core.temporal import DateModel

from .conftest import fitting_picture, noisy_picture

RED, BLUE = (200, 40, 40), (40, 40, 200)


def test_probabilities_are_valid_and_follow_the_picture(small_heads, embedder, rng) -> None:
    red = classify_embedding(embedder(noisy_picture(rng, RED)))
    blue = classify_embedding(embedder(noisy_picture(rng, BLUE)))
    assert red.style.label == "Baroque" and blue.style.label == "Cubism"
    assert sum(p for _, p in red.style.top_k) == pytest.approx(1)
    assert red.style_dates == (1590, 1750)


def test_wrong_feature_length_is_an_error(small_heads) -> None:
    with pytest.raises(ValueError, match="base"):
        small_heads["style"].probabilities(np.zeros(5))


def test_painter_outside_the_list_is_reported(small_heads, embedder, rng) -> None:
    library = ReferenceLibrary()
    library.add("Red Painter", [embedder(noisy_picture(rng, RED)) for _ in range(40)])
    own = attribute_embedding(
        embedder(fitting_picture(rng, embedder, library, "Red Painter", RED)), library
    )
    odd = attribute_embedding(embedder(Image.new("RGB", (300, 240), (255, 200, 0))), library)
    assert own.best.artist == odd.best.artist == "Red Painter"
    assert own.fits_known_artist
    assert not odd.fits_known_artist
    assert own.candidates[1].p_value is None


def test_similarity_is_put_in_context(small_heads, embedder, rng) -> None:
    vector = embedder(noisy_picture(rng, RED))
    same = compare_embeddings(vector, vector)
    assert same.cosine == pytest.approx(1, abs=1e-5)
    assert "does not show who painted" in same.note


def test_explanation_finds_the_part_that_matters(small_heads, embedder) -> None:
    pixels = np.full((240, 240, 3), 90, dtype=np.uint8)
    pixels[160:, 160:] = (255, 0, 0)
    result = explain(Image.fromarray(pixels), embedder, task="style", label="Baroque", grid=3)
    assert result.heatmap.shape == (240, 240)
    assert result.heatmap.max() == pytest.approx(1)
    row, col = np.unravel_index(result.heatmap.argmax(), result.heatmap.shape)
    assert row > 160 and col > 160
    assert len(np.unique(result.heatmap)) > 50
    other = explain(Image.fromarray(pixels), embedder, task="style", label="Cubism", grid=3)
    assert not np.allclose(other.heatmap, result.heatmap)


def dated(rng, n: int, noise: float, scale: float = 1.0) -> tuple[list[Embedding], np.ndarray]:
    years = rng.uniform(1610, 1650, n)
    axis = rng.normal(size=16)
    x = 5 + np.outer((years - 1630) / 20, axis) + rng.normal(0, noise, (n, 16))
    return [Embedding(v[:8] * scale, v[8:] * scale) for v in x], years


def test_dating_covers_the_truth_and_ignores_the_scale_of_the_features(rng) -> None:
    works, years = dated(rng, 120, 0.4)
    model = DateModel(works[:60], years[:60])
    answers = [model.predict(w) for w in works[60:]]
    inside = [a.interval[0] <= y <= a.interval[1] for a, y in zip(answers, years[60:], strict=True)]
    assert 0.65 < np.mean(inside) <= 0.97
    assert answers[0].is_informative

    scaled = [Embedding(w.clip * 100, w.dino * 100) for w in works]
    again = DateModel(scaled[:60], years[:60]).predict(scaled[60])
    assert again.year == pytest.approx(answers[0].year, abs=0.1)
    assert again.interval == pytest.approx(answers[0].interval, abs=0.2)


def test_dating_admits_when_it_knows_nothing(rng) -> None:
    works, years = dated(rng, 60, 0.4)
    assert not DateModel(works, rng.permutation(years)).predict(works[0]).is_informative
    with pytest.raises(ValueError, match="At least"):
        DateModel(works[:5], years[:5])


@pytest.fixture
def offline(monkeypatch, small_heads, embedder):
    monkeypatch.setattr(pipeline, "ImageEmbedder", lambda config: embedder)
    monkeypatch.setattr(
        BrushstrokeAnalyzer,
        "_embed",
        lambda self, patches: np.stack([embedder(p.image).joint for p in patches]),
    )


def test_summary_makes_no_verdict(offline, rng, embedder, tmp_path) -> None:
    path = tmp_path / "picture.png"
    noisy_picture(rng, RED).save(path)
    library = ReferenceLibrary()
    config = AnalysisConfig(device="cpu")
    text = analyze(path, reference_artist="Vermeer", config=config, library=library).summary()
    assert "Not screened" in text
    for claim in ("LOW RISK", "hands", "Workshop", "forgery", "genuine", "authentic"):
        assert claim.lower() not in text.lower()

    library.add("Red Painter", [embedder(noisy_picture(rng, RED)) for _ in range(40)])
    fitting_picture(rng, embedder, library, "Red Painter", RED).save(path)
    text = analyze(path, reference_artist="Red Painter", config=config, library=library).summary()
    assert "does not stand out from Red Painter's reference works" in text
    assert "does not show who painted it" in text
