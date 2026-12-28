"""Small stand-ins so the tests run without downloading any model."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from artsleuth.core.features import Embedding
from artsleuth.models import heads

DIM = 8


class ColourEmbedder:
    """Embeds a picture by its average colour and contrast, and counts calls."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, image: Image.Image) -> Embedding:
        self.calls += 1
        pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
        flat = pixels.reshape(-1, 3)
        detail = np.abs(np.diff(pixels, axis=1)).mean()
        vector = np.r_[flat.mean(0), flat.std(0), detail * 5, 0.5].astype(np.float32)
        return Embedding(clip=vector, dino=vector[::-1].copy())


@pytest.fixture
def embedder() -> ColourEmbedder:
    return ColourEmbedder()


@pytest.fixture
def rng() -> np.random.RandomState:
    return np.random.RandomState(0)


@pytest.fixture
def small_heads(tmp_path, monkeypatch):
    """Two-class classifiers: class 0 likes red, class 1 likes blue."""
    weight = np.zeros((2, 2 * DIM), dtype=np.float32)
    weight[0, 0], weight[1, 2] = 20, 20
    data = {"pairs_same": np.linspace(0.5, 1, 11), "pairs_different": np.linspace(0, 1, 11)}
    for task, labels in {
        "style": ["Baroque", "Cubism"],
        "genre": ["Portrait", "Landscape"],
        "artist": ["Red Painter", "Blue Painter"],
    }.items():
        data |= {
            f"{task}_labels": np.array(labels),
            f"{task}_weight": weight,
            f"{task}_bias": np.zeros(2),
            f"{task}_temperature": np.float32(1),
        }
    path = tmp_path / "classifiers.npz"
    np.savez(path, **data)
    monkeypatch.setattr(heads, "CLASSIFIERS_FILE", path)
    heads.load_heads.cache_clear()
    yield heads.load_heads()
    heads.load_heads.cache_clear()


def fitting_picture(rng, embedder, library, artist, colour) -> Image.Image:
    """A picture that fits the references. About 1 in 20 genuine ones does not."""
    for _ in range(20):
        picture = noisy_picture(rng, colour)
        p = library.screen(embedder(picture), artist).p_value
        if p is not None and p > 0.2:
            return picture
    raise AssertionError("Genuine pictures should usually fit their references.")


def noisy_picture(rng: np.random.RandomState, colour, size=(300, 240)) -> Image.Image:
    """A blotchy picture around one colour."""
    small = rng.normal(colour, 25, (12, 15, 3)).clip(0, 255).astype(np.uint8)
    return Image.fromarray(small).resize(size, Image.Resampling.BICUBIC)
