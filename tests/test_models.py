"""Backbone inputs, fusion and the files that ship with the package."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import artsleuth
from artsleuth.config import AnalysisConfig, BackboneSize, BackboneType
from artsleuth.core.features import join
from artsleuth.models.fusion import CrossAttentionFusion
from artsleuth.preprocessing.transforms import (
    correct_varnish,
    normalise_canvas_texture,
    prepare_for_backbone,
    suppress_craquelure,
)

RESULTS = Path(artsleuth.__file__).parent / "benchmarks" / "results.json"


@pytest.mark.parametrize(
    ("kind", "size", "side"),
    [
        (BackboneType.CLIP, BackboneSize.BASE, 224),
        (BackboneType.CLIP, BackboneSize.LARGE, 336),
        (BackboneType.DINO_V2, BackboneSize.BASE, 518),
    ],
)
def test_input_size(kind, size, side) -> None:
    tensor = prepare_for_backbone(Image.new("RGB", (640, 300)), kind, size=size)
    assert tensor.shape == (3, side, side)


def test_each_backbone_gets_its_own_colour_statistics() -> None:
    white = Image.new("RGB", (300, 300), "white")
    clip = prepare_for_backbone(white, BackboneType.CLIP)[:, 0, 0]
    dino = prepare_for_backbone(white, BackboneType.DINO_V2)[:, 0, 0]
    assert clip.tolist() == pytest.approx([1.9303, 2.0749, 2.1459], abs=1e-3)
    assert dino.tolist() == pytest.approx([2.2489, 2.4286, 2.6400], abs=1e-3)


@pytest.mark.parametrize("fix", [correct_varnish, suppress_craquelure, normalise_canvas_texture])
def test_filters_keep_size_and_mode(fix, rng) -> None:
    picture = Image.fromarray(rng.randint(0, 255, (90, 120, 3), dtype=np.uint8))
    result = fix(picture)
    assert result.size == picture.size and result.mode == "RGB"


def test_clip_changes_the_attention() -> None:
    torch.manual_seed(0)
    fusion = CrossAttentionFusion(32, 16, num_heads=4).eval()
    patches, a, b = torch.randn(2, 9, 32), torch.randn(2, 16), torch.randn(2, 16)
    _, first = fusion.attention(a[:, None], patches, patches)
    _, second = fusion.attention(b[:, None], patches, patches)
    assert fusion(patches, a).shape == (2, 16)
    assert not torch.allclose(first, second)


def test_fusion_refuses_a_single_token() -> None:
    fusion = CrossAttentionFusion(32, 16, num_heads=4)
    with pytest.raises(ValueError, match="patches"):
        fusion(torch.randn(2, 32), torch.randn(2, 16))


def test_both_vectors_count_equally() -> None:
    joint = join(np.full((1, 4), 100.0), np.full((1, 4), 0.01))
    assert np.linalg.norm(joint[0, :4]) == pytest.approx(np.linalg.norm(joint[0, 4:]))


def test_unknown_settings_are_rejected() -> None:
    with pytest.raises(ValueError):
        AnalysisConfig(enable_workshop=True)


def test_shipped_files_agree_with_the_published_results() -> None:
    from artsleuth.core.screening import ReferenceLibrary
    from artsleuth.core.style import STYLE_DATES
    from artsleuth.models.heads import load_heads

    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    shipped = load_heads()
    for task, head in shipped.items():
        assert len(head.labels) == results["classification"][task]["classes"]
        assert head.weight.shape == (len(head.labels), 1536)
        assert not any("unknown" in label.lower() for label in head.labels)
    assert set(shipped["style"].labels) == set(STYLE_DATES)
    library = ReferenceLibrary.shipped()
    assert len(library.artists) == results["screening"]["artists"]
    assert set(library.artists) <= set(shipped["artist"].labels)


@pytest.mark.parametrize(
    ("typed", "found"),
    [
        ("van Gogh", "Vincent van Gogh"),
        ("sorolla", "Joaquín Sorolla"),
        ("Toulouse-Lautrec", "Henri de Toulouse-Lautrec"),
        ("Pierre Auguste Renoir", "Pierre-Auguste Renoir"),
        ("Vermeer", None),
        ("Raphael", "Raphael"),
        ("", None),
    ],
)
def test_artists_are_found_by_the_name_people_type(typed: str, found: str | None) -> None:
    from artsleuth.core.screening import ReferenceLibrary

    assert ReferenceLibrary.shipped().find(typed) == found


def test_a_typical_result_says_how_often_other_artists_pass_too(rng) -> None:
    from types import SimpleNamespace

    from artsleuth.core.screening import ReferenceLibrary, ScreeningStatus

    library = ReferenceLibrary.shipped()
    average = SimpleNamespace(joint=library._mean)
    report = library.screen(average, "van Gogh")
    assert report.status is ScreeningStatus.TYPICAL
    assert "58% of works by other artists did not stand out either" in report.note


def test_version_is_the_same_everywhere() -> None:
    root = Path(artsleuth.__file__).parents[1]
    if not (root / "pyproject.toml").exists():
        pytest.skip("not a source checkout")
    version = artsleuth.__version__
    assert f'version = "{version}"' in (root / "pyproject.toml").read_text(encoding="utf-8")
    assert f"version: {version}" in (root / "CITATION.cff").read_text(encoding="utf-8")
