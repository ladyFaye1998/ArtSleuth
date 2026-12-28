"""The reference screen must never look like a clean bill of health by default."""

from __future__ import annotations

import numpy as np
import pytest

from artsleuth.core.adversarial import EDITS, ForgerySimulator, check_robustness
from artsleuth.core.features import Embedding
from artsleuth.core.screening import (
    ReferenceLibrary,
    ReferenceSet,
    ScreeningStatus,
    references_from_folder,
)

from .conftest import fitting_picture, noisy_picture


def random_embedding(rng, centre=0.0) -> Embedding:
    return Embedding(rng.normal(centre, 1, 8), rng.normal(centre, 1, 8))


def test_unknown_artist_is_not_screened(rng) -> None:
    report = ReferenceLibrary().screen(random_embedding(rng), "Vermeer")
    assert report.status is ScreeningStatus.NOT_SCREENED
    assert report.p_value is None
    assert report.note.startswith("Not screened")


def test_too_few_references_is_not_screened(rng) -> None:
    library = ReferenceLibrary()
    library.add("A", [random_embedding(rng) for _ in range(10)])
    report = library.screen(random_embedding(rng), "A")
    assert report.status is ScreeningStatus.NOT_SCREENED
    assert "at least 19" in report.note


@pytest.mark.parametrize("n_references", [30, 200])
def test_genuine_works_are_flagged_at_about_the_promised_rate(rng, n_references) -> None:
    flagged = []
    for _ in range(20):
        model = ReferenceSet(rng.normal(size=(n_references, 64)))
        flagged.append((model.p_values(rng.normal(size=(100, 64))) <= 0.05).mean())
    assert 0.01 < np.mean(flagged) < 0.10


def test_very_different_works_are_flagged(rng) -> None:
    model = ReferenceSet(rng.normal(size=(60, 64)))
    assert (model.p_values(rng.normal(6, 1, (50, 64))) <= 0.05).all()


def test_mismatched_features_raise_instead_of_being_cut(rng) -> None:
    with pytest.raises(ValueError, match="features"):
        ReferenceSet(rng.normal(size=(30, 16))).p_values(rng.normal(size=(1, 8)))


def test_names_ignore_case_and_accents(rng) -> None:
    library = ReferenceLibrary()
    library.add("Paul Cézanne", [random_embedding(rng) for _ in range(20)])
    assert library.find("paul cezanne") == "Paul Cézanne"
    assert library.find("Cezanne") == "Paul Cézanne"
    assert library.find("") is None


def test_partial_name_must_be_unambiguous(rng) -> None:
    library = ReferenceLibrary()
    for name in ("Orazio Gentileschi", "Artemisia Gentileschi"):
        library.add(name, [random_embedding(rng) for _ in range(20)])
    assert library.find("Gentileschi") is None


def test_robustness_embeds_every_edited_picture(rng, embedder) -> None:
    library = ReferenceLibrary()
    library.add("A", [embedder(noisy_picture(rng, (120, 90, 80))) for _ in range(40)])
    picture = fitting_picture(rng, embedder, library, "A", (120, 90, 80))
    embedder.calls = 0
    report = check_robustness(picture, "A", embed=embedder, library=library)
    assert embedder.calls == 1 + 3 * len(EDITS)
    assert not report.original_flagged
    assert len({r.p_value for r in report.results} | {report.original_p_value}) > 1
    assert report.newly_flagged is not None and report.newly_flagged > 0


def test_robustness_refuses_without_references(rng, embedder) -> None:
    with pytest.raises(ValueError, match="Not screened"):
        check_robustness(
            noisy_picture(rng, (9, 9, 9)), "A", embed=embedder, library=ReferenceLibrary()
        )


@pytest.mark.parametrize("edit", EDITS)
def test_edits_change_the_picture_and_keep_its_size(rng, edit) -> None:
    picture = noisy_picture(rng, (120, 90, 80))
    edited = ForgerySimulator().apply(edit, picture, 0.5)
    assert edited.size == picture.size
    assert np.abs(np.asarray(edited, float) - np.asarray(picture, float)).mean() > 0.5


def test_unknown_edit_raises(rng) -> None:
    with pytest.raises(ValueError, match="Unknown edit"):
        ForgerySimulator().apply("nope", noisy_picture(rng, (9, 9, 9)))


def test_references_from_folder(rng, embedder, tmp_path) -> None:
    for i in range(3):
        noisy_picture(rng, (50, 60, 70)).save(tmp_path / f"{i}.png")
    (tmp_path / "notes.txt").write_text("not a picture")
    assert len(references_from_folder(tmp_path, embedder)) == 3
