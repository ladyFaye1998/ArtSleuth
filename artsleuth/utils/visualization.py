"""Figures for one analysed picture."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from artsleuth.utils.io import load_image

if TYPE_CHECKING:
    from pathlib import Path

    from artsleuth.core.pipeline import AnalysisResult

BACKGROUND, INK = "#f7f5f2", "#1A2E48"
STYLE_COLOUR, ARTIST_COLOUR = "#b8912b", "#b5566b"


def render_analysis_summary(result: AnalysisResult, path: str | Path, *, dpi: int = 200) -> None:
    """Save the picture, its regions, and the style and artist probabilities."""
    # A figure of its own avoids changing the plotting backend of the caller.
    from matplotlib.figure import Figure

    picture = np.asarray(load_image(result.image_path))
    figure = Figure(figsize=(16, 9), facecolor=BACKGROUND, layout="constrained")
    axes = figure.subplots(2, 2, width_ratios=[1, 1])
    axes[0, 0].imshow(picture)
    axes[0, 0].set_title("Picture", color=INK)
    axes[1, 0].imshow(picture)
    regions = np.ma.masked_less(result.regions.region_map, 0)
    axes[1, 0].imshow(regions, cmap="tab10", alpha=0.45, vmin=0, vmax=9, interpolation="nearest")
    axes[1, 0].set_title("Regions that look alike (content, not painters)", color=INK)
    for axis in axes[:, 0]:
        axis.axis("off")
    _bars(axes[0, 1], "Style probability", result.style.style.top_k, STYLE_COLOUR)
    _bars(
        axes[1, 1],
        f"Similarity ranking among {result.attribution.n_known_artists} known artists",
        [(c.artist, c.probability) for c in result.attribution.candidates],
        ARTIST_COLOUR,
    )
    if result.screening is not None:
        figure.supxlabel(result.screening.note, color=INK, fontsize=11, wrap=True)
    figure.savefig(str(path), dpi=dpi, facecolor=BACKGROUND)


def _bars(axis: Any, title: str, items: list[tuple[str, float]], colour: str) -> None:
    labels = [label for label, _ in items][::-1]
    values = [value for _, value in items][::-1]
    axis.barh(labels, values, color=colour)
    for row, value in enumerate(values):
        axis.text(value + 0.01, row, f"{value:.0%}", va="center", color=INK)
    axis.set(xlim=(0, 1.1), facecolor=BACKGROUND, xticks=[])
    axis.set_title(title, color=INK)
    axis.tick_params(colors=INK, length=0)
    for side in axis.spines.values():
        side.set_visible(False)
