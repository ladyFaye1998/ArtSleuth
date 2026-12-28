"""The ArtSleuth web demo."""

from __future__ import annotations

import json
import logging
import tempfile

# Gradio reads the type hints of the handlers, so these are normal imports.
from collections.abc import Callable
from functools import lru_cache, wraps
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
from PIL import Image

from artsleuth.config import AnalysisConfig
from artsleuth.core.brushstroke import BrushstrokeAnalyzer
from artsleuth.core.explainability import explain
from artsleuth.core.features import ImageEmbedder
from artsleuth.core.pipeline import run_pipeline
from artsleuth.core.regions import map_regions
from artsleuth.core.screening import ReferenceLibrary
from artsleuth.core.similarity import compare_embeddings
from artsleuth.core.style import classify_embedding
from artsleuth.web import components as ui
from artsleuth.web.theme import CUSTOM_CSS, FOOTER_HTML, HEADER_HTML, artsleuth_theme

logger = logging.getLogger(__name__)
CONFIG = AnalysisConfig()
RESULTS_FILE = Path(__file__).parents[1] / "benchmarks" / "results.json"


@lru_cache(maxsize=1)
def _library() -> ReferenceLibrary:
    return ReferenceLibrary.shipped()


def _friendly(function: Callable[..., Any]) -> Callable[..., Any]:
    """Show failures as a message in the page and keep the details in the log."""

    @wraps(function)
    def wrapper(*args: Any) -> Any:
        try:
            return function(*args)
        except gr.Error:
            raise
        except Exception as exc:
            logger.exception("%s failed", function.__name__)
            raise gr.Error(f"The analysis failed: {exc}") from exc

    return wrapper


def _need(image: Image.Image | None) -> Image.Image:
    if image is None:
        raise gr.Error("Upload a picture first.")
    return image


@_friendly
def analyse_picture(image: Image.Image | None, artist: str | None) -> tuple[str, str, str]:
    """Style, similar artists and the optional reference check."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "picture.png"
        _need(image).convert("RGB").save(path)
        result = run_pipeline(
            path, config=CONFIG, reference_artist=artist or None, library=_library()
        )
    screening = (
        ui.format_screening_report(result.screening)
        if result.screening
        else '<div class="as-callout as-callout--info">Not screened. '
        "Choose an artist to compare the picture with.</div>"
    )
    return (
        ui.format_style_report(result.style),
        ui.format_attribution_report(result.attribution),
        screening,
    )


@_friendly
def explain_picture(image: Image.Image | None, task: str) -> tuple[np.ndarray, str]:
    """Map what the style, genre or artist answer depends on."""
    result = explain(_need(image), ImageEmbedder(CONFIG), task=task.lower(), grid=5)
    return result.composite, (
        f"Bright areas support **{result.label}** ({result.probability:.0%}). Covering the most "
        f"important square lowers that by {result.largest_drop * 100:.0f} points."
    )


@_friendly
def compare_pictures(a: Image.Image | None, b: Image.Image | None) -> tuple[str, str]:
    """Similarity of two pictures."""
    embed = ImageEmbedder(CONFIG)
    x, y = embed(_need(a)), embed(_need(b))
    return ui.format_similarity(compare_embeddings(x, y)), ui.format_comparison(
        classify_embedding(x), classify_embedding(y)
    )


@_friendly
def map_picture(image: Image.Image | None, max_regions: float) -> tuple[str, np.ndarray]:
    """Group the parts of a picture that look alike."""
    picture = _need(image).convert("RGB")
    strokes = BrushstrokeAnalyzer(CONFIG).analyze(picture)
    report = map_regions(
        strokes.embeddings, strokes.bboxes, picture.size, max_regions=int(max_regions)
    )
    return ui.format_region_report(report), ui.draw_regions(np.asarray(picture), report.region_map)


def create_app() -> gr.Blocks:
    """Build the demo."""
    results = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    with gr.Blocks(theme=artsleuth_theme(), css=CUSTOM_CSS, title="ArtSleuth") as app:
        gr.HTML(HEADER_HTML)
        with gr.Tab("Analyse"), gr.Row():
            with gr.Column(scale=1):
                picture = gr.Image(type="pil", label="Picture")
                artist = gr.Dropdown(
                    _library().artists,
                    value=None,
                    label="Compare with an artist's known works (optional)",
                )
                run = gr.Button("Analyse", variant="primary")
                task = gr.Radio(["Style", "Genre", "Artist"], value="Style", label="Explain")
                why = gr.Button("Show what the answer depends on (slow)")
            with gr.Column(scale=2):
                style, artists, screening = gr.HTML(), gr.HTML(), gr.HTML()
                heatmap = gr.Image(label="What the answer depends on")
                reason = gr.Markdown()
            run.click(analyse_picture, [picture, artist], [style, artists, screening])
            why.click(explain_picture, [picture, task], [heatmap, reason])
        with gr.Tab("Compare"):
            with gr.Row():
                first = gr.Image(type="pil", label="Picture A")
                second = gr.Image(type="pil", label="Picture B")
            both = gr.Button("Compare", variant="primary")
            similarity, labels = gr.HTML(), gr.HTML()
            both.click(compare_pictures, [first, second], [similarity, labels])
        with gr.Tab("Regions"), gr.Row():
            with gr.Column(scale=1):
                region_picture = gr.Image(type="pil", label="Picture")
                limit = gr.Slider(2, 12, value=6, step=1, label="Most regions to look for")
                draw = gr.Button("Map regions", variant="primary")
            with gr.Column(scale=2):
                region_report = gr.HTML()
                region_image = gr.Image(label="Regions")
            draw.click(map_picture, [region_picture, limit], [region_report, region_image])
        with gr.Tab("How accurate is it?"):
            gr.HTML(ui.format_benchmark(results))
            gr.Markdown(_accuracy_text(results))
        gr.HTML(FOOTER_HTML)
    return app


def _accuracy_text(results: dict[str, Any]) -> str:
    screen, regions = results["screening"], results["regions"]
    outside = results["painters_outside_the_list"]["not_in_list"]
    return f"""
*Class average* gives every label the same weight, so common labels cannot hide weak ones.
Works by unknown artists are left out of the artist figures.

**Comparing with an artist's known works.** Genuine works by the artist are wrongly called
unusual {screen["false_alarms_pooled"]:.0%} of the time. Works by other artists in the same style
are called unusual {screen["same_style_flagged"]["mean"]:.0%} of the time. The rest are
missed, so "does not stand out" is weak evidence.

**Painters who are not in the list.** {outside["fits_named_artist"]:.0%} of their pictures do
not stand out from the works of the artist the classifier names.

**Regions.** {regions["split_into_several_regions"]:.0%} of pictures by a single painter are
split into several regions, so regions say nothing about the number of painters.

**Forgeries.** No real forgery has been tested.
"""


if __name__ == "__main__":
    create_app().launch(show_error=True)
