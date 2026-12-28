"""The ``artsleuth`` command."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import click
from rich.console import Console
from rich.table import Table

if TYPE_CHECKING:
    from artsleuth.config import AnalysisConfig
    from artsleuth.core.features import ImageEmbedder
    from artsleuth.core.screening import ReferenceLibrary

console = Console()

_IMAGE = click.Path(exists=True, dir_okay=False, path_type=Path)
_FOLDER = click.Path(exists=True, file_okay=False, path_type=Path)


def _device_option(command: Any) -> Any:
    return click.option("--device", "-d", help="cuda, mps or cpu. Detected if omitted.")(command)


def _references_option(command: Any) -> Any:
    return click.option(
        "--references",
        type=_FOLDER,
        help="Folder of works known to be by the artist. Replaces the shipped references.",
    )(command)


def _config(device: str | None) -> AnalysisConfig:
    from artsleuth.config import AnalysisConfig

    return AnalysisConfig(device=device)


def _library(artist: str | None, folder: Path | None, embed: ImageEmbedder) -> ReferenceLibrary:
    from artsleuth.core.screening import ReferenceLibrary, references_from_folder

    library = ReferenceLibrary.shipped()
    if folder is not None:
        if not artist:
            raise click.UsageError("--references needs --reference-artist.")
        library.add(artist, references_from_folder(folder, embed))
    return library


@click.group()
@click.version_option(package_name="artsleuth")
def cli() -> None:
    """Measure and compare photographs of paintings."""


@cli.command()
@click.argument("image", type=_IMAGE)
@click.option("--reference-artist", "-r", help="Compare with this artist's reference works.")
@_references_option
@click.option("--output", "-o", type=click.Path(path_type=Path), help="Save a summary figure.")
@_device_option
def analyze(
    image: Path,
    reference_artist: str | None,
    references: Path | None,
    output: Path | None,
    device: str | None,
) -> None:
    """Run every analysis on IMAGE."""
    from artsleuth.core.features import ImageEmbedder
    from artsleuth.core.pipeline import run_pipeline

    config = _config(device)
    with console.status("Analysing..."):
        library = _library(reference_artist, references, ImageEmbedder(config))
        result = run_pipeline(
            image, config=config, reference_artist=reference_artist, library=library
        )
    console.print(result.summary(), markup=False, highlight=False)
    if output:
        from artsleuth.utils.visualization import render_analysis_summary

        render_analysis_summary(result, output)
        console.print(f"Figure saved to {output}")


cli.add_command(analyze, name="analyse")


@cli.command()
@click.argument("image", type=_IMAGE)
@click.option("--top-k", "-k", default=5, show_default=True, help="Labels to list.")
@_device_option
def style(image: Path, top_k: int, device: str | None) -> None:
    """Name the style and genre of IMAGE."""
    from artsleuth.core.style import StyleClassifier
    from artsleuth.utils.io import load_image

    with console.status("Classifying..."):
        report = StyleClassifier(_config(device)).classify(load_image(image), top_k)
    for title, prediction in (("Style", report.style), ("Genre", report.genre)):
        table = Table(title=title)
        table.add_column("Label")
        table.add_column("Probability", justify="right")
        for label, probability in prediction.top_k:
            table.add_row(label, f"{probability:.1%}")
        console.print(table)


@cli.command()
@click.argument("image_a", type=_IMAGE)
@click.argument("image_b", type=_IMAGE)
@_device_option
def compare(image_a: Path, image_b: Path, device: str | None) -> None:
    """Measure how alike IMAGE_A and IMAGE_B are."""
    from artsleuth.core.features import ImageEmbedder
    from artsleuth.core.similarity import compare_embeddings
    from artsleuth.utils.io import load_image

    embed = ImageEmbedder(_config(device))
    with console.status("Comparing..."):
        result = compare_embeddings(embed(load_image(image_a)), embed(load_image(image_b)))
    console.print(f"Cosine similarity: {result.cosine:.3f}")
    console.print(result.note)


@cli.command()
@click.argument("image", type=_IMAGE)
@click.option("--reference-artist", "-r", required=True, help="Artist to compare with.")
@_references_option
@_device_option
def screen(image: Path, reference_artist: str, references: Path | None, device: str | None) -> None:
    """Check whether IMAGE stands out from an artist's reference works."""
    from artsleuth.core.features import ImageEmbedder
    from artsleuth.utils.io import load_image

    config = _config(device)
    embed = ImageEmbedder(config)
    with console.status("Screening..."):
        library = _library(reference_artist, references, embed)
        report = library.screen(
            embed(load_image(image)), reference_artist, alpha=config.screening_alpha
        )
    console.print(report.note)


@cli.command()
@click.argument("image", type=_IMAGE)
@click.option("--max-regions", default=6, show_default=True, type=click.IntRange(2, 12))
@_device_option
def regions(image: Path, max_regions: int, device: str | None) -> None:
    """Group the parts of IMAGE that look alike. This does not separate painters."""
    from artsleuth.core.brushstroke import BrushstrokeAnalyzer
    from artsleuth.core.regions import map_regions
    from artsleuth.utils.io import load_image

    picture = load_image(image)
    with console.status("Mapping..."):
        strokes = BrushstrokeAnalyzer(_config(device)).analyze(picture)
        report = map_regions(
            strokes.embeddings, strokes.bboxes, picture.size, max_regions=max_regions
        )
    table = Table(title="Regions that look alike")
    table.add_column("Region")
    table.add_column("Patches", justify="right")
    table.add_column("Share", justify="right")
    for region in report.regions:
        table.add_row(str(region.region_id + 1), str(region.patch_count), f"{region.share:.0%}")
    console.print(table)
    console.print("Regions follow what is painted (sky, skin, cloth), not who painted it.")


@cli.command()
@click.argument("image", type=_IMAGE)
@click.option("--reference-artist", "-r", required=True, help="Artist to compare with.")
@_references_option
@_device_option
def robustness(
    image: Path, reference_artist: str, references: Path | None, device: str | None
) -> None:
    """Edit IMAGE in several ways and see whether the screen notices."""
    from artsleuth.core.adversarial import check_robustness
    from artsleuth.core.features import ImageEmbedder
    from artsleuth.utils.io import load_image

    config = _config(device)
    embed = ImageEmbedder(config)
    try:
        with console.status("Testing 12 edited versions..."):
            report = check_robustness(
                load_image(image),
                reference_artist,
                embed=embed,
                library=_library(reference_artist, references, embed),
                alpha=config.screening_alpha,
            )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    table = Table(title=f"Edited versions compared with {report.artist}")
    for column in ("Edit", "Severity", "p", "Flagged"):
        table.add_column(column)
    table.add_row(
        "none (original)", "", f"{report.original_p_value:.3f}", _yes(report.original_flagged)
    )
    for r in report.results:
        table.add_row(r.edit, f"{r.severity:.1f}", f"{r.p_value:.3f}", _yes(r.flagged))
    console.print(table)
    if report.newly_flagged is None:
        console.print("The original is already flagged, so the edits show nothing.")
    else:
        console.print(f"Edits noticed: {report.newly_flagged:.0%}")


def _yes(value: bool) -> str:
    return "yes" if value else "no"


@cli.command()
def artists() -> None:
    """List the artists with shipped references."""
    from artsleuth.core.screening import ReferenceLibrary

    for name in ReferenceLibrary.shipped().artists:
        click.echo(name)


@cli.command()
@click.option("--port", "-p", default=7860, show_default=True)
@click.option("--share", is_flag=True, help="Create a public Gradio link.")
def demo(port: int, share: bool) -> None:
    """Start the web demo."""
    try:
        from artsleuth.web.app import create_app
    except ImportError as exc:
        raise click.ClickException("Install the web demo with: pip install artsleuth[web]") from exc
    create_app().launch(server_port=port, share=share)


@cli.command()
def server() -> None:
    """Start the MCP server on standard input and output."""
    # Standard output carries the protocol, so nothing may be printed here.
    from artsleuth.mcp.server import serve

    try:
        serve()
    except ImportError as exc:
        raise click.ClickException(str(exc)) from exc
