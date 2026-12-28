"""ArtSleuth: measurements and comparisons for photographs of paintings."""

from __future__ import annotations

from typing import TYPE_CHECKING

from artsleuth.config import AnalysisConfig
from artsleuth.core.pipeline import AnalysisResult, run_pipeline
from artsleuth.core.screening import ReferenceLibrary

if TYPE_CHECKING:
    from pathlib import Path

__version__ = "0.3.0"
__all__ = ["AnalysisConfig", "AnalysisResult", "ReferenceLibrary", "analyse", "analyze"]


def analyze(
    image_path: str | Path,
    *,
    reference_artist: str | None = None,
    config: AnalysisConfig | None = None,
    library: ReferenceLibrary | None = None,
) -> AnalysisResult:
    """Analyse one picture. ``analyse`` is the same function."""
    return run_pipeline(
        image_path,
        config=config or AnalysisConfig(),
        reference_artist=reference_artist,
        library=library,
    )


analyse = analyze
