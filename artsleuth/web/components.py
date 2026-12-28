"""HTML builders for the web demo.

Colours and layout come from the ``.as-*`` classes in ``theme.CUSTOM_CSS``.
"""

from __future__ import annotations

import html as _html
from typing import TYPE_CHECKING

import numpy as np

from artsleuth.core.screening import ScreeningStatus

if TYPE_CHECKING:
    from artsleuth.core.attribution import AttributionReport
    from artsleuth.core.regions import RegionReport
    from artsleuth.core.screening import ScreeningReport
    from artsleuth.core.similarity import Similarity
    from artsleuth.core.style import StyleReport

# Bar-colour rotation (CSS class suffixes defined in CUSTOM_CSS)
_BAR_VARIANTS = ("gold", "amber", "rose", "blue", "navy", "muted")


def _esc(text: str) -> str:
    """HTML-escape user-supplied text."""
    return _html.escape(str(text))


def _pct(value: float) -> str:
    """Format a 0-1 float as a percentage string."""
    return f"{value * 100:.1f}%"


# ---------------------------------------------------------------------------
# Atomic elements
# ---------------------------------------------------------------------------


def _bar_html(
    label: str,
    value: float,
    variant: str = "gold",
) -> str:
    """Horizontal confidence bar using ``.as-bar`` classes."""
    pct = min(max(value * 100, 0), 100)
    return (
        f'<div class="as-bar as-bar--{variant}">'
        f'  <div class="as-bar__header">'
        f"    <span>{_esc(label)}</span>"
        f'    <span class="as-bar__pct">{pct:.1f}%</span>'
        f"  </div>"
        f'  <div class="as-bar__track">'
        f'    <div class="as-bar__fill" style="width:{pct:.1f}%"></div>'
        f"  </div>"
        f"</div>"
    )


def _card(title: str, body: str) -> str:
    """Wrap *body* in a titled ``.as-card``."""
    return f'<div class="as-card">  <h3 class="as-card__title">{_esc(title)}</h3>  {body}</div>'


def _badge(text: str, variant: str = "gold") -> str:
    """Inline badge — ``variant`` is gold | rose | red | muted."""
    return f'<span class="as-badge as-badge--{variant}">{_esc(text)}</span>'


# ---------------------------------------------------------------------------
# Public API — layout builders
# ---------------------------------------------------------------------------


def build_header() -> str:
    """Return HTML for the ArtSleuth app header banner."""
    from artsleuth.web.theme import HEADER_HTML

    return HEADER_HTML


def build_footer() -> str:
    """Return HTML for the ArtSleuth footer."""
    from artsleuth.web.theme import FOOTER_HTML

    return FOOTER_HTML


# ---------------------------------------------------------------------------
# Public API — report formatters
# ---------------------------------------------------------------------------


def _note(text: str) -> str:
    return f'<div class="as-note">{_esc(text)}</div>'


def format_style_report(report: StyleReport) -> str:
    """Show style and genre probabilities."""
    cards = []
    for title, prediction, variant in (
        ("Style", report.style, "gold"),
        ("Genre", report.genre, "rose"),
    ):
        body = "".join(_bar_html(label, p, variant) for label, p in prediction.top_k)
        if title == "Style" and report.style_dates:
            first, last = report.style_dates
            body += _note(
                f"{prediction.label} usually dates from {first} to {last}. "
                "This describes the movement, not this picture."
            )
        cards.append(_card(f"{title}: {prediction.label}", body))
    return f'<div class="as-style-wrap">{"".join(cards)}</div>'


def format_attribution_report(report: AttributionReport) -> str:
    """Show the known artists a picture resembles."""
    best = report.best
    if report.fits_known_artist:
        verdict = f"Closest to {best.artist}. It does not stand out from those reference works."
    elif best.p_value is None:
        verdict = f"Closest to {best.artist}, who has too few reference works to check."
    else:
        verdict = (
            f"Closest to {best.artist}, but it stands out from those reference works. "
            "The painter may not be in the list."
        )
    bars = "".join(
        _bar_html(c.artist, c.probability, "gold" if i == 0 else "amber")
        for i, c in enumerate(report.candidates)
    )
    return _card(
        "Most similar known artists",
        f'<div class="as-consensus">{_esc(verdict)}</div>{bars}'
        + _note(
            f"The percentages compare {report.n_known_artists} artists with each other. "
            "Someone is always named, even when the real painter is not in the list."
        ),
    )


def format_screening_report(report: ScreeningReport) -> str:
    """Show whether a picture stands out from an artist's references."""
    heading = {
        ScreeningStatus.NOT_SCREENED: "Not screened",
        ScreeningStatus.TYPICAL: "Does not stand out",
        ScreeningStatus.UNUSUAL: "Stands out",
    }[report.status]
    variant = "rose" if report.status is ScreeningStatus.UNUSUAL else "muted"
    return _card(
        f"Compared with {report.artist}",
        f"<div>{_badge(heading, variant)}</div>"
        f'<div class="as-consensus" style="margin-top:0.6rem">{_esc(report.note)}</div>',
    )


def format_similarity(similarity: Similarity) -> str:
    """Show how alike two pictures are."""
    return (
        '<div class="as-card"><div class="as-sim">'
        f'<div class="as-sim__value">{similarity.cosine:.2f}</div>'
        '<div class="as-sim__label">Cosine similarity</div>'
        f'<div class="as-sim__interp">{_esc(similarity.note)}</div></div></div>'
    )


def format_comparison(a: StyleReport, b: StyleReport) -> str:
    """Show the style and genre of two pictures side by side."""
    rows = "".join(
        f"<tr><td><strong>{title}</strong></td>"
        f"<td>{_esc(x.label)} ({x.confidence:.0%})</td>"
        f"<td>{_esc(y.label)} ({y.confidence:.0%})</td></tr>"
        for title, x, y in (("Style", a.style, b.style), ("Genre", a.genre, b.genre))
    )
    return _card(
        "Style and genre",
        '<table class="as-table"><thead><tr><th></th><th>Picture A</th><th>Picture B</th></tr>'
        f"</thead><tbody>{rows}</tbody></table>",
    )


def format_region_report(report: RegionReport) -> str:
    """Show the groups of similar patches."""
    bars = "".join(
        _bar_html(f"Region {r.region_id + 1}", r.share, _BAR_VARIANTS[i % len(_BAR_VARIANTS)])
        for i, r in enumerate(report.regions)
    )
    return _card(
        f"Regions that look alike: {len(report.regions)}",
        bars
        + _note(
            "Regions follow what is painted, such as sky, skin or cloth. "
            "They do not show that several people worked on the picture."
        ),
    )


_REGION_COLOURS = np.array(
    [
        [212, 175, 55],
        [194, 120, 137],
        [212, 149, 106],
        [157, 192, 216],
        [74, 100, 150],
        [140, 130, 120],
        [124, 45, 18],
        [74, 144, 120],
        [180, 120, 200],
        [220, 200, 160],
        [60, 60, 60],
        [230, 230, 230],
    ],
    dtype=np.float32,
)


def draw_regions(pixels: np.ndarray, region_map: np.ndarray) -> np.ndarray:
    """Tint each region of a picture in its own colour."""
    tint = _REGION_COLOURS[np.maximum(region_map, 0) % len(_REGION_COLOURS)]
    mixed = np.where(region_map[..., None] >= 0, 0.6 * pixels + 0.4 * tint, pixels)
    return mixed.astype(np.uint8)


def format_benchmark(results: dict) -> str:
    """Show the measured accuracies from ``results.json``."""
    rows = ""
    tasks = results["classification"]
    for name in tasks["style"]["rows"]:
        cells = "".join(
            f"<td>{tasks[t]['rows'][name]['accuracy']:.1%}</td>"
            f"<td>{tasks[t]['rows'][name]['balanced_accuracy']:.1%}</td>"
            for t in ("style", "genre", "artist")
        )
        rows += f"<tr><td>{_esc(name)}</td>{cells}</tr>"
    head = "".join(
        f"<th>{t.title()}</th><th>{t.title()}, class average</th>"
        for t in ("style", "genre", "artist")
    )
    return (
        '<div class="as-bench"><h3 class="as-bench__title">WikiArt test pictures</h3></div>'
        f'<table class="as-table"><thead><tr><th>Method</th>{head}</tr></thead>'
        f"<tbody>{rows}</tbody></table>"
    )
