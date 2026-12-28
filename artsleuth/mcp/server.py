"""Model Context Protocol server exposing ArtSleuth as tools."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from functools import lru_cache
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from artsleuth.core.features import Embedding, ImageEmbedder
    from artsleuth.core.screening import ReferenceLibrary
    from artsleuth.core.style import StyleReport

_PATH = {"type": "string", "description": "Path to an image file on this computer."}
_ARTIST = {"type": "string", "description": "Artist whose reference works to compare with."}

TOOLS: dict[str, tuple[str, dict[str, Any], list[str]]] = {
    "analyze_artwork": (
        "Style, genre, most similar known artist, texture and regions of a picture, plus an "
        "optional check against an artist's reference works.",
        {"image_path": _PATH, "reference_artist": _ARTIST},
        ["image_path"],
    ),
    "classify_style": ("Style and genre of a picture.", {"image_path": _PATH}, ["image_path"]),
    "compare_works": (
        "How alike two pictures are, and how common that is for different artists.",
        {"image_path_a": _PATH, "image_path_b": _PATH},
        ["image_path_a", "image_path_b"],
    ),
    "screen_against_artist": (
        "Whether a picture stands out from an artist's reference works. Neither answer is proof "
        "of who painted it or of whether it is genuine.",
        {"image_path": _PATH, "reference_artist": _ARTIST},
        ["image_path", "reference_artist"],
    ),
}


@lru_cache(maxsize=1)
def _embedder() -> ImageEmbedder:
    from artsleuth.config import AnalysisConfig
    from artsleuth.core.features import ImageEmbedder

    return ImageEmbedder(AnalysisConfig())


@lru_cache(maxsize=1)
def _library() -> ReferenceLibrary:
    from artsleuth.core.screening import ReferenceLibrary

    return ReferenceLibrary.shipped()


def _embed(path: str) -> Embedding:
    from artsleuth.utils.io import load_image

    return _embedder()(load_image(path))


def _style(report: StyleReport) -> dict[str, Any]:
    return {
        "style": asdict(report.style),
        "genre": asdict(report.genre),
        "usual_dates_of_style": report.style_dates,
    }


def dispatch(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Run one tool and return a JSON-ready result."""
    if name == "analyze_artwork":
        from artsleuth import analyze

        result = analyze(
            arguments["image_path"],
            reference_artist=arguments.get("reference_artist"),
            library=_library(),
        )
        return {
            "summary": result.summary(),
            **_style(result.style),
            "attribution": asdict(result.attribution),
            "texture": {
                "patches": len(result.brushstrokes.descriptors),
                "mean_coherence": result.brushstrokes.mean_coherence,
            },
            "regions": len(result.regions.regions),
            "screening": asdict(result.screening) if result.screening else None,
        }
    if name == "classify_style":
        from artsleuth.core.style import classify_embedding

        return _style(classify_embedding(_embed(arguments["image_path"])))
    if name == "compare_works":
        from artsleuth.core.similarity import compare_embeddings

        similarity = compare_embeddings(
            _embed(arguments["image_path_a"]), _embed(arguments["image_path_b"])
        )
        return {**asdict(similarity), "note": similarity.note}
    if name == "screen_against_artist":
        embedding = _embed(arguments["image_path"])
        return asdict(_library().screen(embedding, arguments["reference_artist"]))
    raise ValueError(f"Unknown tool: {name}")


def create_server() -> Any:
    """Build the MCP server."""
    try:
        from mcp.server import Server
        from mcp.types import TextContent, Tool
    except ImportError as exc:
        raise ImportError("Install the MCP server with: pip install artsleuth[mcp]") from exc

    server = Server("artsleuth")

    @server.list_tools()
    async def list_tools() -> list[Any]:
        return [
            Tool(
                name=name,
                description=description,
                inputSchema={
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            )
            for name, (description, properties, required) in TOOLS.items()
        ]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any]) -> list[Any]:
        # Errors propagate: the MCP library reports them to the client as errors.
        result = await asyncio.to_thread(dispatch, name, arguments)
        return [TextContent(type="text", text=json.dumps(result, indent=2, default=str))]

    return server


def serve() -> None:
    """Run the server on standard input and output until the client leaves."""
    server = create_server()
    from mcp.server.stdio import stdio_server

    async def run() -> None:
        async with stdio_server() as (reader, writer):
            await server.run(reader, writer, server.create_initialization_options())

    asyncio.run(run())
