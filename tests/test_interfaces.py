"""Command line, MCP server and web demo."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest
from click.testing import CliRunner

from artsleuth.cli import main as cli_module
from artsleuth.core import features
from artsleuth.core.screening import ReferenceLibrary, ScreeningReport, ScreeningStatus

from .conftest import noisy_picture


@pytest.fixture
def picture(tmp_path, rng) -> str:
    path = tmp_path / "picture.png"
    noisy_picture(rng, (200, 40, 40)).save(path)
    return str(path)


@pytest.fixture
def offline(monkeypatch, small_heads, embedder) -> None:
    monkeypatch.setattr(features, "ImageEmbedder", lambda config: embedder)
    monkeypatch.setattr(ReferenceLibrary, "shipped", classmethod(lambda cls: cls()))


def run(*args: str):
    return CliRunner().invoke(cli_module.cli, list(args), catch_exceptions=False)


def test_every_command_has_help() -> None:
    for name in cli_module.cli.commands:
        assert run(name, "--help").exit_code == 0


def test_screen_without_references_says_so(offline, picture) -> None:
    assert "Not screened" in run("screen", picture, "-r", "Vermeer").output


def test_screen_with_a_folder_of_references(offline, picture, tmp_path, rng) -> None:
    folder = tmp_path / "references"
    folder.mkdir()
    for i in range(25):
        noisy_picture(rng, (200, 40, 40)).save(folder / f"{i}.png")
    output = run("screen", picture, "-r", "Me", "--references", str(folder)).output
    assert "25 reference works by Me" in " ".join(output.split())


def test_compare_does_not_claim_a_shared_author(offline, picture) -> None:
    output = " ".join(run("compare", picture, picture).output.split())
    assert "does not show who painted either picture" in output


def test_robustness_without_references_fails_clearly(offline, picture) -> None:
    result = run("robustness", picture, "-r", "Vermeer")
    assert result.exit_code == 1 and "Not screened" in result.output


def test_mcp_tools_return_json(offline, picture, monkeypatch) -> None:
    from artsleuth.mcp import server

    server._embedder.cache_clear()
    server._library.cache_clear()
    screened = server.dispatch(
        "screen_against_artist", {"image_path": picture, "reference_artist": "Vermeer"}
    )
    assert screened["status"] == "not_screened" and screened["p_value"] is None
    json.dumps(server.dispatch("classify_style", {"image_path": picture}))
    json.dumps(server.dispatch("compare_works", {"image_path_a": picture, "image_path_b": picture}))
    with pytest.raises(ValueError):
        server.dispatch("nope", {})
    server._embedder.cache_clear()
    server._library.cache_clear()


def test_mcp_server_speaks_clean_json_on_standard_output() -> None:
    pytest.importorskip("mcp")
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"},
        },
    }
    process = subprocess.Popen(
        [sys.executable, "-c", "from artsleuth.cli.main import cli; cli(['server'])"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdin is not None and process.stdout is not None
        process.stdin.write(json.dumps(request) + "\n")
        process.stdin.flush()
        reply = json.loads(process.stdout.readline())
        assert reply["result"]["serverInfo"]["name"] == "artsleuth"
    finally:
        process.kill()


def test_web_never_shows_a_score_for_an_unscreened_picture() -> None:
    from artsleuth.web.components import format_screening_report

    html = format_screening_report(
        ScreeningReport("Vermeer", ScreeningStatus.NOT_SCREENED, None, 0, "Not screened. <b>")
    )
    assert "Not screened" in html and "&lt;b&gt;" in html
    for claim in ("LOW RISK", "0.00", "%"):
        assert claim not in html


def test_web_app_builds() -> None:
    pytest.importorskip("gradio")
    from artsleuth.web.app import create_app

    create_app()
