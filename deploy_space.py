"""Upload the web demo to its Hugging Face Space.

Sign in first with ``hf auth login``, or set ``HF_TOKEN``. The "Publish" workflow
on GitHub runs this script too.
"""

from __future__ import annotations

import re
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

SPACE_ID = "ladyFaye1998/ArtSleuth"
ROOT = Path(__file__).resolve().parent
GRADIO_VERSION = "5.50.0"

REQUIREMENTS = """\
torch>=2.0
torchvision
transformers>=4.36
huggingface-hub>=0.20
numpy
scipy
scikit-learn
Pillow
pydantic>=2.0
matplotlib>=3.8
click
rich
"""

APP = """\
from artsleuth.web.app import create_app

create_app().launch()
"""


def main() -> None:
    """Upload the package, the start file and the Space card."""
    # Read from the file, so that the script runs without PyTorch.
    found = re.search(r'^version = "(.+)"', (ROOT / "pyproject.toml").read_text("utf-8"), re.M)
    version = found[1] if found else ""
    with tempfile.TemporaryDirectory() as folder:
        stage = Path(folder)
        shutil.copytree(
            ROOT / "artsleuth",
            stage / "artsleuth",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        (stage / "app.py").write_text(APP, encoding="utf-8")
        (stage / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")
        card = (ROOT / "docs" / "space_card.md").read_text(encoding="utf-8")
        (stage / "README.md").write_text(
            card.replace("GRADIO_VERSION", GRADIO_VERSION), encoding="utf-8"
        )
        # Old files are removed so that nothing from an earlier version is left.
        HfApi().upload_folder(
            folder_path=folder,
            repo_id=SPACE_ID,
            repo_type="space",
            commit_message=f"ArtSleuth {version}",
            delete_patterns=["web/*", "artsleuth/*"],
        )
    print(f"https://huggingface.co/spaces/{SPACE_ID}")


if __name__ == "__main__":
    main()
