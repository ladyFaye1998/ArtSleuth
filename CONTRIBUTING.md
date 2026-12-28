# Contributing to ArtSleuth

Corrections from art historians are as welcome as code.

## Reporting a problem

Open a [GitHub issue](https://github.com/ladyFaye1998/ArtSleuth/issues) and choose a template. Include your Python and PyTorch versions, the image if you may share it, and the full error message.

## Proposing a change

1. Fork the repository and create a branch from `main`.
2. Install it for development: `pip install -e ".[dev]"`
3. Write tests for what you change.
4. Run `ruff check .`, `mypy artsleuth` and `pytest`.
5. Open a pull request that says what changed and why.

## Where help is most useful

| Area | What is needed |
|------|---------------|
| **Reference works** | Image sets with secure attributions and documented sources, for one artist or one workshop. |
| **Known forgeries and copies** | Documented examples with images that may be shared. ArtSleuth has never been tested on a real forgery. |
| **Other painting traditions** | WikiArt is mostly Western easel painting. Tests on ink painting, ukiyo-e or miniatures would show where the tool fails. |
| **Web demo** | Accessibility and clearer result displays. |
| **Art-historical review** | Checking the terms, the examples and the way results are worded. |

## Claims and numbers

- Every number in the README, the method page and the website comes from `artsleuth/benchmarks/results.json`. If a change affects results, run the benchmark again and update the text.
- Compare a new method with a simple one on the same split before calling it better.
- Do not describe a result as proof of who painted a picture or of whether it is genuine.
- Respect the rights and the cultural context of the pictures you use.

## Code style

- Public functions have type hints and a docstring.
- Comments explain why, not what.
- Ruff formats the code. Lines are at most 100 characters.

## Conduct

Treat every contributor with respect. Disagreement about methods is welcome. Personal attacks are not.
