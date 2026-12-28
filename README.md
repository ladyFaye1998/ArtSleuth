<div align="center">

<br>

<img src="assets/banner.png" alt="ArtSleuth Banner" width="100%" />

<br><br>

[![Python](https://img.shields.io/badge/Python-3.10+-e8e0d4?style=for-the-badge&labelColor=1a1714&logo=python&logoColor=c9a84c)](https://www.python.org/)&nbsp;
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-e8e0d4?style=for-the-badge&labelColor=1a1714&logo=pytorch&logoColor=c9a84c)](https://pytorch.org/)&nbsp;
[![MCP](https://img.shields.io/badge/MCP-Server-e8e0d4?style=for-the-badge&labelColor=1a1714)](https://modelcontextprotocol.io/)&nbsp;
[![License](https://img.shields.io/badge/License-MIT-e8e0d4?style=for-the-badge&labelColor=1a1714)](LICENSE)

<br>

**Measure and compare photographs of paintings.**

[Website](https://ladyfaye1998.github.io/ArtSleuth/) · [Try it in Google Colab](https://colab.research.google.com/github/ladyFaye1998/ArtSleuth/blob/main/examples/demo.ipynb) · [How it works](docs/methodology.md) · [Changes](CHANGELOG.md)

</div>

---

ArtSleuth takes a photograph of a painting and tells you:

- its **style and genre**, from the 27 styles and 10 genres in WikiArt
- which of 128 **known artists** it resembles most, and whether it stands out from that artist's works
- whether it **stands out from one artist's known works**, using the references that ship with it or your own
- its **texture**: the direction and strength of the marks, patch by patch
- which **parts look alike**, and which parts an answer depends on

It cannot show who painted a picture or whether it is genuine. The tables below say how often it is wrong.

## Quick start

```bash
pip install "artsleuth @ https://github.com/ladyFaye1998/ArtSleuth/releases/download/v0.3.0/artsleuth-0.3.0-py3-none-any.whl"
```

The first run downloads about 2 GB of model weights.

```python
import artsleuth

result = artsleuth.analyze("painting.jpg", reference_artist="Rembrandt")
print(result.summary())

result.explain("style").save("why.png")
```

```bash
artsleuth analyze painting.jpg -r Rembrandt   # everything
artsleuth style painting.jpg                  # style and genre
artsleuth compare first.jpg second.jpg        # how alike two pictures are
artsleuth screen painting.jpg -r "Artemisia Gentileschi" --references her_works/
artsleuth regions painting.jpg                # parts that look alike
artsleuth robustness painting.jpg -r Rembrandt
artsleuth artists                             # artists with shipped references
```

The web demo starts with `artsleuth demo` and the [MCP](https://modelcontextprotocol.io/) server with
`artsleuth server`. They need extra packages: write `artsleuth[web]` or `artsleuth[mcp]` instead of
`artsleuth` in the install command.

## How accurate it is

The WikiArt tests use 16,215 pictures that were not used for training. Near-identical copies of a picture were kept on the same side of the split. "Class average" gives every label the same weight, so common labels cannot hide weak ones.

### Naming the style, genre and artist

| | Style | Class average | Genre | Class average | Artist | Class average |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| CLIP only | 70.0% | 67.5% | 85.9% | 84.2% | 82.7% | 76.7% |
| DINOv2 only | 60.2% | 55.9% | 81.5% | 78.0% | 69.9% | 62.7% |
| **Both, joined** | **71.0%** | **67.6%** | **85.8%** | **83.6%** | **83.6%** | **78.1%** |
| Both, with cross-attention | 70.8% | 68.0% | 85.0% | 83.0% | 82.6% | 77.2% |
| Both, with a small network (MLP) | 74.5% | 71.6% | 86.0% | 84.1% | 83.4% | 78.2% |
| Always the most common label | 16.1% | 3.7% | 21.9% | 10.0% | 5.1% | 0.8% |

ArtSleuth uses the row in bold. Joining the two models helps a little for style and artist, and not for genre. The cross-attention layer, which earlier versions presented as the main improvement, does no better than joining. A small network is more accurate on style (74.5%) and about equal on the rest. ArtSleuth keeps the simpler classifier, whose probabilities were checked against how often it is right.

51% of WikiArt is by artists it does not name. They are left out of the artist figures.

### Checking against an artist's known works

For each of 127 artists, the check compares a picture with up to 60 of that artist's works.

| Picture | Called unusual |
|:---|:---:|
| By the artist (a false alarm) | 4.3% |
| By another artist | 73.8% |
| By another artist working in the same style | 48.0% |

So the check is good at spotting works from another period or manner, and misses about half of the works by other artists who paint in the same style. "Does not stand out" is therefore weak evidence. For van Gogh, whose works vary a lot, 58% of works by other artists do not stand out. Results differ a lot between artists. [The full table](artsleuth/benchmarks/screening_by_artist.csv) has every one.

### Painters who are not in the list

The classifier always names someone. For 88% of pictures by painters outside its list, the picture does not stand out from the works of the artist it names. Treat "resembles" as a description, not as an attribution.

### Orazio or Artemisia Gentileschi

A harder test: father and daughter, 56 works by her and 42 by him, with versions of the same composition kept together.

| | Balanced accuracy | 95% interval | AUC |
|:---|:---:|:---:|:---:|
| Both models, joined | 85% | 76% to 93% | 0.94 |
| CLIP | 81% | 71% to 88% | 0.90 |
| DINOv2 | 83% | 74% to 92% | 0.93 |
| Image size only (control) | 62% | 50% to 72% | 0.62 |

Trained on both painters, the program does much better than guessing, but it is still wrong on about one work in seven. Image size alone gives 62%, so a small part of the signal may come from the photographs. The reference check, which sees only one painter's works, cannot separate them: next to Orazio's works, it calls only 2% of Artemisia's unusual. The [notebook](examples/gentileschi_case_study.ipynb) shows the steps.

### Things it does not do

- **It does not detect forgeries.** No real forgery has been tested. "Unusual" can also mean a late work, a rare subject or a poor photograph.
- **It does not count painters.** Of 180 test pictures by a single painter, all were split into several regions. Regions follow what is painted, not who painted it.
- **It sees photographs, not paint.** Lighting, scale and compression change the texture numbers.
- **It knows mostly Western painting**, because WikiArt does.

## Reproducing the numbers

```bash
pip install "artsleuth[benchmarks] @ https://github.com/ladyFaye1998/ArtSleuth/releases/download/v0.3.0/artsleuth-0.3.0-py3-none-any.whl"
python -m artsleuth.benchmarks.extract_features path/to/The-Gentileschi-Debate-Through-Machine-Eyes features
python -m artsleuth.benchmarks.evaluate features results
```

This needs a GPU and downloads about 34 GB. The published output is [`results.json`](artsleuth/benchmarks/results.json).

## Citing

See [`CITATION.cff`](CITATION.cff), or use GitHub's "Cite this repository" button.

## Licence

[MIT](LICENSE). The model weights it downloads, DINOv2 and CLIP, have their own licences.
