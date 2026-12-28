# How ArtSleuth works

This page explains each step and what was measured. All figures come from
[`results.json`](../artsleuth/benchmarks/results.json).

## The idea

In the 1870s Giovanni Morelli argued that painters give themselves away in small habits, such as
how they draw an ear or a fold of cloth, more than in the composition. Later work measured
such traces in digital images: Lyu, Rockmore and Farid (2004) with wavelet statistics, and Johnson
and others (2008) on scans of paintings by van Gogh and others. ArtSleuth uses two general image
models instead of hand-made measurements. It inherits their weakness: they respond to the subject,
the period and the photograph as well as to the painter.

## Turning a picture into numbers

Each picture is resized, cropped to its central square and given to two models:

| Model | Input | Trained on |
|:---|:---:|:---|
| CLIP ViT-L/14 (Radford et al., 2021) | 224 px | Pictures with their captions |
| DINOv2 ViT-B/14 (Oquab et al., 2024) | 518 px | Pictures alone |

Each model gets the colour normalisation it was trained with. Both vectors are scaled to length 1
and joined into one of 1,536 numbers. Style, artist, screening, comparison and the robustness test
all use this same vector.

## Style, genre and artist

Three logistic regressions were trained on 65,229 WikiArt pictures. The strength of the penalty and
the calibration of the probabilities were chosen on part of the training pictures.
"Unknown Artist" and "Unknown Genre" are not labels, so they are left out.

| | Style | Class average | Genre | Class average | Artist | Class average |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| CLIP only | 70.0% | 67.5% | 85.9% | 84.2% | 82.7% | 76.7% |
| DINOv2 only | 60.2% | 55.9% | 81.5% | 78.0% | 69.9% | 62.7% |
| **Both, joined** | **71.0%** | **67.6%** | **85.8%** | **83.6%** | **83.6%** | **78.1%** |
| Both, with cross-attention | 70.8% | 68.0% | 85.0% | 83.0% | 82.6% | 77.2% |
| Both, with a small network (MLP) | 74.5% | 71.6% | 86.0% | 84.1% | 83.4% | 78.2% |
| CLIP zero-shot, as in version 0.2 | 42.1% | 42.7% | 64.9% | 65.0% | 57.0% | 57.8% |
| Always the most common label | 16.1% | 3.7% | 21.9% | 10.0% | 5.1% | 0.8% |
| Trained on shuffled labels | 15.6% | 3.6% | 21.1% | 9.9% | 4.0% | 0.7% |

The controls show what the figures are worth. The most common label is the score for always giving the same
answer. Shuffled labels show that nothing leaks from training to test. The zero-shot row
compares pictures with label names, which is what version 0.2 did for style and genre.

The cross-attention and MLP rows are averages over three training runs.

Version 0.2 gave CLIP colours normalised for a different model. Correcting this changed little: on 10,181 pictures, zero-shot style accuracy was 42.0% before and 42.3% after. The gain over version 0.2 comes from training a classifier.

## Checking against an artist's works

The check measures the average distance from a picture to its five nearest reference works. It
then asks how many of the reference works are at least that far from their own nearest neighbours.
That share is the *p*-value. This is a form of conformal anomaly detection (Laxhammar and Falkman, 2010).

With a limit of 5%, about 5% of genuine works should be called unusual. The measured figure is
4.3%. At least 19 references are needed. With fewer, or with none, the answer is "not screened".

The method was chosen on training pictures. These are the average AUCs there:

| Features and distance | Average AUC |
|:---|:---:|
| Joined, 128 axes, nearest references | 0.952 |
| Joined, 128 axes, Mahalanobis | 0.956 |
| Joined, nearest references | 0.916 |
| CLIP, nearest references | 0.943 |
| DINOv2, nearest references | 0.854 |

The Mahalanobis distance scored slightly higher. ArtSleuth uses the nearest references, because the answer can then point to the works it is based on.

On the test pictures the average AUC is 0.952 against all other artists, and 0.878 against artists
working in the same styles. The lowest for a single artist is 0.827. AUC is the chance that a
work by someone else gets a larger distance than a genuine one.

### Edited pictures

`artsleuth robustness` tints, blurs or textures a picture and checks it again. On 180 pictures
with enough references, the share of edited versions called unusual was:

| Edit | Weak | Medium | Strong |
|:---|:---:|:---:|:---:|
| Yellow tint, cracks and blur | 5% | 8% | 17% |
| Colours and detail shifted | 0% | 0% | 0% |
| Colour shift and weave pattern | 0% | 1% | 1% |
| All three | 4% | 9% | 19% |

Most edits go unnoticed. Even at full strength, the yellow tint and cracks are noticed in 17% of pictures, and shifted colours and detail in none. The check looks at the subject and manner, not at such changes. These are image filters, not forgeries.

## Comparing two pictures

The command gives the cosine similarity and says how common it is. Pairs by the same artist have a
median of 0.48, pairs by different artists 0.38, and pairs by different artists in the same style
0.42. Similarity separates the first two groups with an AUC of 0.76, and the first and third
with 0.67.

## Texture

Each patch is measured with the structure tensor, which finds the direction in which brightness
changes most. Marks run at a right angle to that. *Coherence* goes from 0 (no common direction) to
1 (all marks parallel). *Energy* is the average strength of the changes. These describe the
photograph and are only comparable between photographs taken and scaled the same way.

## Regions

Patches are grouped by how alike they look to DINOv2. The number of groups is the one with the best
silhouette score. If no grouping is clear, the picture is one region.

Version 0.2 called the groups "hands" and reported "workshop production". That claim does not
hold. Of 180 pictures by a single painter, all were split into several regions. When patches from two
pictures are mixed, the separation tells "two painters" from "two pictures by one painter" with an AUC of
only 0.63, where 0.5 is guessing.

## Orazio and Artemisia Gentileschi

The works come from a list checked against Wikidata in
[a separate project](https://github.com/ladyFaye1998/The-Gentileschi-Debate-Through-Machine-Eyes).
Disputed and workshop pictures are left out. A logistic regression is tested on compositions it has
not seen, twenty times over. The intervals resample whole compositions.

| | Balanced accuracy | 95% interval | AUC |
|:---|:---:|:---:|:---:|
| Both models, joined | 85% | 76% to 93% | 0.94 |
| CLIP | 81% | 71% to 88% | 0.90 |
| DINOv2 | 83% | 74% to 92% | 0.93 |
| Image size only (control) | 62% | 50% to 72% | 0.62 |

With shuffled labels, a result as good as the joined one appears with *p* = 0.005.

The reference check, which sees only one painter's works, gives:

| References | Own works called unusual | The other's works called unusual |
|:---|:---:|:---:|
| Orazio (42 works) | 5% | 2% |
| Artemisia (56 works) | 4% | 10% |

## Dating

`artsleuth.core.temporal.DateModel` estimates a year from an artist's dated works, which you supply. The width of
the answer comes from leaving out each work in turn. On the Gentileschi works:

| Painter | Dated works | Average error | Error of always answering the average year |
|:---|:---:|:---:|:---:|
| Orazio | 40 | 4.8 years | 8.0 years |
| Artemisia | 54 | 8.5 years | 9.6 years |

The model helps for Orazio. For Artemisia it is barely better than always answering the average year.

## Explanations

`result.explain()` covers one square of the picture at a time and classifies it again. Bright squares are the
ones whose loss lowers the probability most. It shows what the classifier uses, not what an art
historian should look at.

## References

- Johnson, C. R. et al. (2008). Image processing for artist identification. *IEEE Signal Processing Magazine*, 25(4), 37–48. [doi:10.1109/MSP.2008.923513](https://doi.org/10.1109/MSP.2008.923513)
- Laxhammar, R. & Falkman, G. (2010). Conformal prediction for distribution-independent anomaly detection in streaming vessel data. *Proc. First International Workshop on Novel Data Stream Pattern Mining Techniques*, 47–55. [doi:10.1145/1833280.1833287](https://doi.org/10.1145/1833280.1833287)
- Lyu, S., Rockmore, D. & Farid, H. (2004). A digital technique for art authentication. *PNAS*, 101(49), 17006–17010. [doi:10.1073/pnas.0406398101](https://doi.org/10.1073/pnas.0406398101)
- Morelli, G. (1890). *Italian Painters: Critical Studies of Their Works*. John Murray.
- Oquab, M. et al. (2024). DINOv2: Learning robust visual features without supervision. *TMLR*. [arXiv:2304.07193](https://arxiv.org/abs/2304.07193)
- Radford, A. et al. (2021). Learning transferable visual models from natural language supervision. *ICML*. [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
- WikiArt pictures and labels: [huggan/wikiart](https://huggingface.co/datasets/huggan/wikiart)
