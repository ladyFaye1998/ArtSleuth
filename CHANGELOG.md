# Changes

## 0.3.0 (2026-12-28)

This version replaces claims that did not hold up. Results from earlier versions should not be used.

### Results that were wrong

- **Forgery screening** showed "LOW RISK" when nothing had been checked, because no reference works were included. It now says "Not screened". References for 127 artists are included, and you can add your own.
- The old anomaly score also called every genuine work a forgery once references were added. The new check calls 4.3% of genuine works unusual.
- **Workshop detection** reported several "hands" in almost every painting, including paintings by one person. It is removed. The same grouping is now shown as regions that look alike.
- The **robustness test** never looked at the edited pictures, so it always reported no change. It now analyses each one.
- **Stroke direction** was off by 90 degrees.
- **Dates** came with an interval that depended on the units of the features. The interval is now measured, and the model says when it does no better than guessing.
- **Texture maps** were in the wrong place for pictures larger than 2,048 pixels.
- CLIP received colours normalised for a different model.
- The **heatmap** ignored which answer it was explaining.

### Published numbers that were wrong

- Accuracies were described as macro-averaged. They were plain accuracies. Both are now given.
- The artist accuracy of 79% counted "Unknown Artist" as an artist, and that label covers about half of WikiArt. It is now left out.
- The fine-tuned models behind the two best rows were not used by the software and could not be reproduced. Those rows are removed.
- The forgery table mixed two runs, listed one artist twice, and its full results were missing.
- Several references had wrong authors, or links that led to other papers or nowhere.

### Changes for users of the Python package

- `ForgeryDetector` is now `ReferenceLibrary.screen()`, which returns a status and a *p*-value.
- `WorkshopDecomposition` is replaced by `map_regions()`.
- `result.style.period` is now `result.style.style`, and `technique` is `genre`. The school label is gone because it was never trained.
- `result.forgery` is now `result.screening`, and `result.workshop` is `result.regions`.
- `TemporalStyleModel` and `TemporalRegistry` are replaced by `DateModel`.
- The web demo is now part of the installed package.
