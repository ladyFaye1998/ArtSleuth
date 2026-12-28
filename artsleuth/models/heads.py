"""The trained classifiers and the reference library that ship with ArtSleuth.

Both live in ``models/weights/``. They were built from the training part of
WikiArt by ``artsleuth.benchmarks.evaluate``; the reported accuracies come from
the test part, which was never used for training.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

WEIGHTS_DIR = Path(__file__).parent / "weights"
CLASSIFIERS_FILE = WEIGHTS_DIR / "classifiers.npz"
REFERENCES_FILE = WEIGHTS_DIR / "references.npz"


@dataclass(frozen=True)
class LinearHead:
    """A multinomial logistic regression over joined CLIP and DINOv2 vectors.

    ``temperature`` was fitted on held-out training images so that the
    probabilities match how often the classifier is right.
    """

    labels: list[str]
    weight: np.ndarray
    bias: np.ndarray
    temperature: float = 1.0

    def probabilities(self, joint: np.ndarray) -> np.ndarray:
        """Return class probabilities for one vector or a batch."""
        if joint.shape[-1] != self.weight.shape[1]:
            raise ValueError(
                f"This classifier needs {self.weight.shape[1]} features, got {joint.shape[-1]}. "
                "The shipped classifiers only work with backbone_size='base'."
            )
        logits = (joint @ self.weight.T + self.bias) / self.temperature
        logits = logits - logits.max(axis=-1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=-1, keepdims=True)

    def top(self, joint: np.ndarray, k: int = 5) -> list[tuple[str, float]]:
        """Return the ``k`` most probable labels for one vector."""
        probs = self.probabilities(joint)
        return [(self.labels[i], float(probs[i])) for i in np.argsort(-probs)[:k]]


@lru_cache(maxsize=1)
def load_heads() -> dict[str, LinearHead]:
    """Load the shipped ``style``, ``genre`` and ``artist`` classifiers."""
    with np.load(CLASSIFIERS_FILE, allow_pickle=False) as data:
        return {
            task: LinearHead(
                labels=[str(label) for label in data[f"{task}_labels"]],
                weight=data[f"{task}_weight"].astype(np.float32),
                bias=data[f"{task}_bias"].astype(np.float32),
                temperature=float(data[f"{task}_temperature"]),
            )
            for task in ("style", "genre", "artist")
        }
