"""Train the shipped classifiers and measure every claim ArtSleuth makes.

Run ``extract_features.py`` first, then::

    python -m artsleuth.benchmarks.evaluate FEATURES_DIR OUTPUT_DIR

It writes ``results.json``, ``screening_by_artist.csv``, ``classifiers.npz`` and
``references.npz``. All choices are made on training images. The test images are
used once, for the reported numbers. A GPU is strongly recommended.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from torch import nn

from artsleuth.core.features import Embedding, join, unit
from artsleuth.core.regions import map_regions
from artsleuth.core.screening import ReferenceSet
from artsleuth.core.temporal import DateModel
from artsleuth.models.fusion import CrossAttentionFusion

SEED = 42
ALPHA = 0.05
MAX_REFERENCES = 60
MIN_TRAIN_WORKS = 40
AXES = 128
EPOCHS = 12
NET_SEEDS = 3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
START = time.time()

Array = np.ndarray
Row = dict[str, Any]


def log(*parts: object) -> None:
    """Print with the elapsed time."""
    print(f"[{time.time() - START:6.0f}s]", *parts, flush=True)


def rounded(value: Any) -> Any:
    """Round every float in a nested structure."""
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), 4)
    return int(value) if isinstance(value, np.integer) else value


# --- Data -------------------------------------------------------------------


def duplicate_groups(joint: Array, sha: Array, threshold: float = 0.97) -> Array:
    """Give near-identical pictures the same group number."""
    parent = np.arange(len(joint))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    first: dict[str, int] = {}
    for i, digest in enumerate(sha):
        parent[root(i)] = root(first.setdefault(str(digest), i))
    x = torch.from_numpy(unit(joint)).to(DEVICE).half() if DEVICE == "cuda" else None
    if x is None:
        x = torch.from_numpy(unit(joint))
    for start in range(0, len(x), 2048):
        rows, cols = torch.nonzero(x[start : start + 2048] @ x.T > threshold, as_tuple=True)
        for i, j in zip((rows + start).tolist(), cols.tolist(), strict=True):
            if i < j:
                parent[root(j)] = root(i)
    return np.array([root(i) for i in range(len(parent))])


def grouped_split(groups: Array, share: float, seed: int) -> Array:
    """Return a mask choosing about ``share`` of the pictures, whole groups only."""
    unique, inverse = np.unique(groups, return_inverse=True)
    chosen = np.random.RandomState(seed).rand(len(unique)) < share
    mask: Array = chosen[inverse]
    return mask


# --- Classification ---------------------------------------------------------


def fit_linear(x: Array, y: Array, classes: int, penalty: float) -> tuple[Array, Array]:
    """Multinomial logistic regression with an L2 penalty."""
    xt = torch.from_numpy(x.astype(np.float32)).to(DEVICE)
    yt = torch.from_numpy(y.astype(np.int64)).to(DEVICE)
    weight = torch.zeros(classes, x.shape[1], device=DEVICE, requires_grad=True)
    bias = torch.zeros(classes, device=DEVICE, requires_grad=True)
    optimiser = torch.optim.LBFGS(
        [weight, bias], max_iter=300, history_size=20, line_search_fn="strong_wolfe"
    )

    def closure() -> torch.Tensor:
        optimiser.zero_grad()
        loss = nn.functional.cross_entropy(xt @ weight.T + bias, yt) + penalty * (weight**2).sum()
        loss.backward()
        return loss

    optimiser.step(closure)
    return weight.detach().cpu().numpy(), bias.detach().cpu().numpy()


def choose_and_fit(x: Array, y: Array, val: Array, classes: int) -> tuple[Array, Array, float]:
    """Pick the penalty and temperature on ``val``, then fit on everything."""
    best = (-1.0, 0.0, 1.0)
    for penalty in (1e-6, 3e-6, 1e-5, 3e-5, 1e-4):
        weight, bias = fit_linear(x[~val], y[~val], classes, penalty)
        logits = x[val] @ weight.T + bias
        accuracy = float((logits.argmax(1) == y[val]).mean())
        if accuracy > best[0]:
            target = torch.from_numpy(y[val].astype(np.int64))
            grid = np.linspace(0.5, 3, 51)
            losses = [
                float(nn.functional.cross_entropy(torch.from_numpy(logits / t), target))
                for t in grid
            ]
            best = (accuracy, penalty, float(grid[int(np.argmin(losses))]))
    weight, bias = fit_linear(x, y, classes, best[1])
    return weight, bias, best[2]


def score(logits: Array, y: Array) -> Row:
    """Accuracy measures with a 95% bootstrap interval for plain accuracy."""
    predicted = logits.argmax(1)
    right = (predicted == y).astype(np.float64)
    rng = np.random.RandomState(SEED)
    means = [right[rng.randint(0, len(y), len(y))].mean() for _ in range(1000)]
    top5 = (np.argpartition(-logits, 5, axis=1)[:, :5] == y[:, None]).any(1).mean()
    return {
        "accuracy": right.mean(),
        "accuracy_95": np.percentile(means, [2.5, 97.5]).tolist(),
        "balanced_accuracy": balanced_accuracy_score(y, predicted),
        "macro_f1": f1_score(y, predicted, average="macro"),
        "top5": top5,
        "n_test": len(y),
    }


def calibration_error(logits: Array, y: Array, temperature: float) -> float:
    """Mean gap between stated probability and hit rate, over ten bins."""
    probs = torch.softmax(torch.from_numpy(logits / temperature), 1).numpy()
    top, right = probs.max(1), probs.argmax(1) == y
    bins = np.minimum((top * 10).astype(int), 9)
    gaps = [
        abs(top[bins == b].mean() - right[bins == b].mean()) * (bins == b).mean()
        for b in np.unique(bins)
    ]
    return float(sum(gaps))


class FusionNet(nn.Module):
    """Trained cross-attention, or a control without attention."""

    def __init__(self, classes: int, attention: bool) -> None:
        super().__init__()
        self.fusion = CrossAttentionFusion() if attention else None
        self.mlp = None if attention else nn.Sequential(nn.Linear(1536, 1536), nn.GELU())
        self.drop = nn.Dropout(0.2)
        self.out = nn.Linear(1536, classes)

    def forward(self, clip: torch.Tensor, dino: torch.Tensor, patches: torch.Tensor) -> Any:
        """Return class scores."""
        if self.fusion is not None:
            features = torch.cat([self.fusion(patches, clip), dino], 1)
        else:
            assert self.mlp is not None
            features = self.mlp(torch.cat([clip, dino], 1))
        return self.out(self.drop(features))


def train_net(
    data: Row, y: Array, train: Array, val: Array, classes: int, attention: bool, seed: int
) -> tuple[FusionNet, float]:
    """Train on ``train``, keeping the epoch that is best on ``val``."""
    torch.manual_seed(seed)
    net = FusionNet(classes, attention).to(DEVICE)
    epochs, batch = EPOCHS, 512
    optimiser = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, epochs)
    rng, best, state = np.random.RandomState(seed), -1.0, {}
    for _ in range(epochs):
        net.train()
        order = rng.permutation(train)
        for start in range(0, len(order), batch):
            index = order[start : start + batch]
            target = torch.from_numpy(y[index].astype(np.int64)).to(DEVICE)
            loss = nn.functional.cross_entropy(net(*tensors(data, index)), target)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        schedule.step()
        accuracy = float((net_logits(net, data, val).argmax(1) == y[val]).mean())
        if accuracy > best:
            best = accuracy
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    return net, best


def tensors(data: Row, index: Array) -> list[torch.Tensor]:
    """Move one batch to the device, each vector scaled to a common length."""
    clip, dino = unit(data["clip"][index]) * 27.7, unit(data["dino"][index]) * 27.7
    patches = unit(np.asarray(data["pooled"][data["row"][index]], dtype=np.float32)) * 27.7
    return [torch.from_numpy(v).to(DEVICE) for v in (clip, dino, patches)]


@torch.no_grad()
def net_logits(net: FusionNet, data: Row, index: Array) -> Array:
    """Class scores for the given rows."""
    net.eval()
    parts = [net(*tensors(data, index[i : i + 1024])).cpu() for i in range(0, len(index), 1024)]
    return torch.cat(parts).numpy()


def classification(data: Row, train: Array, test: Array, val: Array) -> tuple[Row, Row]:
    """Compare backbones and ways of combining them on the three tasks."""
    results: Row = {}
    heads: Row = {}
    inputs = {"CLIP": unit(data["clip"]), "DINOv2": unit(data["dino"]), "Joined": data["joint"]}
    for task in ("style", "genre", "artist"):
        labels, names = data[task], data["names"][task]
        keep = np.array(["nknown" not in n for n in names])
        classes = np.flatnonzero(keep & (np.bincount(labels[train], minlength=len(names)) > 0))
        lookup = np.full(len(names), -1)
        lookup[classes] = np.arange(len(classes))
        y = lookup[labels]
        tr, te = np.flatnonzero(train & (y >= 0)), np.flatnonzero(test & (y >= 0))
        rows: Row = {}
        for name, x in inputs.items():
            weight, bias, temperature = choose_and_fit(x[tr], y[tr], val[tr], len(classes))
            logits = x[te] @ weight.T + bias
            rows[f"{name}, linear"] = score(logits, y[te])
            log(task, name, rows[f"{name}, linear"]["accuracy"])
            if name == "Joined":
                rows[f"{name}, linear"]["calibration_error"] = calibration_error(
                    logits, y[te], temperature
                )
                heads |= {
                    f"{task}_labels": np.array([pretty(names[c]) for c in classes]),
                    f"{task}_weight": weight.astype(np.float16),
                    f"{task}_bias": bias.astype(np.float32),
                    f"{task}_temperature": np.float32(temperature),
                }
        shuffled = np.random.RandomState(SEED).permutation(y[tr])
        weight, bias = fit_linear(data["joint"][tr], shuffled, len(classes), 1e-4)
        rows["Shuffled labels (control)"] = score(data["joint"][te] @ weight.T + bias, y[te])
        common = np.tile(np.bincount(y[tr], minlength=len(classes)), (len(te), 1))
        rows["Most common label (control)"] = score(common.astype(np.float64), y[te])
        rows["CLIP, zero-shot text (version 0.2)"] = score(
            unit(data["clip"][te]) @ unit(data["text"][task][classes]).T, y[te]
        )
        for attention, label in ((True, "Cross-attention, trained"), (False, "MLP (control)")):
            runs = []
            for seed in range(NET_SEEDS):
                net, _ = train_net(
                    data, y, tr[~val[tr]], tr[val[tr]], len(classes), attention, seed
                )
                runs.append(score(net_logits(net, data, te), y[te]))
            rows[label] = {
                k: float(np.mean([r[k] for r in runs]))
                for k in ("accuracy", "balanced_accuracy", "macro_f1", "top5")
            } | {"accuracy_by_seed": [r["accuracy"] for r in runs], "n_test": len(te)}
            log(task, label, rows[label]["accuracy"])
        results[task] = {"classes": len(classes), "n_train": len(tr), "rows": rows}
    return results, heads


# Names the simple rule in ``pretty`` gets wrong, or that are garbled in the dataset.
SPELLINGS = {
    "Ukiyo E": "Ukiyo-e",
    "Joaqu\xe3\xadn Sorolla": "Joaquín Sorolla",
    "M.c. Escher": "M. C. Escher",
    "James Mcneill Whistler": "James McNeill Whistler",
    "Pierre Auguste Renoir": "Pierre-Auguste Renoir",
    "Henri de Toulouse Lautrec": "Henri de Toulouse-Lautrec",
    "Edward Burne Jones": "Edward Burne-Jones",
    "Sir Lawrence Alma Tadema": "Lawrence Alma-Tadema",
    "Henri Fantin Latour": "Henri Fantin-Latour",
    "Nikolay Bogdanov Belsky": "Nikolay Bogdanov-Belsky",
    "Kuzma Petrov Vodkin": "Kuzma Petrov-Vodkin",
    "Hans Holbein The Younger": "Hans Holbein the Younger",
    "Lucas Cranach The Elder": "Lucas Cranach the Elder",
}


def pretty(name: str) -> str:
    """Turn a dataset label into a readable one."""
    text = name.replace("_", " ").replace("-", " ").strip()
    text = " ".join(
        w if w in {"da", "van", "de", "der", "la"} else w[:1].upper() + w[1:] for w in text.split()
    )
    return SPELLINGS.get(text, text)


# --- Screening --------------------------------------------------------------


def mahalanobis(references: Array, vectors: Array) -> Array:
    """Distance under a Ledoit-Wolf covariance."""
    from sklearn.covariance import LedoitWolf

    return np.sqrt(np.maximum(LedoitWolf().fit(references).mahalanobis(vectors), 0))


def make_axes(joint: Array) -> tuple[Array, Array]:
    """Mean and main directions of the training pictures."""
    x = torch.from_numpy(joint).to(DEVICE)
    mean = x.mean(0)
    _, _, axes = torch.linalg.svd((x - mean)[:: max(1, len(x) // 20000)], full_matrices=False)
    return mean.cpu().numpy(), axes[:AXES].cpu().numpy()


def pick_references(rows: Array, seed: int) -> Array:
    """At most :data:`MAX_REFERENCES` works, chosen at random."""
    return np.random.RandomState(seed).permutation(rows)[:MAX_REFERENCES]


def screening(
    data: Row, train: Array, test: Array, val: Array, z: Array
) -> tuple[Row, list[Row], dict[int, Array]]:
    """Measure how well reference distances separate an artist from others."""
    artist, style, names = data["artist"], data["style"], data["names"]["artist"]
    counts = np.bincount(artist[train], minlength=len(names))
    chosen = [
        a for a in range(len(names)) if "nknown" not in names[a] and counts[a] >= MIN_TRAIN_WORKS
    ]
    known = np.isin(artist, chosen)

    spaces = {
        "Joined, 128 axes": z,
        "Joined": data["joint"],
        "CLIP": unit(data["clip"]),
        "DINOv2": unit(data["dino"]),
    }
    development: Row = {}
    pool = np.flatnonzero(val & known)
    for space, x in spaces.items():
        nearest, spread = [], []
        for a in chosen:
            refs = pick_references(np.flatnonzero(train & ~val & (artist == a)), SEED)
            own = artist[pool] == a
            if own.sum() < 3 or len(refs) < 20:
                continue
            nearest.append(roc_auc_score(~own, ReferenceSet(x[refs]).distance(x[pool])))
            if space == "Joined, 128 axes":
                spread.append(roc_auc_score(~own, mahalanobis(x[refs], x[pool])))
        development[f"{space}, nearest references"] = float(np.mean(nearest))
        if spread:
            development[f"{space}, Mahalanobis"] = float(np.mean(spread))
    log("screening development", development)

    rows: list[Row] = []
    references: dict[int, Array] = {}
    pool = np.flatnonzero(test & known)
    for a in chosen:
        refs = pick_references(np.flatnonzero(train & (artist == a)), SEED)
        references[a] = refs
        model = ReferenceSet(z[refs])
        distance, p = model.distance(z[pool]), model.p_values(z[pool])
        own = artist[pool] == a
        # Hard cases: other artists' works in the styles this artist worked in.
        shared = style[train & (artist == a)]
        main = np.flatnonzero(np.bincount(shared, minlength=100) >= 0.2 * len(shared))
        hard = ~own & np.isin(style[pool], main)
        row: Row = {
            "artist": pretty(names[a]),
            "references": len(refs),
            "own_test": int(own.sum()),
            "same_style_others": int(hard.sum()),
        }
        if own.sum() >= 5:
            row |= {
                "auc": roc_auc_score(~own, distance),
                "false_alarms": float((p[own] <= ALPHA).mean()),
                "others_flagged": float((p[~own] <= ALPHA).mean()),
            }
            if hard.sum() >= 5:
                either = own | hard
                row |= {
                    "auc_same_style": roc_auc_score(hard[either], distance[either]),
                    "same_style_flagged": float((p[hard] <= ALPHA).mean()),
                }
        rows.append(row)
    measured = [r for r in rows if "auc" in r]
    weights = np.array([r["own_test"] for r in measured], dtype=float)
    summary: Row = {
        "alpha": ALPHA,
        "artists": len(rows),
        "artists_measured": len(measured),
        "development_auc": development,
        "false_alarms_pooled": float(
            np.average([r["false_alarms"] for r in measured], weights=weights)
        ),
    }
    for key in ("auc", "auc_same_style", "false_alarms", "others_flagged", "same_style_flagged"):
        values = np.array([r[key] for r in measured if key in r])
        summary[key] = {
            "mean": values.mean(),
            "median": np.median(values),
            "lowest": values.min(),
            "highest": values.max(),
        }
    log("screening", summary["auc"], summary["auc_same_style"], summary["false_alarms_pooled"])
    return summary, rows, references


def outsiders(data: Row, test: Array, heads: Row, z: Array, references: dict[int, Array]) -> Row:
    """What happens with pictures by painters who are not in the list."""
    names = data["names"]["artist"]
    unknown = np.array(["nknown" in n for n in names])[data["artist"]]
    labels = heads["artist_labels"].tolist()
    models = {pretty(names[a]): ReferenceSet(z[r]) for a, r in references.items()}
    result: Row = {}
    for label, mask in (("not_in_list", test & unknown), ("in_list", test & ~unknown)):
        index = np.flatnonzero(mask)
        logits = data["joint"][index] @ heads["artist_weight"].astype(np.float32).T
        logits = (logits + heads["artist_bias"]) / heads["artist_temperature"]
        probs = torch.softmax(torch.from_numpy(logits), 1).numpy()
        best = probs.argmax(1)
        p = np.full(len(index), np.nan)
        for c in np.unique(best):
            if labels[c] in models:
                p[best == c] = models[labels[c]].p_values(z[index[best == c]])
        ok = ~np.isnan(p)
        result[label] = {
            "n": len(index),
            "median_probability": float(np.median(probs.max(1))),
            "fits_named_artist": float((p[ok] > ALPHA).mean()),
        }
    log("outsiders", result)
    return result


# --- Other checks -----------------------------------------------------------


def pairs(data: Row, test: Array) -> tuple[Row, Row]:
    """How similar two pictures by the same or by different artists are."""
    rng = np.random.RandomState(SEED)
    named = np.array(["nknown" not in n for n in data["names"]["artist"]])[data["artist"]]
    index = np.flatnonzero(test & named)
    artist, style = data["artist"][index], data["style"][index]
    i, j = rng.randint(0, len(index), (2, 4_000_000))
    ok = i != j
    i, j = i[ok], j[ok]
    same = artist[i] == artist[j]
    x = unit(data["joint"][index])

    def cosine(mask: Array) -> Array:
        a, b = i[mask][:200_000], j[mask][:200_000]
        return np.concatenate(
            [(x[a[k : k + 10000]] * x[b[k : k + 10000]]).sum(1) for k in range(0, len(a), 10000)]
        )

    own, other = cosine(same), cosine(~same)
    near = cosine(~same & (style[i] == style[j]))
    levels = np.linspace(0, 1, 1001)
    shipped = {
        "pairs_same": np.quantile(own, levels),
        "pairs_different": np.quantile(other, levels),
    }
    return {
        "auc_same_vs_different_artist": roc_auc_score(
            np.r_[np.ones(len(own)), np.zeros(len(other))], np.r_[own, other]
        ),
        "auc_same_artist_vs_other_artist_same_style": roc_auc_score(
            np.r_[np.ones(len(own)), np.zeros(len(near))], np.r_[own, near]
        ),
        "median_same": np.median(own),
        "median_different": np.median(other),
        "median_different_same_style": np.median(near),
    }, {k: v.astype(np.float32) for k, v in shipped.items()}


def regions(extra: Row, artist: Array) -> Row:
    """Whether the region map can tell two painters from two pictures."""
    bounds = np.r_[0, np.cumsum(extra["nt"])]
    tiles = [extra["tiles"][a:b].astype(np.float32) for a, b in pairwise(bounds)]
    usable = [i for i, t in enumerate(tiles) if len(t) >= 8]

    def separation(vectors: Array) -> tuple[int, float]:
        boxes = [(k, 0, 1, 1) for k in range(len(vectors))]
        report = map_regions(vectors, boxes, (len(vectors), 1), min_separation=0.05)
        return len(report.regions), report.separation

    single = [separation(tiles[i]) for i in usable]
    rng = np.random.RandomState(SEED)
    same: list[float] = []
    different: list[float] = []
    owner = artist[extra["idx"]]
    for i in usable:
        for kind, store in ((True, same), (False, different)):
            others = [j for j in usable if j != i and (owner[j] == owner[i]) == kind]
            if others:
                j = int(rng.choice(others))
                store.append(separation(np.r_[tiles[i][:12], tiles[j][:12]])[1])
    return {
        "single_painter_pictures": len(single),
        "split_into_several_regions": float(np.mean([n > 1 for n, _ in single])),
        "median_regions": float(np.median([n for n, _ in single])),
        "auc_two_painters_vs_same_painter": roc_auc_score(
            np.r_[np.ones(len(different)), np.zeros(len(same))], np.r_[different, same]
        ),
        "same_painter_collages": len(same),
        "two_painter_collages": len(different),
    }


EDIT_NAMES = (
    "artificial_aging",
    "style_transfer_perturbation",
    "material_anachronism",
    "composite_forgery",
)


def edits(data: Row, extra: Row, train: Array, project: Any) -> Row:
    """Share of edited pictures that become unusual for their own artist."""
    original, changed = [], []
    positions: list[int] = np.searchsorted(data["idx"], extra["idx"]).tolist()
    for k, position in enumerate(positions):
        a, group = data["artist"][position], data["group"][position]
        pool = np.flatnonzero(train & (data["artist"] == a) & (data["group"] != group))
        if len(pool) < MIN_TRAIN_WORKS:
            continue
        model = ReferenceSet(project(data["joint"][pick_references(pool, SEED)]))
        versions = project(
            join(extra["vc"][k].astype(np.float32), extra["vd"][k].astype(np.float32))
        )
        p = model.p_values(versions)
        original.append(p[0] <= ALPHA)
        changed.append(p[1:] <= ALPHA)
    flagged = np.array(changed)[~np.array(original)].reshape(-1, 4, 3)
    return {
        "pictures": len(original),
        "originals_flagged": float(np.mean(original)),
        "edits_noticed": {
            name: dict(zip(("0.3", "0.5", "0.7"), flagged[:, i].mean(0).tolist(), strict=True))
            for i, name in enumerate(EDIT_NAMES)
        },
        "edits_noticed_overall": float(flagged.mean()),
    }


# --- Orazio and Artemisia Gentileschi ---------------------------------------


def gentileschi(raw: Row) -> Row:
    """Father or daughter, holding out whole compositions."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    meta = json.loads(str(raw["meta"]))
    clip, dino = raw["clip"].astype(np.float32), raw["dino"].astype(np.float32)
    joint = join(clip, dino)
    use = np.array([m["use"] == "training" for m in meta])
    y = np.array([m["listed_artist"] == "Orazio" for m in meta]).astype(int)
    size = np.array([[np.log(m["size"][0]), np.log(m["size"][1])] for m in meta])
    group = np.unique([m["composition"] for m in meta], return_inverse=True)[1]
    index = np.flatnonzero(use)

    def out_of_fold(x: Array, target: Array, repeats: int, scale: bool = False) -> Array:
        total = np.zeros(len(index))
        for repeat in range(repeats):
            folds = StratifiedGroupKFold(5, shuffle=True, random_state=repeat)
            for tr, te in folds.split(index, target, group[index]):
                model: Any = LogisticRegression(C=10, class_weight="balanced", max_iter=2000)
                if scale:
                    model = make_pipeline(StandardScaler(), model)
                model.fit(x[index[tr]], target[tr])
                total[te] += model.predict_proba(x[index[te]])[:, 1]
        return total / repeats

    target = y[index]
    groups = group[index]
    rows: Row = {}
    for name, x, scale in (
        ("Joined", joint, False),
        ("CLIP", unit(clip), False),
        ("DINOv2", unit(dino), False),
        ("Image size only (control)", size, True),
    ):
        p = out_of_fold(x, target, 20, scale)
        rng = np.random.RandomState(SEED)
        members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
        boot = []
        for _ in range(1000):
            pick = np.concatenate([members[g] for g in rng.randint(0, len(members), len(members))])
            if len(set(target[pick])) == 2:
                boot.append(
                    (
                        balanced_accuracy_score(target[pick], p[pick] > 0.5),
                        roc_auc_score(target[pick], p[pick]),
                    )
                )
        rows[name] = {
            "balanced_accuracy": balanced_accuracy_score(target, p > 0.5),
            "balanced_accuracy_95": np.percentile([b[0] for b in boot], [2.5, 97.5]).tolist(),
            "auc": roc_auc_score(target, p),
            "auc_95": np.percentile([b[1] for b in boot], [2.5, 97.5]).tolist(),
        }
        log("gentileschi", name, rows[name]["balanced_accuracy"], rows[name]["auc"])
    # Shuffle labels between compositions, not between copies of one composition.
    actual = roc_auc_score(target, out_of_fold(joint, target, 1))
    rng, null = np.random.RandomState(SEED), []
    label_of = {g: target[groups == g][0] for g in np.unique(groups)}
    for _ in range(200):
        shuffled = dict(zip(label_of, rng.permutation(list(label_of.values())), strict=True))
        fake = np.array([shuffled[g] for g in groups])
        if 5 <= fake.sum() <= len(fake) - 5:
            null.append(roc_auc_score(fake, out_of_fold(joint, fake, 1)))
    rows["Joined"]["permutation_p"] = (1 + sum(n >= actual for n in null)) / (len(null) + 1)

    screens = {}
    for name, code in (("Orazio", 1), ("Artemisia", 0)):
        own = index[target == code]
        other = index[target != code]
        flagged = []
        for i in own:
            rest = own[group[own] != group[i]]
            flagged.append(ReferenceSet(joint[rest]).p_values(joint[i][None])[0] <= ALPHA)
        model = ReferenceSet(joint[own])
        screens[name] = {
            "references": len(own),
            "own_works_flagged": float(np.mean(flagged)),
            "works_by_the_other_flagged": float((model.p_values(joint[other]) <= ALPHA).mean()),
        }

    dated = [(i, year(meta[i]["date"])) for i in index]
    dates: Row = {}
    for name, code in (("Orazio", 1), ("Artemisia", 0)):
        works = [(i, d) for i, d in dated if d is not None and y[i] == code]
        if len(works) >= 10:
            model_ = DateModel(
                [Embedding(clip[i], dino[i]) for i, _ in works],
                [float(d) for _, d in works if d is not None],
            )
            estimate = model_.predict(Embedding(clip[works[0][0]], dino[works[0][0]]))
            dates[name] = {
                "works": len(works),
                "typical_error_years": estimate.typical_error,
                "always_average_error_years": estimate.baseline_error,
                "informative": bool(estimate.is_informative),
            }
    return {
        "works": {"Artemisia": int((target == 0).sum()), "Orazio": int(target.sum())},
        "compositions": len(np.unique(groups)),
        "rows": rows,
        "screening": screens,
        "dating": dates,
    }


def year(text: str) -> float | None:
    """Middle of the years named in a date such as ``1638-1639``."""
    import re

    found = [int(v) for v in re.findall(r"1[56]\d\d", text)]
    return sum(found) / len(found) if found else None


# --- Main -------------------------------------------------------------------


def main(source: Path, target: Path) -> None:
    """Run everything and write the results."""
    target.mkdir(parents=True, exist_ok=True)
    results: Row = {"gentileschi": gentileschi(dict(np.load(source / "gent.npz")))}
    raw, names = (
        dict(np.load(source / "wikiart.npz")),
        json.loads((source / "names.json").read_text()),
    )
    data: Row = {k: raw[k].astype(np.float32) for k in ("clip", "dino")}
    data |= {
        "idx": raw["idx"],
        "names": names,
        "text": dict(np.load(source / "text.npz")),
        "pooled": np.load(source / "pooled.npy"),
        "row": np.arange(len(raw["idx"])),
    }
    data |= {t: raw["lab"][:, i].astype(int) for i, t in enumerate(("artist", "style", "genre"))}
    data["joint"] = join(data["clip"], data["dino"])
    group = duplicate_groups(data["joint"], raw["sha"])
    data["group"] = group
    test = grouped_split(group, 0.2, SEED)
    train = ~test
    val = train & grouped_split(group, 0.15, SEED + 1)
    unknown = np.array(["nknown" in n for n in names["artist"]])[data["artist"]]
    results["data"] = {
        "dataset": "huggan/wikiart",
        "pictures": len(group),
        "pictures_with_a_near_duplicate": int((np.bincount(group)[group] > 1).sum()),
        "train": int(train.sum()),
        "test": int(test.sum()),
        "unknown_artist": int(unknown.sum()),
        "named_artist": int((~unknown).sum()),
        "seed": SEED,
    }
    log(results["data"])

    if "old" in raw:  # CLIP vectors made with the colours version 0.2 used
        old, position = raw["old"].astype(np.float32), np.searchsorted(raw["idx"], raw["oldidx"])
        text = unit(data["text"]["style"])
        truth = data["style"][position]
        results["clip_normalisation"] = {
            "pictures": len(old),
            "zero_shot_style_accuracy_wrong_colours_v0_2": float(
                ((unit(old) @ text.T).argmax(1) == truth).mean()
            ),
            "zero_shot_style_accuracy_right_colours": float(
                ((unit(data["clip"][position]) @ text.T).argmax(1) == truth).mean()
            ),
        }

    mean, axes = make_axes(data["joint"][train])

    def project(joint: Array) -> Array:
        return (joint - mean) @ axes.T

    z = project(data["joint"])
    results["screening"], by_artist, references = screening(data, train, test, val, z)
    results["pairs"], pair_levels = pairs(data, test)
    extra = dict(np.load(source / "extra.npz"))
    results["regions"] = regions(extra, artist_by_index(data, unknown))
    results["edits"] = edits(data, extra, train, project)
    log("regions", results["regions"], "edits", results["edits"])
    (target / "partial.json").write_text(json.dumps(rounded(results), indent=2))

    results["classification"], heads = classification(data, train, test, val)
    results["painters_outside_the_list"] = outsiders(data, test, heads, z, references)

    np.savez_compressed(target / "classifiers.npz", **heads, **pair_levels)
    order = list(references)
    np.savez_compressed(
        target / "references.npz",
        mean=mean.astype(np.float32),
        axes=axes.astype(np.float16),
        vectors=np.concatenate([z[references[a]] for a in order]).astype(np.float16),
        owner=np.repeat(np.arange(len(order)), [len(references[a]) for a in order]).astype(
            np.int16
        ),
        artists=np.array([pretty(names["artist"][a]) for a in order]),
    )
    fields = [
        "artist",
        "references",
        "own_test",
        "same_style_others",
        "auc",
        "auc_same_style",
        "false_alarms",
        "others_flagged",
        "same_style_flagged",
    ]
    with (target / "screening_by_artist.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rounded(row) for row in by_artist)
    (target / "results.json").write_text(json.dumps(rounded(results), indent=2) + "\n")
    log("done")


def artist_by_index(data: Row, unknown: Array) -> Array:
    """Artist of each picture, addressed by its position in the dataset."""
    artist = np.full(int(data["idx"].max()) + 1, -1)
    artist[data["idx"]] = np.where(unknown, -1, data["artist"])
    return artist


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
