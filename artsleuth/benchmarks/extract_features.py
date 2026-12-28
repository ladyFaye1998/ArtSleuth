"""Embed WikiArt and the Gentileschi paintings for ``evaluate.py``.

Usage::

    python -m artsleuth.benchmarks.extract_features GENTILESCHI_REPO OUTPUT_DIR

``GENTILESCHI_REPO`` is a checkout of
``ladyFaye1998/The-Gentileschi-Debate-Through-Machine-Eyes``. The script streams
81,444 pictures (about 34 GB), one file at a time, and writes about 2.5 GB. It
needs a GPU and takes a few hours.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import multiprocessing
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from artsleuth.config import AnalysisConfig, BackboneType
from artsleuth.core.adversarial import EDITS, ForgerySimulator
from artsleuth.models.backbones import load_backbone
from artsleuth.preprocessing.patches import extract_patches
from artsleuth.preprocessing.transforms import prepare_for_backbone

DATASET = "huggan/wikiart"
LABELS = Path(__file__).with_name("labels.json")
DEVICE = AnalysisConfig().resolve_device()
PROMPTS = {
    "style": "a painting in the {} style",
    "genre": "a {} painting",
    "artist": "a painting by {}",
}
Array = np.ndarray


def inputs(image: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare one picture for CLIP and DINOv2."""
    return (
        prepare_for_backbone(image, BackboneType.CLIP),
        prepare_for_backbone(image, BackboneType.DINO_V2),
    )


def decode(data: bytes) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int], str]:
    """Read one stored picture."""
    image = Image.open(io.BytesIO(data))
    return *inputs(image.convert("RGB")), image.size, hashlib.sha1(data).hexdigest()[:16]


def tiles(image: Image.Image) -> list[torch.Tensor]:
    """Grid patches of a picture, prepared for DINOv2 at 224 pixels."""
    from torchvision.transforms import functional as tf

    from artsleuth.preprocessing.transforms import NORMALISATION

    mean, std = NORMALISATION["dinov2"]
    patches = extract_patches(image, strategy="grid", max_resolution=1024)
    return [tf.normalize(tf.to_tensor(p.image), list(mean), list(std)) for p in patches]


@torch.inference_mode()
def clip_vectors(batch: list[torch.Tensor]) -> Array:
    """CLIP image vectors."""
    model = load_backbone(BackboneType.CLIP, device=DEVICE)
    return model(torch.stack(batch).to(DEVICE)).cpu().numpy().astype(np.float16)


@torch.inference_mode()
def dino_vectors(batch: list[torch.Tensor], pool: bool = False) -> tuple[Array, Array | None]:
    """DINOv2 class tokens, and patch tokens averaged to a 4 by 4 grid."""
    model: Any = load_backbone(BackboneType.DINO_V2, device=DEVICE).model
    tokens, pooled = [], []
    for start in range(0, len(batch), 32):
        x = torch.stack(batch[start : start + 32]).to(DEVICE)
        hidden = model(pixel_values=x).last_hidden_state.float()
        tokens.append(hidden[:, 0].cpu().numpy())
        if pool:
            side = int((hidden.shape[1] - 1) ** 0.5)
            grid = hidden[:, 1:].transpose(1, 2).reshape(len(hidden), -1, side, side)
            small = torch.nn.functional.adaptive_avg_pool2d(grid, 4).flatten(2).transpose(1, 2)
            pooled.append(small.cpu().numpy().astype(np.float16))
    return np.concatenate(tokens).astype(np.float16), np.concatenate(pooled) if pool else None


def gentileschi(repo: Path, target: Path) -> None:
    """Embed the works in the corrected Gentileschi list."""
    with (repo / "data" / "gentileschi_paintings.csv").open(encoding="utf-8") as handle:
        works = [r for r in csv.DictReader(handle) if r["use"] != "excluded"]
    images = []
    for work in works:
        image = Image.open(repo / work["image"]).convert("RGB")
        if work["crop"]:
            left, top, right, bottom = map(float, work["crop"].split())
            w, h = image.size
            image = image.crop((int(left * w), int(top * h), int(right * w), int(bottom * h)))
        images.append(image)
    prepared = [inputs(image) for image in images]
    np.savez(
        target / "gent.npz",
        clip=np.concatenate([clip_vectors([c]) for c, _ in prepared]),
        dino=dino_vectors([d for _, d in prepared])[0],
        meta=json.dumps([{**w, "size": i.size} for w, i in zip(works, images, strict=True)]),
    )


def wikiart(target: Path) -> None:
    """Embed WikiArt one parquet file at a time."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    files = HfApi().list_repo_files(DATASET, repo_type="dataset")
    files = sorted(f for f in files if f.endswith(".parquet"))
    main: dict[str, list[Any]] = {k: [] for k in ("clip", "dino", "pooled", "lab", "size", "sha")}
    extra: dict[str, list[Any]] = {k: [] for k in ("tiles", "nt", "vc", "vd", "idx")}
    names = json.loads(LABELS.read_text(encoding="utf-8"))
    save_text(names, target)
    rng, position = np.random.RandomState(42), 0
    # Spawned workers must not touch the GPU, so only decoding happens there.
    pool = multiprocessing.get_context("spawn").Pool(os.cpu_count())
    for file in files:
        path = hf_hub_download(DATASET, file, repo_type="dataset", local_dir=target / "download")
        table = pq.ParquetFile(path)
        unknown = next(i for i, n in enumerate(names["artist"]) if "nknown" in n)
        sampled: list[tuple[int, bytes]] = []
        for batch in table.iter_batches(batch_size=256):
            rows = batch.to_pydict()
            data = [v["bytes"] for v in rows["image"]]
            ready = pool.map(decode, data, chunksize=8)
            main["clip"].append(clip_vectors([r[0] for r in ready]))
            dino, pooled = dino_vectors([r[1] for r in ready], pool=True)
            main["dino"].append(dino)
            main["pooled"].append(pooled)
            main["lab"].append(np.stack([rows[k] for k in ("artist", "style", "genre")], 1))
            main["size"].append(np.array([r[2] for r in ready]))
            main["sha"] += [r[3] for r in ready]
            usable = [
                i for i, r in enumerate(ready) if rows["artist"][i] != unknown and min(r[2]) >= 500
            ]
            if usable and len(sampled) < 3:
                pick = int(rng.choice(usable))
                sampled.append((position + pick, data[pick]))
            position += len(data)
        for index, data_ in sampled:
            add_extra(extra, index, Image.open(io.BytesIO(data_)).convert("RGB"))
        os.remove(path)
        print(file, position, flush=True)
    joined: dict[str, Any] = {k: np.concatenate(v) for k, v in main.items() if k != "sha"}
    np.save(target / "pooled.npy", joined.pop("pooled"))
    np.savez(target / "wikiart.npz", **joined, sha=np.array(main["sha"]), idx=np.arange(position))
    np.savez(
        target / "extra.npz",
        tiles=np.concatenate(extra["tiles"]),
        vc=np.stack(extra["vc"]),
        vd=np.stack(extra["vd"]),
        nt=extra["nt"],
        idx=extra["idx"],
    )


def add_extra(extra: dict[str, list[Any]], index: int, image: Image.Image) -> None:
    """Embed the patches and the edited versions of one picture."""
    patches = tiles(image)
    image.thumbnail((768, 768))
    simulator = ForgerySimulator(random_state=index)
    versions = [inputs(image)]
    versions += [inputs(simulator.apply(e, image, s)) for e in EDITS for s in (0.3, 0.5, 0.7)]
    extra["idx"].append(index)
    extra["nt"].append(len(patches))
    extra["tiles"].append(dino_vectors(patches)[0])
    extra["vc"].append(clip_vectors([c for c, _ in versions]))
    extra["vd"].append(dino_vectors([d for _, d in versions])[0])


def save_text(names: dict[str, list[str]], target: Path) -> None:
    """Embed the label names for the zero-shot comparison."""
    clip: Any = load_backbone(BackboneType.CLIP, device=DEVICE)
    vectors = {
        task: clip.encode_text(
            [PROMPTS[task].format(n.replace("_", " ").replace("-", " ")) for n in labels]
        )
        .cpu()
        .numpy()
        for task, labels in names.items()
    }
    np.savez(target / "text.npz", **vectors)
    (target / "names.json").write_text(json.dumps(names))


if __name__ == "__main__":
    output = Path(sys.argv[2])
    output.mkdir(parents=True, exist_ok=True)
    gentileschi(Path(sys.argv[1]), output)
    wikiart(output)
