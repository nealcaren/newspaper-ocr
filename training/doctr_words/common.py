"""Shared pieces of the docTR fine-tuning recipe: newsprint augmentation, export, seeding.

Pinned to python-doctr 1.2.0 (the version on Longleaf); the scripts use its model zoo and losses, not the
references/ training scripts, so nothing outside the pip package is needed.
"""
from __future__ import annotations

import io
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

DOCTR_VERSION = "1.2.0"


def check_doctr():
    import doctr
    if doctr.__version__ != DOCTR_VERSION:
        raise SystemExit(f"this recipe is pinned to python-doctr {DOCTR_VERSION}; found {doctr.__version__}")


def seed_all(seed: int):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def newsprint(img: Image.Image, rnd: random.Random, strength: float = 1.0) -> Image.Image:
    """Photometric augmentation for 19th-century newsprint scans (no geometry: boxes are untouched).

    Contrast and brightness (faded or heavy inking), gamma, blur (soft focus, microfilm generations), JPEG
    artefacts, bleed-through (a faint mirrored copy of the page), sepia/grey cast, and grain."""
    s = strength
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    if rnd.random() < 0.8 * s:                                  # contrast / brightness
        c, b = rnd.uniform(0.6, 1.3), rnd.uniform(-0.12, 0.12)
        arr = (arr - 0.5) * c + 0.5 + b
    if rnd.random() < 0.4 * s:                                  # gamma: thin or heavy strokes
        arr = np.clip(arr, 0, 1) ** rnd.uniform(0.7, 1.5)
    if rnd.random() < 0.25 * s:                                 # bleed-through from the reverse side
        ghost = arr[:, ::-1] if rnd.random() < 0.5 else arr[::-1]
        a = rnd.uniform(0.04, 0.15)
        arr = arr * (1 - a) + np.minimum(arr, ghost) * a
    if rnd.random() < 0.3 * s:                                  # paper cast
        tint = np.array([rnd.uniform(0.9, 1.0), rnd.uniform(0.85, 1.0), rnd.uniform(0.75, 1.0)], np.float32)
        arr = arr * tint
    if rnd.random() < 0.3 * s:                                  # grain
        arr = arr + np.random.default_rng(rnd.randrange(1 << 30)).normal(0, rnd.uniform(0.01, 0.05), arr.shape)
    out = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))
    if rnd.random() < 0.3 * s:
        out = out.filter(ImageFilter.GaussianBlur(rnd.uniform(0.3, 1.2)))
    if rnd.random() < 0.3 * s:                                  # JPEG artefacts
        buf = io.BytesIO()
        out.save(buf, "JPEG", quality=rnd.randint(25, 80))
        out = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    if rnd.random() < 0.2 * s:
        out = out.convert("L").convert("RGB")
    return out


def to_tensor(img: Image.Image, mean, std):
    import torch
    t = torch.from_numpy(np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)
    return (t - torch.tensor(mean).view(3, 1, 1)) / torch.tensor(std).view(3, 1, 1)


def save_hub(model, arch: str, task: str, out: Path, **meta):
    """Save in docTR's Hub format (config.json + pytorch_model.bin), which newspaper-ocr's DoctrWords loads
    from a local directory or hf:user/repo.  *meta* (data, epochs, metrics) goes in training.json beside it."""
    import torch
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "pytorch_model.bin")
    cfg = {k: v for k, v in model.cfg.items() if k != "url"}
    cfg.update(arch=arch, task=task)
    (out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    if meta:
        (out / "training.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str))
