"""Color dataset helpers for recovery evaluation."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image

DATA_ROOT = Path(os.environ.get("DATA_ROOT", "<DATA_ROOT>"))
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(folder: Path, recursive: bool = True) -> list[Path]:
    folder = Path(folder)
    if recursive:
        files = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in EXTS]
    else:
        files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTS]

    def key(p: Path):
        try:
            return (0, int(p.stem))
        except ValueError:
            return (1, str(p).lower())

    return sorted(files, key=key)


def center_crop_resize(im: Image.Image, size: int) -> Image.Image:
    w, h = im.size
    s = min(w, h)
    left = (w - s) // 2
    top = (h - s) // 2
    im = im.crop((left, top, left + s, top + s))
    if im.size != (size, size):
        im = im.resize((size, size), Image.Resampling.LANCZOS)
    return im


def load_from_list(files: list[Path], start: int, n: int, size: int = 256) -> tuple[np.ndarray, list[str]]:
    chunk = files[start : start + n]
    if len(chunk) < n:
        raise ValueError(f"need {n} images from index {start}, got {len(chunk)} (total {len(files)})")
    imgs = []
    for p in chunk:
        im = center_crop_resize(Image.open(p).convert("RGB"), size)
        imgs.append(np.asarray(im).astype(np.float64) / 255.0)
    return np.stack(imgs, 0), [str(p) for p in chunk]


# name -> root folder(s). Multiple roots are concatenated (e.g. DIV2K train+valid).
DATASETS: dict[str, dict] = {
    "CelebA-HQ": {
        "roots": [DATA_ROOT / "CelebA-HQ-img"],
        "recursive": False,
        "note": "30k face HQ",
    },
    "COCO": {
        "roots": [DATA_ROOT / "coco_rgb" / "train"],
        "recursive": False,
        "note": "COCO RGB train (~25k)",
    },
    "DIV2K": {
        "roots": [
            DATA_ROOT / "DIV2K_data" / "DIV2K_train_HR",
            DATA_ROOT / "DIV2K_data" / "DIV2K_valid_HR",
        ],
        "recursive": False,
        "note": "DIV2K HR train+valid (~900)",
    },
    "VOC2012": {
        "roots": [DATA_ROOT / "VOC2012"],
        "recursive": False,
        "note": "Pascal VOC2012 (~27k)",
    },
    "VOC2007": {
        "roots": [DATA_ROOT / "VOC2007" / "VOC2007_test" / "JPEGImages"],
        "recursive": False,
        "note": "Pascal VOC2007 test JPEGImages",
    },
}


def resolve_dataset(name: str) -> list[Path]:
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name}, choose from {list(DATASETS)}")
    spec = DATASETS[name]
    files: list[Path] = []
    for root in spec["roots"]:
        root = Path(root)
        if not root.exists():
            raise FileNotFoundError(root)
        files.extend(list_images(root, recursive=bool(spec.get("recursive", True))))
    # de-dup while keeping order
    seen = set()
    uniq = []
    for p in files:
        sp = str(p.resolve())
        if sp not in seen:
            seen.add(sp)
            uniq.append(p)
    if len(uniq) < 48:
        raise RuntimeError(f"{name}: only {len(uniq)} images, too few")
    return uniq
