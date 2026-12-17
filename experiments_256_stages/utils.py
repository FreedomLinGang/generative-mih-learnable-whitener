"""Shared utils for 256-stage experiments."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def psnr(a: np.ndarray, b: np.ndarray, data_range: float = 1.0) -> float:
    m = mse(a, b)
    if m <= 1e-12:
        return 99.0
    return float(10.0 * np.log10((data_range**2) / m))


def save_image(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.clip(arr, 0.0, 1.0)
    Image.fromarray((x * 255.0).astype(np.uint8)).save(path)


def save_json(obj: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def hstack_images(arrays: List[np.ndarray]) -> np.ndarray:
    return np.concatenate([np.clip(a, 0, 1) for a in arrays], axis=1)


def capacity_n(image_size: int, vae_scale: int, latent_ch: int, cover_ch: int = 3) -> int:
    hs = image_size // vae_scale
    num = image_size * image_size * cover_ch
    den = hs * hs * latent_ch
    if num % den != 0:
        raise ValueError(f"capacity mismatch {num} vs {den}")
    return num // den


def _list_files(folder: Path, start: int, n: int) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    files = [p for p in folder.iterdir() if p.suffix.lower() in exts]

    def key(p: Path):
        try:
            return (0, int(p.stem))
        except ValueError:
            return (1, p.name)

    files = sorted(files, key=key)
    files = files[start : start + n]
    if len(files) < n:
        raise ValueError(f"need {n} images in {folder}, got {len(files)}")
    return files


def _center_crop_resize(im: Image.Image, size: int) -> Image.Image:
    w, h = im.size
    s = min(w, h)
    left = (w - s) // 2
    top = (h - s) // 2
    im = im.crop((left, top, left + s, top + s))
    if im.size != (size, size):
        im = im.resize((size, size), Image.Resampling.LANCZOS)
    return im


def load_images(folder: Path | str, n: int, size: int = 256, start: int = 0) -> Tuple[np.ndarray, List[str]]:
    folder = Path(folder)
    files = _list_files(folder, start, n)
    imgs = []
    for p in files:
        im = _center_crop_resize(Image.open(p).convert("RGB"), size)
        imgs.append(np.asarray(im).astype(np.float64) / 255.0)
    return np.stack(imgs, 0), [str(p) for p in files]


def keyed_gaussian(shape, key: int) -> np.ndarray:
    return np.random.default_rng(key).standard_normal(shape).astype(np.float64)


def random_orthogonal(n: int, key: int) -> np.ndarray:
    rng = np.random.default_rng(key)
    a = rng.standard_normal((n, n))
    q, _ = np.linalg.qr(a)
    s = np.sign(np.diag(q))
    s[s == 0] = 1
    return (q * s).astype(np.float64)
