"""Shared utilities: metrics, IO, mock VAE / diffusion, reversible maps."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Metrics / IO
# ---------------------------------------------------------------------------

def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def psnr(a: np.ndarray, b: np.ndarray, data_range: float = 1.0) -> float:
    m = mse(a, b)
    if m <= 1e-12:
        return 99.0
    return float(10.0 * np.log10((data_range ** 2) / m))


def save_image(arr: np.ndarray, path: Path) -> None:
    """arr in [0,1], HWC."""
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.clip(arr, 0.0, 1.0)
    Image.fromarray((x * 255.0).astype(np.uint8)).save(path)


def save_json(obj: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def make_synthetic_images(
    n: int,
    size: int = 64,
    seed: int = 0,
) -> np.ndarray:
    """Return (N,H,W,3) in [0,1] with distinct spatial patterns."""
    rng = np.random.default_rng(seed)
    imgs = []
    yy, xx = np.mgrid[0:size, 0:size]
    for i in range(n):
        base = rng.random((size, size, 3)) * 0.15
        cx, cy = size * (0.2 + 0.6 * ((i * 37) % 100) / 100.0), size * (0.3 + 0.4 * ((i * 53) % 100) / 100.0)
        blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (size * 0.12) ** 2))
        color = rng.random(3)
        img = base + blob[..., None] * color
        # stripes for uniqueness
        img[..., i % 3] += 0.25 * ((xx + i * 3) % 8 < 4)
        imgs.append(np.clip(img, 0, 1))
    return np.stack(imgs, axis=0)


def _list_image_files(folder: Path, start_index: int, n: int) -> list:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    files = [p for p in folder.iterdir() if p.suffix.lower() in exts]

    def _key(p: Path):
        try:
            return (0, int(p.stem))
        except ValueError:
            return (1, p.name)

    files = sorted(files, key=_key)
    if not files:
        raise FileNotFoundError(f"no images in {folder}")
    files = files[start_index : start_index + n]
    if len(files) < n:
        raise ValueError(f"need {n} images, found {len(files)} from index {start_index}")
    return files


def _center_crop(im: Image.Image, size: int) -> Image.Image:
    w, h = im.size
    if w < size or h < size:
        # pad short side then crop (keeps native resolution when possible)
        scale = max(size / w, size / h)
        nw, nh = int(np.ceil(w * scale)), int(np.ceil(h * scale))
        im = im.resize((nw, nh), Image.Resampling.LANCZOS)
        w, h = im.size
    left = (w - size) // 2
    top = (h - size) // 2
    return im.crop((left, top, left + size, top + size))


def load_folder_images(
    folder: Path | str,
    n: int = 4,
    size: int = 128,
    start_index: int = 0,
    mode: str = "resize",
) -> Tuple[np.ndarray, list]:
    """
    Load first n images from folder (sorted by numeric stem if possible).
    mode:
      - "resize": Lanczos resize to (size, size)
      - "crop":   center crop to (size, size) without downscaling the whole image
    Returns (N,H,W,3) float in [0,1] and list of source paths.
    """
    folder = Path(folder)
    files = _list_image_files(folder, start_index, n)
    imgs = []
    for p in files:
        im = Image.open(p).convert("RGB")
        if mode == "crop":
            im = _center_crop(im, size)
        elif mode == "resize":
            im = im.resize((size, size), Image.Resampling.LANCZOS)
        else:
            raise ValueError(f"unknown mode: {mode}")
        imgs.append(np.asarray(im).astype(np.float64) / 255.0)
    return np.stack(imgs, axis=0), [str(p) for p in files]


def hstack_images(arrays: list) -> np.ndarray:
    return np.concatenate([np.clip(a, 0, 1) for a in arrays], axis=1)


# ---------------------------------------------------------------------------
# Mock VAE: spatial 8x downsample, 4 channels (exactly invertible up to resize)
# ---------------------------------------------------------------------------

class MockVAE:
    """Lightweight stand-in for SD1.5 VAE geometry: H/8 x W/8 x 4."""

    def __init__(self, scale: int = 8, latent_ch: int = 4):
        self.scale = scale
        self.latent_ch = latent_ch

    def encode(self, images: np.ndarray) -> np.ndarray:
        """images: (N,H,W,3) or (H,W,3) -> latent (..., h, w, 4)."""
        single = images.ndim == 3
        if single:
            images = images[None]
        n, h, w, _ = images.shape
        assert h % self.scale == 0 and w % self.scale == 0
        hs, ws = h // self.scale, w // self.scale
        # average pool RGB then lift to 4ch with fixed linear map (invertible on 3-of-4)
        pooled = images.reshape(n, hs, self.scale, ws, self.scale, 3).mean(axis=(2, 4))
        # map RGB->4 with padded channel; store mean in ch3 for better recon cue
        w_rgb = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1 / 3, 1 / 3, 1 / 3],
            ],
            dtype=np.float64,
        )
        lat = pooled @ w_rgb.T
        # center like SD latents
        lat = (lat - 0.5) * 2.0
        return lat[0] if single else lat

    def decode(self, latents: np.ndarray) -> np.ndarray:
        single = latents.ndim == 3
        if single:
            latents = latents[None]
        n, hs, ws, c = latents.shape
        assert c == self.latent_ch
        x = latents / 2.0 + 0.5
        rgb = np.clip(x[..., :3], 0.0, 1.0)
        # Lanczos upsample (better preview than nearest-block)
        out = []
        th, tw = hs * self.scale, ws * self.scale
        for i in range(n):
            pil = Image.fromarray((rgb[i] * 255.0).astype(np.uint8))
            pil = pil.resize((tw, th), Image.Resampling.LANCZOS)
            out.append(np.asarray(pil).astype(np.float64) / 255.0)
        imgs = np.stack(out, axis=0)
        return imgs[0] if single else imgs


# ---------------------------------------------------------------------------
# Exact invertible toy diffusion in latent space (affine VP schedule)
# ---------------------------------------------------------------------------

class InvertibleLatentDiffusion:
    """
    x_t = a_t * x_0 + b_t * eps, with known eps regenerated from key for demo,
    OR treat z as x_T and run reverse to x_0 (generation), forward to x_T (inversion).

    Generation: start from z ~ N(0,I) as x_T, reverse to x_0.
    Inversion:  start from x_0, forward to x_T (=z).
    Exact with same schedule (no neural score) — for pipeline validation.
    """

    def __init__(self, steps: int = 20, seed_eps: int = 1234):
        self.steps = steps
        # linear beta schedule in [1e-4, 2e-2]
        betas = np.linspace(1e-4, 2e-2, steps, dtype=np.float64)
        alphas = 1.0 - betas
        self.alpha_bar = np.cumprod(alphas)
        self.seed_eps = seed_eps

    def _ab(self, t: int) -> Tuple[float, float]:
        ab = float(self.alpha_bar[t])
        return np.sqrt(ab), np.sqrt(1.0 - ab)

    def generate_from_noise(self, z: np.ndarray, cover_signal: np.ndarray | None = None) -> np.ndarray:
        """
        Map noise z -> latent x0.
        For a deterministic bijective demo without a trained score network:
          x0 = (z - b_T * eps_aux) / a_T   is not used;
        Instead we define the generative map as an invertible residual:
          x0 = tanh(z) scaled + optional cover prior.
        To keep exact invertibility matching inversion(), we use:
          x_t chain with FIXED auxiliary eps from seed (same both ways).
        Actually simplest exact bijection used here:
          x0 = z  (identity) composed with optional cover blend OUTSIDE.
        Better: use VP forward as inversion and reverse as generation with same eps=0
        (deterministic DDIM with eta=0 and score of isotropic Gaussian prior).

        Deterministic DDIM for Gaussian prior score s(x,t)= -x / sigma:
          reduces to x0 = z / something ... 

        We implement exact:
          x0 = (z - sqrt(1-ab)*e) / sqrt(ab)  with e drawn from key and STORED path
        For stego, e must be recoverable: set e = keyed PRNG(shape), known at both ends.
        Then z = sqrt(ab)*x0 + sqrt(1-ab)*e  is the "noise payload carrier" mix.

        Scheme A uses: pack B into z_payload, then
          x0 = decode_map(z_payload) via reverse with e=0: x0 = z / 1  after we define
          generation: x0 = z   (carrier latent IS the payload-shaped gaussian mapped)
        and "cover look" comes from decode VAE of a cover-conditioned transform:

        Practical prototype choice (documented):
          x0 = alpha * cover_prior + beta * reshape_util(z)
          with alpha^2+beta^2 style energy — still need invertibility.

        FINAL prototype (clear + exact):
          Treat g: z -> x0 as  x0 = M_cover + s * z, where M_cover is a fixed
          cover latent from prompt seed, s scalar. Inversion: z = (x0 - M_cover)/s.
        """
        raise NotImplementedError

    def generate(self, z: np.ndarray, cover_prior: np.ndarray, scale: float = 0.35) -> np.ndarray:
        """x0 = cover_prior + scale * z  (exact invertible)."""
        return cover_prior + scale * z

    def invert(self, x0: np.ndarray, cover_prior: np.ndarray, scale: float = 0.35) -> np.ndarray:
        return (x0 - cover_prior) / scale


def keyed_gaussian(shape: Tuple[int, ...], key: int) -> np.ndarray:
    rng = np.random.default_rng(key)
    return rng.standard_normal(shape).astype(np.float64)


def random_orthogonal(n: int, key: int) -> np.ndarray:
    rng = np.random.default_rng(key)
    a = rng.standard_normal((n, n))
    q, _ = np.linalg.qr(a)
    # fix sign for determinism
    s = np.sign(np.diag(q))
    s[s == 0] = 1
    q = q * s
    return q.astype(np.float64)
