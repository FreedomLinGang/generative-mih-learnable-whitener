"""Scheme C: VAE pack (N=48) -> f1 Gaussianize -> f2 pixel generate (exact mock)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from common import MockVAE, keyed_gaussian, random_orthogonal


def capacity_n_secrets(
    image_size: int,
    vae_scale: int = 8,
    latent_ch: int = 4,
    cover_ch: int = 3,
) -> int:
    """N such that N * (H/f)*(W/f)*C_lat == H*W*cover_ch (SD1.5/XL geometry => 48)."""
    hs = image_size // vae_scale
    num = image_size * image_size * cover_ch
    den = hs * hs * latent_ch
    if num % den != 0:
        raise ValueError(f"size mismatch: {num} not divisible by {den}")
    return num // den


@dataclass
class SchemeCConfig:
    image_size: int = 64  # demo; same packing ratio as 512
    vae_scale: int = 8
    latent_ch: int = 4
    cover_ch: int = 3
    key: int = 20260728
    cover_key: int = 13
    # f1 block size for keyed orthogonal (full D×D orthogonal is too large)
    ortho_block: int = 256
    # f2: y = sigmoid(cover + gen_scale * z); exact on float open-(0,1)
    gen_scale: float = 0.85
    # optional int8 on packed P before f1 (robustness ablation; None = full float)
    quant_bits: int | None = None
    lat_clip: float = 3.0

    @property
    def n_secrets(self) -> int:
        return capacity_n_secrets(
            self.image_size, self.vae_scale, self.latent_ch, self.cover_ch
        )


# ---------------------------------------------------------------------------
# Spatial mosaic pack: each latent (h,w,4) -> 16×16 block in one RGB plane
# For image_size=64, h=w=8: 16×16 blocks, 4×4 grid × 3 ch = 48 slots.
# ---------------------------------------------------------------------------

def pack_latents_mosaic(lats: np.ndarray, cover_hw: int) -> np.ndarray:
    """(N,h,w,4) -> (H,W,3) with contiguous  (2h x 2w) blocks; N must be 16*3=48 when H=8h."""
    n, h, w, c = lats.shape
    assert c == 4 and h == w
    block = 2 * h
    assert cover_hw % block == 0
    grid = cover_hw // block
    slots_per_ch = grid * grid
    assert n == slots_per_ch * 3, f"need {slots_per_ch * 3} latents, got {n}"
    out = np.zeros((cover_hw, cover_hw, 3), dtype=np.float64)
    for i in range(n):
        ch = i // slots_per_ch
        idx = i % slots_per_ch
        br, bc = divmod(idx, grid)
        out[br * block : (br + 1) * block, bc * block : (bc + 1) * block, ch] = (
            lats[i].reshape(block, block)
        )
    return out


def unpack_mosaic_to_latents(
    packed: np.ndarray, n: int, h: int, w: int
) -> np.ndarray:
    cover_hw = packed.shape[0]
    block = 2 * h
    grid = cover_hw // block
    slots_per_ch = grid * grid
    lats = np.zeros((n, h, w, 4), dtype=np.float64)
    for i in range(n):
        ch = i // slots_per_ch
        idx = i % slots_per_ch
        br, bc = divmod(idx, grid)
        tile = packed[
            br * block : (br + 1) * block, bc * block : (bc + 1) * block, ch
        ]
        lats[i] = tile.reshape(h, w, 4)
    return lats


def pack_latents_reshape(lats: np.ndarray, cover_shape: Tuple[int, int, int]) -> np.ndarray:
    """Naive exact reshape (ablation); destroys locality."""
    return lats.astype(np.float64).ravel().reshape(cover_shape)


def unpack_reshape_to_latents(
    packed: np.ndarray, n: int, latent_shape: Tuple[int, int, int]
) -> np.ndarray:
    return packed.astype(np.float64).ravel().reshape(n, *latent_shape)


# ---------------------------------------------------------------------------
# f1: block-diagonal keyed orthogonal (+ optional perm) ≈ normalizing flow
# ---------------------------------------------------------------------------

class BlockOrthogonalFlow:
    """Exact bijection R^D -> R^D; cheaper than full orthogonal."""

    def __init__(self, dim: int, key: int, block: int = 256):
        self.dim = dim
        self.block = block
        rng = np.random.default_rng(key)
        self.perm = rng.permutation(dim)
        self.inv_perm = np.argsort(self.perm)
        self.Qs = []
        for start in range(0, dim, block):
            length = min(block, dim - start)
            self.Qs.append(random_orthogonal(length, key + 17 + start))

    def forward(self, x: np.ndarray) -> np.ndarray:
        v = x.astype(np.float64).ravel()[self.perm].copy()
        out = np.empty_like(v)
        i = 0
        for Q in self.Qs:
            b = Q.shape[0]
            out[i : i + b] = Q @ v[i : i + b]
            i += b
        return out

    def inverse(self, z: np.ndarray) -> np.ndarray:
        v = z.astype(np.float64).ravel().copy()
        tmp = np.empty_like(v)
        i = 0
        for Q in self.Qs:
            b = Q.shape[0]
            tmp[i : i + b] = Q.T @ v[i : i + b]
            i += b
        out = np.empty_like(tmp)
        out[self.perm] = tmp
        return out


class PermScaleFlow:
    """
    Exact O(D) bijection for large payloads (e.g. 1024²×3):
    permute then positive diagonal scale. Avoids storing huge block-orthogonals.
    """

    def __init__(self, dim: int, key: int, block: int = 64):
        # block unused; kept for call compatibility
        self.dim = dim
        rng = np.random.default_rng(key)
        self.perm = rng.permutation(dim)
        self.s = 0.5 + rng.random(dim)  # in (0.5, 1.5)

    def forward(self, x: np.ndarray) -> np.ndarray:
        return self.s * x.astype(np.float64).ravel()[self.perm]

    def inverse(self, z: np.ndarray) -> np.ndarray:
        y = z.astype(np.float64).ravel() / self.s
        out = np.empty_like(y)
        out[self.perm] = y
        return out


def make_f1(dim: int, key: int, block: int = 256):
    """Auto-pick cheap exact flow when D is large."""
    if dim >= 512 * 512 * 3:
        return PermScaleFlow(dim, key, block=block)
    return BlockOrthogonalFlow(dim, key, block=block)

# ---------------------------------------------------------------------------
# f2: pixel-space invertible generator (mock pretrained pixel flow / RF)
# ---------------------------------------------------------------------------

class PixelInvertibleGenerator:
    """
    y = sigmoid(cover_prior + scale * z)  in (0,1)^{H×W×3}
    Exact inverse on float; uint8 roundtrip is approximate.
    """

    def __init__(self, shape: Tuple[int, int, int], key: int, scale: float):
        self.shape = shape
        self.scale = scale
        self.cover = keyed_gaussian(shape, key) * 0.35

    def generate(self, z: np.ndarray) -> np.ndarray:
        u = self.cover + self.scale * z.reshape(self.shape)
        return 1.0 / (1.0 + np.exp(-u))

    def invert(self, y: np.ndarray) -> np.ndarray:
        y = np.clip(y.astype(np.float64), 1e-7, 1.0 - 1e-7)
        u = np.log(y / (1.0 - y))
        return ((u - self.cover) / self.scale).ravel()


def _quantize(vec: np.ndarray, clip: float, bits: int) -> Tuple[np.ndarray, dict]:
    qmax = (1 << (bits - 1)) - 1
    x = np.clip(vec, -clip, clip)
    codes = np.rint(x / clip * qmax).astype(np.int32)
    return codes, {"clip": clip, "bits": bits, "qmax": qmax}


def _dequantize(codes: np.ndarray, meta: dict) -> np.ndarray:
    return codes.astype(np.float64) / meta["qmax"] * meta["clip"]


class SchemeCPipeline:
    """
    secrets×N --VAE--> ℓ_i --mosaic pack--> P
         --f1--> z ~ whitened  --f2--> stego y (pixel)
    Extract reverses f2, f1, unpack, VAE dec.
    """

    def __init__(
        self,
        cfg: SchemeCConfig | None = None,
        pack_mode: str = "mosaic",
        vae=None,
    ):
        self.cfg = cfg or SchemeCConfig()
        self.pack_mode = pack_mode
        self.vae = vae or MockVAE(
            scale=self.cfg.vae_scale, latent_ch=self.cfg.latent_ch
        )
        # sync geometry from real VAE if present
        if hasattr(self.vae, "scale"):
            self.cfg.vae_scale = int(self.vae.scale)
        if hasattr(self.vae, "latent_ch"):
            self.cfg.latent_ch = int(self.vae.latent_ch)
        hs = self.cfg.image_size // self.cfg.vae_scale
        self.latent_shape = (hs, hs, self.cfg.latent_ch)
        self.n = self.cfg.n_secrets
        self.cover_shape = (self.cfg.image_size, self.cfg.image_size, self.cfg.cover_ch)
        self.D = int(np.prod(self.cover_shape))
        assert self.n * int(np.prod(self.latent_shape)) == self.D
        self.f1 = make_f1(self.D, self.cfg.key, block=self.cfg.ortho_block)
        self.f2 = PixelInvertibleGenerator(
            self.cover_shape, self.cfg.cover_key, self.cfg.gen_scale
        )

    def _pack(self, lats: np.ndarray) -> np.ndarray:
        if self.pack_mode == "mosaic":
            return pack_latents_mosaic(lats, self.cfg.image_size)
        if self.pack_mode == "reshape":
            return pack_latents_reshape(lats, self.cover_shape)
        raise ValueError(self.pack_mode)

    def _unpack(self, packed: np.ndarray) -> np.ndarray:
        if self.pack_mode == "mosaic":
            h, w, _ = self.latent_shape
            return unpack_mosaic_to_latents(packed, self.n, h, w)
        if self.pack_mode == "reshape":
            return unpack_reshape_to_latents(packed, self.n, self.latent_shape)
        raise ValueError(self.pack_mode)

    def embed(self, secrets: np.ndarray) -> Tuple[np.ndarray, dict]:
        cfg = self.cfg
        lats = self.vae.encode(secrets)
        packed = self._pack(lats)
        qmeta = None
        if cfg.quant_bits is not None:
            codes, qmeta = _quantize(packed.ravel(), cfg.lat_clip, cfg.quant_bits)
            packed_f = _dequantize(codes, qmeta).reshape(self.cover_shape)
        else:
            codes = None
            packed_f = packed
        z = self.f1.forward(packed_f).reshape(self.cover_shape)
        stego = self.f2.generate(z)
        aux = {
            "lats": lats,
            "packed": packed,
            "packed_f": packed_f,
            "z": z,
            "qmeta": qmeta,
            "codes": codes,
            "n_secrets": self.n,
            "pack_mode": self.pack_mode,
            "cover_shape": self.cover_shape,
            "D": self.D,
        }
        return stego, aux

    def extract_from_stego(self, stego: np.ndarray) -> np.ndarray:
        z_hat = self.f2.invert(stego).reshape(self.cover_shape)
        packed_hat = self.f1.inverse(z_hat).reshape(self.cover_shape)
        if self.cfg.quant_bits is not None:
            # re-snap to codebook for stability after float noise
            codes, qmeta = _quantize(
                packed_hat.ravel(), self.cfg.lat_clip, self.cfg.quant_bits
            )
            packed_hat = _dequantize(codes, qmeta).reshape(self.cover_shape)
        lats = self._unpack(packed_hat)
        return self.vae.decode(lats)

    def extract_from_noise(self, z: np.ndarray) -> np.ndarray:
        """Skip f2: exact f1 path (oracle upper bound)."""
        packed_hat = self.f1.inverse(z).reshape(self.cover_shape)
        lats = self._unpack(packed_hat)
        return self.vae.decode(lats)
