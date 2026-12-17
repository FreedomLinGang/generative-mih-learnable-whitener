"""Scheme A core: quantize pack -> reversible noise map -> generate/invert."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from common import InvertibleLatentDiffusion, MockVAE, keyed_gaussian, random_orthogonal


@dataclass
class SchemeAConfig:
    n_secrets: int = 4
    image_size: int = 64
    vae_scale: int = 8
    latent_ch: int = 4
    quant_bits: int = 8
    key: int = 20250728
    cover_key: int = 7
    blend_scale: float = 0.35
    lat_clip: float = 3.0


class ReversibleNoiseMapper:
    """Payload vector (len <= D) -> latent-shaped z via pad + keyed orthogonal map."""

    def __init__(self, latent_shape: Tuple[int, int, int], key: int):
        self.latent_shape = latent_shape
        self.D = int(np.prod(latent_shape))
        self.key = key
        self.Q = random_orthogonal(self.D, key)
        self.Q_inv = self.Q.T

    def pack_codes_to_z(self, codes: np.ndarray, code_scale: float = 127.0) -> np.ndarray:
        flat = codes.astype(np.float64).ravel()
        m = flat.size
        if m > self.D:
            raise ValueError(f"payload length {m} > latent dims {self.D}")
        u = keyed_gaussian((self.D,), self.key + 99)
        u[:m] = np.arctanh(np.clip(flat / code_scale, -0.999, 0.999)) * 0.7
        return (self.Q @ u).reshape(self.latent_shape)

    def unpack_z_to_codes(self, z: np.ndarray, n_codes: int, code_scale: float = 127.0) -> np.ndarray:
        u = self.Q_inv @ z.astype(np.float64).ravel()
        pay = np.tanh(u[:n_codes] / 0.7)
        return np.rint(pay * code_scale).astype(np.int32)


def quantize_vec(vec: np.ndarray, clip: float, bits: int) -> Tuple[np.ndarray, dict]:
    qmax = (1 << (bits - 1)) - 1
    x = np.clip(vec, -clip, clip)
    codes = np.rint(x / clip * qmax).astype(np.int32)
    meta = {"clip": clip, "bits": bits, "qmax": qmax, "n": int(vec.size)}
    return codes, meta


def dequantize_codes(codes: np.ndarray, meta: dict) -> np.ndarray:
    return codes.astype(np.float64) / meta["qmax"] * meta["clip"]


class SchemeAPipeline:
    """
    Capacity rule: N secret latents are projected to one latent vector of size D
    (lossy compressor), then quantized into z. This matches the information
    bottleneck of hiding into one cover latent.
    """

    def __init__(self, cfg: SchemeAConfig | None = None):
        self.cfg = cfg or SchemeAConfig()
        self.vae = MockVAE(scale=self.cfg.vae_scale, latent_ch=self.cfg.latent_ch)
        hs = self.cfg.image_size // self.cfg.vae_scale
        self.latent_shape = (hs, hs, self.cfg.latent_ch)
        self.D = int(np.prod(self.latent_shape))
        self.mapper = ReversibleNoiseMapper(self.latent_shape, self.cfg.key)
        self.diff = InvertibleLatentDiffusion()
        # keyed projection R^{nD} -> R^{D}: first D rows of orthogonal on nD (via QR on tall)
        nD = self.cfg.n_secrets * self.D
        rng = np.random.default_rng(self.cfg.key + 1)
        mat = rng.standard_normal((nD, nD))
        q, _ = np.linalg.qr(mat)
        self.P = q[: self.D].astype(np.float64)  # (D, nD)
        self.P_pinv = self.P.T  # orthonormal rows => P.T is right inverse for projected subspace

    def _cover_prior(self) -> np.ndarray:
        return keyed_gaussian(self.latent_shape, self.cfg.cover_key) * 0.4

    def _compress_latents(self, lats: np.ndarray) -> np.ndarray:
        return self.P @ lats.ravel()

    def _decompress_vec(self, vec: np.ndarray) -> np.ndarray:
        return (self.P_pinv @ vec).reshape(self.cfg.n_secrets, *self.latent_shape)

    def embed(self, secrets: np.ndarray) -> Tuple[np.ndarray, dict]:
        cfg = self.cfg
        lats = self.vae.encode(secrets)
        vec = self._compress_latents(lats)
        codes, meta = quantize_vec(vec, cfg.lat_clip, cfg.quant_bits)
        z = self.mapper.pack_codes_to_z(codes)
        prior = self._cover_prior()
        c = self.diff.generate(z, prior, scale=cfg.blend_scale)
        stego = self.vae.decode(c)
        aux = {
            "meta": meta,
            "n_codes": int(codes.size),
            "prior": prior,
            "z": z,
            "c": c,
            "codes": codes,
            "lats": lats,
            "vec": vec,
        }
        return stego, aux

    def extract_from_latent(self, c: np.ndarray, meta: dict, n_codes: int) -> np.ndarray:
        """Exact diffusion+mapper path (no pixel VAE roundtrip on cover)."""
        prior = self._cover_prior()
        z_hat = self.diff.invert(c, prior, scale=self.cfg.blend_scale)
        codes_hat = self.mapper.unpack_z_to_codes(z_hat, n_codes)
        vec_hat = dequantize_codes(codes_hat, meta)
        lats_hat = self._decompress_vec(vec_hat)
        return self.vae.decode(lats_hat)

    def extract_from_stego(self, stego: np.ndarray, meta: dict, n_codes: int) -> np.ndarray:
        c = self.vae.encode(stego)
        return self.extract_from_latent(c, meta, n_codes)
