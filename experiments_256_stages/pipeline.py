"""Unified 256 pipeline: VAE -> pack -> f1 -> f2(generate/invert) -> unpack -> VAE."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np

from exact_flows import PixelSigmoidGenerator, make_f1
from packing import pack_mosaic_4ch, pack_reshape, unpack_mosaic_4ch, unpack_reshape
from utils import capacity_n


@dataclass
class ExpConfig:
    image_size: int = 256
    vae_scale: int = 8
    cover_ch: int = 3
    key: int = 20260729
    cover_key: int = 17
    ortho_block: int = 256
    gen_scale: float = 0.85
    # quality-first default: FLUX 16ch
    latent_ch: int = 16
    pack_mode: str = "reshape"  # reshape | mosaic (mosaic only for 4ch)

    @property
    def n_secrets(self) -> int:
        return capacity_n(self.image_size, self.vae_scale, self.latent_ch, self.cover_ch)


class Stego256Pipeline:
    def __init__(self, vae, f2, cfg: Optional[ExpConfig] = None):
        self.cfg = cfg or ExpConfig()
        self.vae = vae
        # sync channels from real VAE
        if hasattr(vae, "latent_ch"):
            self.cfg.latent_ch = int(vae.latent_ch)
        if hasattr(vae, "scale"):
            self.cfg.vae_scale = int(vae.scale)

        hs = self.cfg.image_size // self.cfg.vae_scale
        self.latent_shape = (hs, hs, self.cfg.latent_ch)
        self.n = self.cfg.n_secrets
        self.cover_shape = (self.cfg.image_size, self.cfg.image_size, self.cfg.cover_ch)
        self.D = int(np.prod(self.cover_shape))
        assert self.n * int(np.prod(self.latent_shape)) == self.D

        if self.cfg.pack_mode == "mosaic" and self.cfg.latent_ch != 4:
            self.cfg.pack_mode = "reshape"

        self.f1 = make_f1(self.D, self.cfg.key, block=self.cfg.ortho_block)
        self.f2 = f2

    def _pack(self, lats: np.ndarray) -> np.ndarray:
        if self.cfg.pack_mode == "mosaic":
            return pack_mosaic_4ch(lats, self.cfg.image_size)
        return pack_reshape(lats, self.cover_shape)

    def _unpack(self, packed: np.ndarray) -> np.ndarray:
        if self.cfg.pack_mode == "mosaic":
            h, w, _ = self.latent_shape
            return unpack_mosaic_4ch(packed, self.n, h, w)
        return unpack_reshape(packed, self.n, self.latent_shape)

    def embed(self, secrets: np.ndarray) -> Tuple[np.ndarray, dict]:
        lats = self.vae.encode(secrets)
        packed = self._pack(lats)
        z = self.f1.forward(packed).reshape(self.cover_shape)
        stego = self.f2.generate(z)
        if stego.ndim == 4:
            stego = stego[0]
        aux = {
            "lats": lats,
            "packed": packed,
            "z": z,
            "n": self.n,
            "latent_shape": self.latent_shape,
            "cover_shape": self.cover_shape,
            "pack_mode": self.cfg.pack_mode,
        }
        return stego, aux

    def extract(self, stego: np.ndarray) -> np.ndarray:
        z_hat = self.f2.invert(stego)
        if z_hat.ndim == 4:
            z_hat = z_hat[0]
        packed_hat = self.f1.inverse(z_hat).reshape(self.cover_shape)
        lats = self._unpack(packed_hat)
        return self.vae.decode(lats)

    def extract_from_z(self, z: np.ndarray) -> np.ndarray:
        packed_hat = self.f1.inverse(z).reshape(self.cover_shape)
        return self.vae.decode(self._unpack(packed_hat))
