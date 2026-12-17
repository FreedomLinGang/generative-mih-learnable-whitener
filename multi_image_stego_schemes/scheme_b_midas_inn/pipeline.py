"""Scheme B core: Random Basis + residual / INN fusion (MIDAS-style)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from common import MockVAE, keyed_gaussian, random_orthogonal


@dataclass
class SchemeBConfig:
    n_secrets: int = 4
    image_size: int = 64
    vae_scale: int = 8
    latent_ch: int = 4
    key: int = 20250728
    cover_key: int = 11
    n_coupling: int = 4
    hide_scale: float = 0.08


class RandomBasis:
    def __init__(self, dim: int, key: int):
        self.Q = random_orthogonal(dim, key)
        self.Q_inv = self.Q.T

    def encode(self, b_flat: np.ndarray) -> np.ndarray:
        return self.Q @ b_flat

    def decode(self, e_flat: np.ndarray) -> np.ndarray:
        return self.Q_inv @ e_flat


class AffineCouplingINN:
    def __init__(self, dim: int, n_layers: int, key: int, hide_scale: float):
        assert dim % 2 == 0
        self.dim = dim
        self.half = dim // 2
        self.hide_scale = hide_scale
        rng = np.random.default_rng(key)
        self.layers = []
        for _ in range(n_layers):
            ws = rng.normal(0, 0.05, size=(self.half, self.half))
            wt = rng.normal(0, 0.05, size=(self.half, self.half))
            perm = rng.permutation(dim)
            inv = np.argsort(perm)
            self.layers.append((ws, wt, perm, inv))

    def forward(self, a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x = np.concatenate([a.ravel(), b.ravel()])
        for ws, wt, perm, _inv in self.layers:
            x = x[perm]
            u, v = x[: self.half], x[self.half :]
            s = np.tanh(ws @ u) * self.hide_scale
            t = (wt @ u) * self.hide_scale
            v = v * np.exp(s) + t
            x = np.concatenate([u, v])
        return x[: self.half], x[self.half :]

    def inverse(self, c: np.ndarray, d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x = np.concatenate([c.ravel(), d.ravel()])
        for ws, wt, _perm, inv in reversed(self.layers):
            u, v = x[: self.half], x[self.half :]
            s = np.tanh(ws @ u) * self.hide_scale
            t = (wt @ u) * self.hide_scale
            v = (v - t) * np.exp(-s)
            x = np.concatenate([u, v])[inv]
        return x[: self.half], x[self.half :]


def pack_latents_to_mosaic(lats: np.ndarray) -> np.ndarray:
    """
    Invertible float mosaic for N latents (N,h,w,4) -> image (h, N*w*2, 3).
    Layout per latent tile: [ch0|ch1] on row-block0 and [ch2|ch3] mapped into RGB
    by storing ch0,ch1,ch2 in RGB of left, ch3 in R of right with G=B=0.5.
    Simpler: upsample spatial x1 and put 4 channels as 2x2 gray panels, stack RGB=gray.
    """
    n, h, w, c = lats.shape
    assert c == 4
    # each latent -> (2h, 2w) grayscale mosaic of 4 ch, then to RGB
    tiles = []
    for i in range(n):
        ch = lats[i]
        # normalize for viewing but keep values: store as float image in [-1,1] scaled later
        panels = [
            ch[:, :, 0],
            ch[:, :, 1],
            ch[:, :, 2],
            ch[:, :, 3],
        ]
        top = np.concatenate([panels[0], panels[1]], axis=1)
        bot = np.concatenate([panels[2], panels[3]], axis=1)
        grid = np.concatenate([top, bot], axis=0)  # (2h, 2w)
        tiles.append(np.stack([grid, grid, grid], axis=-1))
    return np.concatenate(tiles, axis=1)


def unpack_mosaic_to_latents(mosaic: np.ndarray, n: int, h: int, w: int) -> np.ndarray:
    tile_w = 2 * w
    tile_h = 2 * h
    lats = []
    for i in range(n):
        tile = mosaic[:, i * tile_w : (i + 1) * tile_w, 0]
        p0 = tile[0:h, 0:w]
        p1 = tile[0:h, w : 2 * w]
        p2 = tile[h : 2 * h, 0:w]
        p3 = tile[h : 2 * h, w : 2 * w]
        lats.append(np.stack([p0, p1, p2, p3], axis=-1))
    return np.stack(lats, axis=0)


def latent_to_preview(lat: np.ndarray) -> np.ndarray:
    """lat (h,w,4) -> upsampled RGB preview in [0,1]."""
    rgb = np.clip(lat[..., :3] / 2.0 + 0.5, 0, 1)
    return np.repeat(np.repeat(rgb, 8, axis=0), 8, axis=1)


class SchemeBPipeline:
    def __init__(self, cfg: SchemeBConfig | None = None):
        self.cfg = cfg or SchemeBConfig()
        self.vae = MockVAE(scale=self.cfg.vae_scale, latent_ch=self.cfg.latent_ch)
        hs = self.cfg.image_size // self.cfg.vae_scale
        self.latent_shape = (hs, hs, self.cfg.latent_ch)
        self.D = int(np.prod(self.latent_shape))
        self.n = self.cfg.n_secrets
        self.secret_dim = self.n * self.D
        self.basis = RandomBasis(self.secret_dim, self.cfg.key)
        self.inn = AffineCouplingINN(
            dim=2 * self.secret_dim,
            n_layers=self.cfg.n_coupling,
            key=self.cfg.key + 5,
            hide_scale=self.cfg.hide_scale,
        )

    def _cover_latent(self) -> np.ndarray:
        return keyed_gaussian(self.latent_shape, self.cfg.cover_key) * 0.5

    def _tile_cover(self, a: np.ndarray) -> np.ndarray:
        return np.tile(a.ravel(), self.n)[: self.secret_dim]

    def embed_residual(self, secrets: np.ndarray) -> Tuple[np.ndarray, dict]:
        """C = A_tile + s * RandomBasis(B); mosaic carries C exactly (float)."""
        lats = self.vae.encode(secrets)
        b_enc = self.basis.encode(lats.ravel())
        a = self._cover_latent()
        a_full = self._tile_cover(a)
        c_full = a_full + self.cfg.hide_scale * b_enc
        c_latents = c_full.reshape(self.n, *self.latent_shape)
        mosaic = pack_latents_to_mosaic(c_latents)
        # preview cover A vs single-panel from mean C
        aux = {
            "a": a,
            "a_preview": latent_to_preview(a),
            "c_preview": latent_to_preview(c_latents.mean(0)),
            "c_latents": c_latents,
            "mode": "residual",
            "lats": lats,
        }
        return mosaic, aux

    def extract_residual(self, mosaic: np.ndarray) -> np.ndarray:
        h = self.latent_shape[0]
        w = self.latent_shape[1]
        c_latents = unpack_mosaic_to_latents(mosaic, self.n, h, w)
        c_full = c_latents.ravel()
        a_full = self._tile_cover(self._cover_latent())
        b_enc = (c_full - a_full) / self.cfg.hide_scale
        lats = self.basis.decode(b_enc).reshape(self.n, *self.latent_shape)
        return self.vae.decode(lats)

    def embed_inn(self, secrets: np.ndarray) -> Tuple[np.ndarray, dict]:
        lats = self.vae.encode(secrets)
        b = self.basis.encode(lats.ravel())
        a_full = self._tile_cover(self._cover_latent())
        c_full, d_full = self.inn.forward(a_full, b)
        c_latents = c_full.reshape(self.n, *self.latent_shape)
        mosaic = pack_latents_to_mosaic(c_latents)
        aux = {
            "c_full": c_full,
            "d_full": d_full,
            "c_latents": c_latents,
            "a_preview": latent_to_preview(self._cover_latent()),
            "c_preview": latent_to_preview(c_latents.mean(0)),
            "mode": "inn",
            "lats": lats,
        }
        return mosaic, aux

    def extract_inn_oracle(self, aux: dict) -> np.ndarray:
        _a, b_hat = self.inn.inverse(aux["c_full"], aux["d_full"])
        lats = self.basis.decode(b_hat).reshape(self.n, *self.latent_shape)
        return self.vae.decode(lats)
