"""Exact invertible f1 (Gaussianize) and Stage-A f2 (pixel mock)."""
from __future__ import annotations

from typing import Tuple

import numpy as np

from utils import keyed_gaussian, random_orthogonal


class BlockOrthogonalFlow:
    def __init__(self, dim: int, key: int, block: int = 256):
        self.dim = dim
        self.block = block
        rng = np.random.default_rng(key)
        self.perm = rng.permutation(dim)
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
    """O(D) exact map for large payloads (e.g. 1024²×3)."""

    def __init__(self, dim: int, key: int, block: int = 64):
        self.dim = dim
        rng = np.random.default_rng(key)
        self.perm = rng.permutation(dim)
        self.s = 0.5 + rng.random(dim)

    def forward(self, x: np.ndarray) -> np.ndarray:
        return self.s * x.astype(np.float64).ravel()[self.perm]

    def inverse(self, z: np.ndarray) -> np.ndarray:
        y = z.astype(np.float64).ravel() / self.s
        out = np.empty_like(y)
        out[self.perm] = y
        return out


def make_f1(dim: int, key: int, block: int = 256):
    if dim >= 512 * 512 * 3:
        return PermScaleFlow(dim, key, block=block)
    return BlockOrthogonalFlow(dim, key, block=block)


class PixelSigmoidGenerator:
    """Exact f2 mock: y = sigmoid(cover + s * z)."""

    def __init__(self, shape: Tuple[int, int, int], key: int, scale: float = 0.85):
        self.shape = shape
        self.scale = scale
        self.cover = keyed_gaussian(shape, key) * 0.35

    def generate(self, z: np.ndarray) -> np.ndarray:
        u = self.cover + self.scale * z.reshape(self.shape)
        return 1.0 / (1.0 + np.exp(-u))

    def invert(self, y: np.ndarray) -> np.ndarray:
        y = np.clip(y.astype(np.float64), 1e-7, 1.0 - 1e-7)
        u = np.log(y / (1.0 - y))
        return ((u - self.cover) / self.scale).reshape(self.shape)
