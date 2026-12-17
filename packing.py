"""Pack / unpack secret latents into H×W×3 payload."""
from __future__ import annotations

from typing import Tuple

import numpy as np


def pack_reshape(lats: np.ndarray, cover_shape: Tuple[int, int, int]) -> np.ndarray:
    return lats.astype(np.float64).ravel().reshape(cover_shape)


def unpack_reshape(packed: np.ndarray, n: int, latent_shape: Tuple[int, int, int]) -> np.ndarray:
    return packed.astype(np.float64).ravel().reshape(n, *latent_shape)


def pack_mosaic_4ch(lats: np.ndarray, cover_hw: int) -> np.ndarray:
    """4-ch only: each latent (h,w,4) -> (2h,2w) block on one RGB plane."""
    n, h, w, c = lats.shape
    assert c == 4 and h == w
    block = 2 * h
    grid = cover_hw // block
    slots = grid * grid
    assert n == slots * 3
    out = np.zeros((cover_hw, cover_hw, 3), dtype=np.float64)
    for i in range(n):
        ch = i // slots
        idx = i % slots
        br, bc = divmod(idx, grid)
        out[br * block : (br + 1) * block, bc * block : (bc + 1) * block, ch] = lats[i].reshape(
            block, block
        )
    return out


def unpack_mosaic_4ch(packed: np.ndarray, n: int, h: int, w: int) -> np.ndarray:
    cover_hw = packed.shape[0]
    block = 2 * h
    grid = cover_hw // block
    slots = grid * grid
    lats = np.zeros((n, h, w, 4), dtype=np.float64)
    for i in range(n):
        ch = i // slots
        idx = i % slots
        br, bc = divmod(idx, grid)
        tile = packed[br * block : (br + 1) * block, bc * block : (bc + 1) * block, ch]
        lats[i] = tile.reshape(h, w, 4)
    return lats
