#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MIDAS-style Gaussianization after Joint INN.

Borrowed from MIDAS (Bae & Lee, ICML 2026 / arXiv:2603.09390) and the
local ori_B+ approximation:

  1) Random Basis: seed permutation + block-shared orthogonal Q + random signs.
     Strictly invertible; mixes coordinates so residual spatial structure in
     T(Z) is closer to i.i.d. Gaussian.

  2) Optional Latent Vector Fusion with a public-seed Gaussian:
       z_pub = sqrt(alpha) * mix(z) + sqrt(1-alpha) * z_ref,  z_ref ~ N(0,I).
     Pulls the marginal toward N(0,I) at the cost of 1/sqrt(alpha) error gain
     on the inverse. alpha=1 disables fusion.

Default config is identity (gamma=0, alpha=1) so existing evals stay unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch


@dataclass
class MidasGaussConfig:
    gamma: float = 0.0
    alpha: float = 1.0
    block_size: int = 256
    pub_seed: int = 20260723
    ref_seed: int = 20260724

    def enabled(self) -> bool:
        return float(self.gamma) > 0.0 or float(self.alpha) < 1.0 - 1e-12


def _cpu_generator(seed: int) -> torch.Generator:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) & 0xFFFFFFFF)
    return gen


@lru_cache(maxsize=64)
def _cached_basis_params(
    seed: int,
    numel: int,
    gamma_q: int,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    gamma = gamma_q / 1000.0
    gen = _cpu_generator(seed)
    perm = torch.randperm(numel, generator=gen)

    n_mix = int(numel * gamma)
    n_mix = (n_mix // block_size) * block_size
    if n_mix < block_size:
        q = torch.eye(block_size, dtype=torch.float32)
        signs = torch.empty(0, block_size, dtype=torch.float32)
        return perm, q, signs, 0

    noise = torch.randn(block_size, block_size, generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(noise, mode="reduced")
    diag = torch.sign(torch.diag(q))
    diag[diag == 0] = 1.0
    q = q * diag.unsqueeze(0)

    n_blocks = n_mix // block_size
    signs = torch.randint(0, 2, (n_blocks, block_size), generator=gen, dtype=torch.int8)
    signs = signs.float() * 2.0 - 1.0
    return perm, q, signs, n_mix


def apply_random_basis(
    tensor: torch.Tensor,
    seed: int,
    gamma: float,
    block_size: int = 256,
    inverse: bool = False,
) -> torch.Tensor:
    if gamma <= 0.0:
        return tensor

    original_shape = tensor.shape
    flat = tensor.reshape(-1)
    n = flat.numel()
    gamma = float(min(max(gamma, 0.0), 1.0))
    gamma_q = int(round(gamma * 1000))

    perm, q_cpu, signs_cpu, n_mix = _cached_basis_params(seed, n, gamma_q, block_size)
    if n_mix < block_size:
        return tensor

    device = tensor.device
    dtype = tensor.dtype
    perm = perm.to(device)
    q = q_cpu.to(device=device, dtype=dtype)
    signs = signs_cpu.to(device=device, dtype=dtype)

    if not inverse:
        shuffled = flat[perm].clone()
        head = shuffled[:n_mix].reshape(-1, block_size)
        head = (head * signs) @ q.transpose(0, 1)
        shuffled[:n_mix] = head.reshape(-1)
        return shuffled.reshape(original_shape)

    mixed = flat.clone()
    head = mixed[:n_mix].reshape(-1, block_size)
    head = (head @ q) * signs
    mixed[:n_mix] = head.reshape(-1)
    inv = torch.empty_like(mixed)
    inv[perm] = mixed
    return inv.reshape(original_shape)


def _as_torch(field: np.ndarray | torch.Tensor) -> tuple[torch.Tensor, bool, tuple]:
    if isinstance(field, torch.Tensor):
        return field, True, tuple(field.shape)
    arr = np.asarray(field)
    t = torch.from_numpy(arr.astype(np.float32, copy=False))
    return t, False, arr.shape


def _make_ref(shape: tuple, seed: int, like: torch.Tensor) -> torch.Tensor:
    gen = _cpu_generator(seed)
    noise = torch.randn(shape, generator=gen, dtype=torch.float32)
    return noise.to(device=like.device, dtype=like.dtype)


def gaussianize_forward(
    field: np.ndarray | torch.Tensor,
    cfg: MidasGaussConfig,
) -> np.ndarray | torch.Tensor:
    """T(Z) -> closer-to-Gaussian field. Identity if cfg is disabled."""
    if not cfg.enabled():
        return field
    t, was_torch, shape = _as_torch(field)
    z = apply_random_basis(t, cfg.pub_seed, cfg.gamma, cfg.block_size, inverse=False)
    alpha = float(min(max(cfg.alpha, 1e-4), 1.0))
    if alpha < 1.0 - 1e-12:
        z_ref = _make_ref(tuple(z.shape), cfg.ref_seed, z)
        z = (alpha**0.5) * z + ((1.0 - alpha) ** 0.5) * z_ref
    if was_torch:
        return z
    return z.cpu().numpy().reshape(shape).astype(np.float64, copy=False)


def gaussianize_inverse(
    field: np.ndarray | torch.Tensor,
    cfg: MidasGaussConfig,
) -> np.ndarray | torch.Tensor:
    """Undo fusion then undo Random Basis."""
    if not cfg.enabled():
        return field
    t, was_torch, shape = _as_torch(field)
    alpha = float(min(max(cfg.alpha, 1e-4), 1.0))
    z = t
    if alpha < 1.0 - 1e-12:
        z_ref = _make_ref(tuple(z.shape), cfg.ref_seed, z)
        z = (z - ((1.0 - alpha) ** 0.5) * z_ref) / (alpha**0.5)
    z = apply_random_basis(z, cfg.pub_seed, cfg.gamma, cfg.block_size, inverse=True)
    if was_torch:
        return z
    return z.cpu().numpy().reshape(shape).astype(np.float64, copy=False)


def from_args(gamma: float = 0.0, alpha: float = 1.0, seed: int = 20260723) -> MidasGaussConfig:
    return MidasGaussConfig(gamma=float(gamma), alpha=float(alpha), pub_seed=int(seed), ref_seed=int(seed) + 1)
