#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Learned global invertible whitener after Joint INN.

Same algebra as MIDAS Random Basis (fixed seed permutation + block orthogonal
mix) but Q and per-coordinate scales are trained for packed-field whitening
and RF typical-set match, not as a secret key.

Q is Cayley-parameterized (always orthogonal, det=1). Inverse is exact.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from latent_inn import nchw_to_nhwc, nhwc_to_nchw


def _cpu_perm(numel: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) & 0xFFFFFFFF)
    return torch.randperm(numel, generator=gen)


class LearnedBlockWhitener(nn.Module):
    def __init__(
        self,
        hw: int = 256,
        channels: int = 3,
        block_size: int = 256,
        gamma: float = 0.8,
        perm_seed: int = 20260723,
    ):
        super().__init__()
        self.hw = int(hw)
        self.channels = int(channels)
        self.block_size = int(block_size)
        self.gamma = float(min(max(gamma, 0.0), 1.0))
        self.perm_seed = int(perm_seed)
        self.numel = self.hw * self.hw * self.channels

        n_mix = int(self.numel * self.gamma)
        n_mix = (n_mix // self.block_size) * self.block_size
        if n_mix < self.block_size:
            n_mix = 0
        self.n_mix = n_mix
        self.n_blocks = n_mix // self.block_size if n_mix else 0

        perm = _cpu_perm(self.numel, self.perm_seed)
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(self.numel)
        self.register_buffer("perm", perm, persistent=True)
        self.register_buffer("inv_perm", inv, persistent=True)

        bs = self.block_size
        self.skew_raw = nn.Parameter(torch.zeros(bs, bs))
        self.log_scale = nn.Parameter(torch.zeros(bs))

    def orthogonal(self) -> torch.Tensor:
        a = self.skew_raw - self.skew_raw.transpose(0, 1)
        eye = torch.eye(self.block_size, device=a.device, dtype=a.dtype)
        return (eye - a) @ torch.linalg.inv(eye + a)

    def scales(self) -> torch.Tensor:
        return torch.exp(self.log_scale.clamp(-3.0, 3.0))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """NCHW (B,3,H,W) -> whitened NCHW."""
        return self._mix(z, inverse=False)

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        return self._mix(z, inverse=True)

    def _mix(self, z: torch.Tensor, inverse: bool) -> torch.Tensor:
        b, c, h, w = z.shape
        flat = z.reshape(b, -1)
        if self.n_mix < self.block_size:
            return z

        q = self.orthogonal().to(dtype=flat.dtype)
        s = self.scales().to(dtype=flat.dtype)

        if not inverse:
            shuffled = flat[:, self.perm]
            head = shuffled[:, : self.n_mix].reshape(b, self.n_blocks, self.block_size)
            head = (head * s.unsqueeze(0).unsqueeze(0)) @ q.transpose(0, 1)
            shuffled = shuffled.clone()
            shuffled[:, : self.n_mix] = head.reshape(b, self.n_mix)
            return shuffled.reshape(b, c, h, w)

        mixed = flat.clone()
        head = mixed[:, : self.n_mix].reshape(b, self.n_blocks, self.block_size)
        head = (head @ q) / s.unsqueeze(0).unsqueeze(0).clamp_min(1e-4)
        mixed[:, : self.n_mix] = head.reshape(b, self.n_mix)
        return mixed[:, self.inv_perm].reshape(b, c, h, w)

    @torch.no_grad()
    def forward_numpy(self, field_nhwc: np.ndarray) -> np.ndarray:
        was_train = self.training
        self.eval()
        t = torch.from_numpy(np.asarray(field_nhwc, dtype=np.float32)).unsqueeze(0)
        y = self.forward(nhwc_to_nchw(t.to(next(self.parameters()).device)))
        self.train(was_train)
        return nchw_to_nhwc(y).cpu().numpy().astype(np.float64)[0]

    @torch.no_grad()
    def inverse_numpy(self, field_nhwc: np.ndarray) -> np.ndarray:
        was_train = self.training
        self.eval()
        t = torch.from_numpy(np.asarray(field_nhwc, dtype=np.float32)).unsqueeze(0)
        y = self.inverse(nhwc_to_nchw(t.to(next(self.parameters()).device)))
        self.train(was_train)
        return nchw_to_nhwc(y).cpu().numpy().astype(np.float64)[0]


def load_whitener(ckpt_path: Path, device: str) -> LearnedBlockWhitener:
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    cfg = ckpt.get("whitener", {})
    model = LearnedBlockWhitener(
        hw=int(cfg.get("hw", 256)),
        channels=int(cfg.get("channels", 3)),
        block_size=int(cfg.get("block_size", 256)),
        gamma=float(cfg.get("gamma", 0.8)),
        perm_seed=int(cfg.get("perm_seed", 20260723)),
    )
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device).eval()
    print(f"loaded LearnedWhitener epoch={ckpt.get('epoch')} from {ckpt_path}")
    return model
