"""Rectified Flow f1: push packed VAE payload P toward N(0,I)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t in [0,1], shape (B,)
        half = self.dim // 2
        freqs = torch.exp(
            -np.log(10000) * torch.arange(half, device=t.device, dtype=t.dtype) / max(half - 1, 1)
        )
        args = t.float()[:, None] * freqs[None]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, ch: int, tdim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, ch)
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.t_proj = nn.Linear(tdim, ch)

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.t_proj(F.silu(temb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return x + h


class VelocityNet(nn.Module):
    """Compact velocity field v_theta(x,t) for 3-channel 256 maps."""

    def __init__(self, base_ch: int = 64, tdim: int = 128):
        super().__init__()
        self.time = SinusoidalTimeEmb(tdim)
        self.t_mlp = nn.Sequential(nn.Linear(tdim, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.in_conv = nn.Conv2d(3, base_ch, 3, padding=1)
        self.down1 = nn.Conv2d(base_ch, base_ch * 2, 4, stride=2, padding=1)
        self.down2 = nn.Conv2d(base_ch * 2, base_ch * 4, 4, stride=2, padding=1)
        self.b0 = ResBlock(base_ch, tdim)
        self.b1 = ResBlock(base_ch * 2, tdim)
        self.b2 = ResBlock(base_ch * 4, tdim)
        self.mid = ResBlock(base_ch * 4, tdim)
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 4, stride=2, padding=1)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, 4, stride=2, padding=1)
        self.b1u = ResBlock(base_ch * 2, tdim)
        self.b0u = ResBlock(base_ch, tdim)
        self.out = nn.Sequential(
            nn.GroupNorm(8, base_ch),
            nn.SiLU(),
            nn.Conv2d(base_ch, 3, 3, padding=1),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        temb = self.t_mlp(self.time(t))
        h0 = self.in_conv(x)
        h0 = self.b0(h0, temb)
        h1 = self.b1(self.down1(h0), temb)
        h2 = self.b2(self.down2(h1), temb)
        h2 = self.mid(h2, temb)
        u1 = self.b1u(self.up2(h2) + h1, temb)
        u0 = self.b0u(self.up1(u1) + h0, temb)
        return self.out(u0)


@dataclass
class RFNormStats:
    mean: float = 0.0
    std: float = 1.0

    def encode(self, p: np.ndarray) -> np.ndarray:
        return (p - self.mean) / max(self.std, 1e-6)

    def decode(self, x: np.ndarray) -> np.ndarray:
        return x * max(self.std, 1e-6) + self.mean


class GaussianizingRF:
    """
    Rectified Flow: data x0=normalize(P) -> x1=eps~N(0,I)
    forward (embed): integrate t:0->1  => z ≈ gaussian
    inverse (extract): integrate t:1->0 => P
    """

    def __init__(
        self,
        device: Optional[str] = None,
        steps: int = 40,
        base_ch: int = 64,
        stats: Optional[RFNormStats] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.steps = steps
        self.net = VelocityNet(base_ch=base_ch).to(self.device)
        self.stats = stats or RFNormStats()
        self.opt = None

    def _to_bchw(self, x: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(np.asarray(x, dtype=np.float32))
        if t.ndim == 3:
            t = t.unsqueeze(0)
        return t.permute(0, 3, 1, 2).contiguous().to(self.device)

    def _to_hwc(self, t: torch.Tensor) -> np.ndarray:
        return t.detach().float().permute(0, 2, 3, 1).cpu().numpy().astype(np.float64)[0]

    @torch.no_grad()
    def forward(self, packed: np.ndarray) -> np.ndarray:
        """P (H,W,3) -> z (H,W,3)."""
        x = self._to_bchw(self.stats.encode(packed))
        dt = 1.0 / self.steps
        self.net.eval()
        for k in range(self.steps):
            t = torch.full((x.shape[0],), k * dt, device=self.device)
            v = self.net(x, t)
            x = x + dt * v
        return self._to_hwc(x)

    @torch.no_grad()
    def inverse(self, z: np.ndarray) -> np.ndarray:
        """z (H,W,3) -> P (H,W,3)."""
        x = self._to_bchw(z)
        dt = 1.0 / self.steps
        self.net.eval()
        for k in range(self.steps):
            t = torch.full((x.shape[0],), 1.0 - k * dt, device=self.device)
            v = self.net(x, t)
            x = x - dt * v
        return self.stats.decode(self._to_hwc(x))

    def train_step(self, p_batch: torch.Tensor) -> float:
        """
        p_batch: (B,3,H,W) already normalized.
        x_t = (1-t) x0 + t eps; target v* = eps - x0
        """
        self.net.train()
        if self.opt is None:
            self.opt = torch.optim.AdamW(self.net.parameters(), lr=2e-4, weight_decay=1e-4)
        b = p_batch.shape[0]
        x0 = p_batch.to(self.device)
        eps = torch.randn_like(x0)
        t = torch.rand(b, device=self.device)
        xt = (1.0 - t)[:, None, None, None] * x0 + t[:, None, None, None] * eps
        target = eps - x0
        pred = self.net(xt, t)
        loss = F.mse_loss(pred, target)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
        self.opt.step()
        return float(loss.item())

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "net": self.net.state_dict(),
                "mean": self.stats.mean,
                "std": self.stats.std,
                "steps": self.steps,
            },
            path,
        )

    def load(self, path: Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.net.load_state_dict(ckpt["net"])
        self.stats = RFNormStats(mean=float(ckpt["mean"]), std=float(ckpt["std"]))
        self.steps = int(ckpt.get("steps", self.steps))
        self.net.to(self.device).eval()
