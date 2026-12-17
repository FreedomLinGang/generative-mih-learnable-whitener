"""True pixel-space Rectified Flow: noise <-> natural image @256."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rf_f1 import VelocityNet


class PixelRFReal:
    """
    Train RF on faces: x0~N(0,I), x1=image in [-1,1].
    generate(z): integrate 0->1 -> y in [0,1]
    invert(y): integrate 1->0 -> z
    """

    def __init__(
        self,
        device: Optional[str] = None,
        steps: int = 40,
        base_ch: int = 64,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.steps = steps
        self.net = VelocityNet(base_ch=base_ch).to(self.device)
        self.opt = None
        self.model_id = "PixelRFReal-face256"

    def _img01_to_x(self, y01: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(np.asarray(y01, dtype=np.float32))
        if t.ndim == 3:
            t = t.unsqueeze(0)
        return (t.permute(0, 3, 1, 2).contiguous() * 2 - 1).to(self.device)

    def _x_to_img01(self, x: torch.Tensor) -> np.ndarray:
        y = ((x.float().clamp(-1, 1) + 1) / 2).permute(0, 2, 3, 1).cpu().numpy()
        return y.astype(np.float64)[0]

    def _z_to_x(self, z: np.ndarray) -> torch.Tensor:
        if z.ndim == 3:
            z = z[None]
        return (
            torch.from_numpy(z.astype(np.float32))
            .permute(0, 3, 1, 2)
            .contiguous()
            .to(self.device)
        )

    def _x_to_z(self, x: torch.Tensor) -> np.ndarray:
        return x.detach().float().permute(0, 2, 3, 1).cpu().numpy().astype(np.float64)[0]

    def train_step(self, imgs01: torch.Tensor) -> float:
        """imgs01: (B,3,H,W) in [0,1]."""
        self.net.train()
        if self.opt is None:
            self.opt = torch.optim.AdamW(self.net.parameters(), lr=2e-4, weight_decay=1e-4)
        x1 = imgs01.to(self.device) * 2 - 1
        x0 = torch.randn_like(x1)
        b = x1.shape[0]
        t = torch.rand(b, device=self.device)
        xt = (1.0 - t)[:, None, None, None] * x0 + t[:, None, None, None] * x1
        target = x1 - x0
        pred = self.net(xt, t)
        loss = F.mse_loss(pred, target)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
        self.opt.step()
        return float(loss.item())

    @torch.no_grad()
    def generate(self, z: np.ndarray) -> np.ndarray:
        x = self._z_to_x(z)
        dt = 1.0 / self.steps
        self.net.eval()
        for k in range(self.steps):
            t = torch.full((x.shape[0],), k * dt, device=self.device)
            v = self.net(x, t)
            x = x + dt * v
        return self._x_to_img01(x)

    @torch.no_grad()
    def invert(self, y01: np.ndarray) -> np.ndarray:
        x = self._img01_to_x(y01)
        dt = 1.0 / self.steps
        self.net.eval()
        for k in range(self.steps):
            t = torch.full((x.shape[0],), 1.0 - k * dt, device=self.device)
            v = self.net(x, t)
            x = x - dt * v
        return self._x_to_z(x)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"net": self.net.state_dict(), "steps": self.steps}, path)

    def load(self, path: Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.net.load_state_dict(ckpt["net"])
        self.steps = int(ckpt.get("steps", self.steps))
        self.net.to(self.device).eval()
