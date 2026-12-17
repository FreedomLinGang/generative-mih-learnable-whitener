"""Pixel-space DDIM generate/invert and RF-Euler proxy @256."""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch


def _load_celebahq_unet(model_id: str, device: str, dtype: torch.dtype):
    from diffusers import DDPMPipeline, DDIMScheduler

    pipe = DDPMPipeline.from_pretrained(model_id)
    unet = pipe.unet.to(device=device, dtype=dtype)
    unet.eval()
    scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    return unet, scheduler


class NoiseScaledF2:
    """Exact outer scale so payload z matches model noise magnitude."""

    def __init__(self, inner, scale: float = 1.0):
        self.inner = inner
        self.scale = float(scale)
        self.model_id = getattr(inner, "model_id", None)

    def generate(self, z: np.ndarray) -> np.ndarray:
        return self.inner.generate(z / self.scale)

    def invert(self, y: np.ndarray) -> np.ndarray:
        return self.inner.invert(y) * self.scale


class PixelDDIM256:
    """Deterministic DDIM (eta=0). y in [0,1] HWC; z model-space noise HWC ~ N(0,I)."""

    def __init__(
        self,
        model_id: str = "google/ddpm-ema-celebahq-256",
        device: Optional[str] = None,
        steps: int = 50,
        dtype: str = "float32",
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if dtype == "float16" else torch.float32
        self.unet, self.scheduler = _load_celebahq_unet(model_id, self.device, self.dtype)
        self.scheduler.set_timesteps(steps)
        self.steps = steps
        self.model_id = model_id
        self.init_noise_sigma = float(getattr(self.scheduler, "init_noise_sigma", 1.0))

    def _img_to_x(self, y01: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(np.asarray(y01, dtype=np.float32))
        if x.ndim == 3:
            x = x.unsqueeze(0)
        return (x.permute(0, 3, 1, 2).contiguous() * 2 - 1).to(self.device, self.dtype)

    def _x_to_img(self, x: torch.Tensor) -> np.ndarray:
        y = ((x.float().clamp(-1, 1) + 1) / 2).permute(0, 2, 3, 1).cpu().numpy()
        return y.astype(np.float64)[0]

    def _z_to_x(self, z: np.ndarray) -> torch.Tensor:
        if z.ndim == 3:
            z = z[None]
        x = (
            torch.from_numpy(z.astype(np.float32))
            .permute(0, 3, 1, 2)
            .contiguous()
            .to(self.device, self.dtype)
        )
        return x * self.init_noise_sigma

    def _x_to_z(self, x: torch.Tensor) -> np.ndarray:
        return (x.float() / self.init_noise_sigma).permute(0, 2, 3, 1).cpu().numpy().astype(
            np.float64
        )[0]

    @torch.no_grad()
    def generate(self, z: np.ndarray) -> np.ndarray:
        sample = self._z_to_x(z)
        for t in self.scheduler.timesteps:
            eps = self.unet(sample, t).sample
            sample = self.scheduler.step(eps, t, sample, eta=0.0).prev_sample
        return self._x_to_img(sample)

    @torch.no_grad()
    def invert(self, y01: np.ndarray) -> np.ndarray:
        """
        DDIM inversion: image (t≈0) -> noise (t≈T).
        Walk reversed denoising timesteps with eta=0 update.
        """
        sample = self._img_to_x(y01)
        # denoising order: t_N > ... > t_0; inversion: t_0 -> ... -> t_N
        ts = list(self.scheduler.timesteps.cpu().numpy())[::-1]
        alphas = self.scheduler.alphas_cumprod

        for i in range(len(ts) - 1):
            t = int(ts[i])
            t_next = int(ts[i + 1])
            eps = self.unet(sample, torch.tensor([t], device=self.device)).sample
            a_t = alphas[t].to(device=self.device, dtype=sample.dtype)
            a_next = alphas[t_next].to(device=self.device, dtype=sample.dtype)
            pred_x0 = (sample - (1.0 - a_t).sqrt() * eps) / a_t.sqrt().clamp(min=1e-8)
            sample = a_next.sqrt() * pred_x0 + (1.0 - a_next).sqrt() * eps
        return self._x_to_z(sample)

    @torch.no_grad()
    def roundtrip_noise_mse(self, z: np.ndarray) -> float:
        y = self.generate(z)
        z_hat = self.invert(y)
        return float(np.mean((z_hat - z) ** 2))


class PixelRFProxy256:
    """RF-Euler proxy using UNet epsilon as velocity (Stage B ablation)."""

    def __init__(
        self,
        model_id: str = "google/ddpm-ema-celebahq-256",
        device: Optional[str] = None,
        steps: int = 50,
        dtype: str = "float32",
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if dtype == "float16" else torch.float32
        self.unet, scheduler = _load_celebahq_unet(model_id, self.device, self.dtype)
        self.steps = steps
        self.model_id = model_id
        nt = getattr(self.unet.config, "num_train_timesteps", None)
        if nt is None:
            nt = getattr(scheduler.config, "num_train_timesteps", 1000)
        self.num_train = int(nt or 1000)

    def _disc(self, t01: float) -> torch.Tensor:
        d = int(np.clip((1.0 - t01) * (self.num_train - 1), 0, self.num_train - 1))
        return torch.tensor([d], device=self.device)

    @torch.no_grad()
    def generate(self, z: np.ndarray) -> np.ndarray:
        if z.ndim == 3:
            z = z[None]
        x = (
            torch.from_numpy(z.astype(np.float32))
            .permute(0, 3, 1, 2)
            .to(self.device, self.dtype)
        )
        dt = 1.0 / self.steps
        for k in range(self.steps):
            t = k * dt
            eps = self.unet(x, self._disc(t)).sample
            x = x - dt * eps
        y = ((x.float().clamp(-1, 1) + 1) / 2).permute(0, 2, 3, 1).cpu().numpy()
        return y.astype(np.float64)[0]

    @torch.no_grad()
    def invert(self, y01: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.asarray(y01, dtype=np.float32))
        if x.ndim == 3:
            x = x.unsqueeze(0)
        x = (x.permute(0, 3, 1, 2) * 2 - 1).to(self.device, self.dtype)
        dt = 1.0 / self.steps
        for k in range(self.steps):
            t = 1.0 - k * dt
            eps = self.unet(x, self._disc(t)).sample
            x = x + dt * eps
        return x.float().permute(0, 2, 3, 1).cpu().numpy().astype(np.float64)[0]

    @torch.no_grad()
    def roundtrip_noise_mse(self, z: np.ndarray) -> float:
        y = self.generate(z)
        z_hat = self.invert(y)
        return float(np.mean((z_hat - z) ** 2))
