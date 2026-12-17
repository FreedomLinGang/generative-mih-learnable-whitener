"""Real AutoencoderKL wrapper (FLUX / SD), NHWC numpy API."""
from __future__ import annotations

from typing import Optional

import numpy as np


class DiffusersVAE:
    def __init__(
        self,
        model_id: str = "black-forest-labs/FLUX.1-dev",
        subfolder: Optional[str] = "vae",
        device: Optional[str] = None,
        dtype: str = "float32",
        local_files_only: bool = True,
        batch_size: int = 2,
        token: Optional[str] = None,
    ):
        import os
        import torch
        from diffusers import AutoencoderKL

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.dtype = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }[dtype]
        token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        kwargs = dict(torch_dtype=self.dtype, local_files_only=local_files_only)
        if token:
            kwargs["token"] = token

        if subfolder:
            try:
                self.vae = AutoencoderKL.from_pretrained(model_id, subfolder=subfolder, **kwargs)
                self.model_id = f"{model_id}/{subfolder}"
            except Exception:
                self.vae = AutoencoderKL.from_pretrained(model_id, **kwargs)
                self.model_id = model_id
        else:
            self.vae = AutoencoderKL.from_pretrained(model_id, **kwargs)
            self.model_id = model_id

        self.vae.to(self.device).eval()
        self.scale = 8
        self.latent_ch = int(self.vae.config.latent_channels)
        self.scaling_factor = float(self.vae.config.scaling_factor)

    def _nchw(self, images: np.ndarray):
        torch = self.torch
        x = images.astype(np.float32)
        if x.ndim == 3:
            x = x[None]
        t = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous() * 2.0 - 1.0
        return t.to(self.device, dtype=self.dtype)

    def encode(self, images: np.ndarray) -> np.ndarray:
        torch = self.torch
        single = images.ndim == 3
        if single:
            images = images[None]
        outs = []
        with torch.no_grad():
            for i in range(0, images.shape[0], self.batch_size):
                t = self._nchw(images[i : i + self.batch_size])
                z = self.vae.encode(t).latent_dist.mean * self.scaling_factor
                outs.append(z.float().cpu().permute(0, 2, 3, 1).numpy())
        lat = np.concatenate(outs, 0).astype(np.float64)
        return lat[0] if single else lat

    def decode(self, latents: np.ndarray) -> np.ndarray:
        torch = self.torch
        single = latents.ndim == 3
        if single:
            latents = latents[None]
        outs = []
        with torch.no_grad():
            for i in range(0, latents.shape[0], self.batch_size):
                t = torch.from_numpy(latents[i : i + self.batch_size].astype(np.float32))
                t = t.permute(0, 3, 1, 2).contiguous().to(self.device, dtype=self.dtype)
                img = self.vae.decode(t / self.scaling_factor).sample
                img = ((img.float().cpu().clamp(-1, 1) + 1) / 2).permute(0, 2, 3, 1).numpy()
                outs.append(img)
        imgs = np.concatenate(outs, 0).astype(np.float64)
        return imgs[0] if single else imgs
