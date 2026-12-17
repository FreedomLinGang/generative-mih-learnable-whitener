"""Real Diffusers AutoencoderKL wrapper (SD1.5 / SDXL VAE), MockVAE-compatible API."""
from __future__ import annotations

from typing import Optional

import numpy as np


class DiffusersVAE:
    """
    images (N,H,W,3) in [0,1]  <->  latents (N,h,w,4) float64 numpy (NHWC)
    Uses deterministic posterior mean (no sampling) for stego reproducibility.
    """

    def __init__(
        self,
        model_id: str = "stabilityai/sd-vae-ft-mse",
        device: Optional[str] = None,
        dtype: str = "float32",
        local_files_only: bool = True,
        batch_size: int = 4,
    ):
        import torch
        from diffusers import AutoencoderKL

        self.torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.batch_size = batch_size
        torch_dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[
            dtype
        ]
        self.dtype = torch_dtype

        try:
            self.vae = AutoencoderKL.from_pretrained(
                model_id, torch_dtype=torch_dtype, local_files_only=local_files_only
            )
        except OSError:
            # fallback: SD1.5 subfolder
            self.vae = AutoencoderKL.from_pretrained(
                "runwayml/stable-diffusion-v1-5",
                subfolder="vae",
                torch_dtype=torch_dtype,
                local_files_only=local_files_only,
            )
            model_id = "runwayml/stable-diffusion-v1-5/vae"

        self.vae.to(device)
        self.vae.eval()
        self.model_id = model_id
        self.scale = 8  # SD1.5 / SDXL spatial factor
        self.latent_ch = int(self.vae.config.latent_channels)
        self.scaling_factor = float(self.vae.config.scaling_factor)

    def _to_nchw(self, images: np.ndarray):
        torch = self.torch
        x = images.astype(np.float32)
        if x.ndim == 3:
            x = x[None]
        # [0,1] -> [-1,1]
        t = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()
        t = t * 2.0 - 1.0
        return t.to(device=self.device, dtype=self.dtype)

    def encode(self, images: np.ndarray) -> np.ndarray:
        torch = self.torch
        single = images.ndim == 3
        if single:
            images = images[None]
        n = images.shape[0]
        outs = []
        with torch.no_grad():
            for i in range(0, n, self.batch_size):
                batch = self._to_nchw(images[i : i + self.batch_size])
                posterior = self.vae.encode(batch).latent_dist
                # deterministic
                z = posterior.mean * self.scaling_factor
                z = z.float().cpu().permute(0, 2, 3, 1).numpy()
                outs.append(z)
        lat = np.concatenate(outs, axis=0).astype(np.float64)
        return lat[0] if single else lat

    def decode(self, latents: np.ndarray) -> np.ndarray:
        torch = self.torch
        single = latents.ndim == 3
        if single:
            latents = latents[None]
        n = latents.shape[0]
        outs = []
        with torch.no_grad():
            for i in range(0, n, self.batch_size):
                z = latents[i : i + self.batch_size].astype(np.float32)
                t = torch.from_numpy(z).permute(0, 3, 1, 2).contiguous()
                t = t.to(device=self.device, dtype=self.dtype)
                t = t / self.scaling_factor
                img = self.vae.decode(t).sample
                img = (img.float().cpu().clamp(-1, 1) + 1.0) / 2.0
                img = img.permute(0, 2, 3, 1).numpy()
                outs.append(img)
        imgs = np.concatenate(outs, axis=0).astype(np.float64)
        return imgs[0] if single else imgs
