"""FLUX.1-dev latent-space Rectified Flow: per-image latent <-> Gaussian noise."""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch


def _calculate_shift(image_seq_len, base_seq_len=256, max_seq_len=4096, base_shift=0.5, max_shift=1.15):
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    return image_seq_len * m + b


class FluxLatentRF:
    """
    f1 on each VAE latent (H/8, W/8, 16):
      latent_to_noise  (embed): clean Flux-scaled latent -> noise
      noise_to_latent  (extract): noise -> clean Flux-scaled latent

    Latents are NHWC float64 in *Flux transformer space*:
        z_flux = (z_vae_mean - shift_factor) * scaling_factor
    """

    def __init__(
        self,
        model_id: str = "black-forest-labs/FLUX.1-dev",
        device: Optional[str] = None,
        steps: int = 28,
        guidance_scale: float = 1.0,
        dtype: str = "bfloat16",
        max_sequence_length: int = 256,
        local_files_only: bool = True,
    ):
        from diffusers import FluxPipeline
        from diffusers.pipelines.flux.pipeline_flux import retrieve_timesteps

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.steps = int(steps)
        self.guidance_scale = float(guidance_scale)
        self.max_sequence_length = int(max_sequence_length)
        self._retrieve_timesteps = retrieve_timesteps
        self.torch_dtype = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[dtype]

        print(f"Loading FluxLatentRF from {model_id} (steps={self.steps}) ...")
        self.pipe = FluxPipeline.from_pretrained(
            model_id,
            torch_dtype=self.torch_dtype,
            local_files_only=local_files_only,
        )
        self.pipe.enable_model_cpu_offload()
        self.model_id = model_id

        self.scaling_factor = float(self.pipe.vae.config.scaling_factor)
        self.shift_factor = float(getattr(self.pipe.vae.config, "shift_factor", 0.0))
        self.vae_scale_factor = int(self.pipe.vae_scale_factor)
        self.latent_ch = int(self.pipe.vae.config.latent_channels)

        # null-text conditioning (unconditional RF path)
        with torch.no_grad():
            pe, ppe, tids = self.pipe.encode_prompt(
                prompt="",
                prompt_2=None,
                device="cuda" if self.device.startswith("cuda") else self.device,
                num_images_per_prompt=1,
                max_sequence_length=self.max_sequence_length,
            )
        self.prompt_embeds = pe
        self.pooled_prompt_embeds = ppe
        self.text_ids = tids
        print(
            f"  VAE scale={self.scaling_factor:.4f} shift={self.shift_factor:.4f} "
            f"ch={self.latent_ch} prompt_embeds={tuple(pe.shape)}"
        )

    # ---- convention helpers (match / convert DiffusersVAE wrapper) ----

    def our_to_flux(self, our_lat_nhwc: np.ndarray) -> np.ndarray:
        """our: mean*sf  ->  flux: (mean-shift)*sf"""
        return our_lat_nhwc - self.shift_factor * self.scaling_factor

    def flux_to_our(self, flux_lat_nhwc: np.ndarray) -> np.ndarray:
        return flux_lat_nhwc + self.shift_factor * self.scaling_factor

    def encode_images_flux(self, images01: np.ndarray) -> np.ndarray:
        """[0,1] NHWC -> Flux-scaled latents NHWC."""
        torch_mod = torch
        single = images01.ndim == 3
        if single:
            images01 = images01[None]
        x = torch_mod.from_numpy(images01.astype(np.float32)).permute(0, 3, 1, 2)
        x = (x * 2.0 - 1.0).to(device=self.pipe._execution_device, dtype=self.torch_dtype)
        with torch_mod.no_grad():
            posterior = self.pipe.vae.encode(x).latent_dist
            z = posterior.mean
            z = (z - self.shift_factor) * self.scaling_factor
        out = z.float().cpu().permute(0, 2, 3, 1).numpy().astype(np.float64)
        return out[0] if single else out

    def decode_flux(self, flux_lat_nhwc: np.ndarray) -> np.ndarray:
        """Flux-scaled latents NHWC -> [0,1] NHWC."""
        torch_mod = torch
        single = flux_lat_nhwc.ndim == 3
        if single:
            flux_lat_nhwc = flux_lat_nhwc[None]
        z = torch_mod.from_numpy(flux_lat_nhwc.astype(np.float32)).permute(0, 3, 1, 2)
        z = z.to(device=self.pipe._execution_device, dtype=self.torch_dtype)
        z = (z / self.scaling_factor) + self.shift_factor
        with torch_mod.no_grad():
            img = self.pipe.vae.decode(z).sample
        out = ((img.float().cpu().clamp(-1, 1) + 1) / 2).permute(0, 2, 3, 1).numpy().astype(np.float64)
        return out[0] if single else out

    def _spatial_to_packed(self, lat_nhwc: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
        """NHWC flux latent -> packed tokens + img ids. Returns packed, ids, pixel_h, pixel_w."""
        if lat_nhwc.ndim == 3:
            lat_nhwc = lat_nhwc[None]
        b, h, w, c = lat_nhwc.shape
        assert c == self.latent_ch
        pixel_h = h * self.vae_scale_factor
        pixel_w = w * self.vae_scale_factor
        x = torch.from_numpy(lat_nhwc.astype(np.float32)).permute(0, 3, 1, 2).contiguous()
        x = x.to(dtype=self.torch_dtype)
        # prepare_latents expects pixel size; packing uses latent h,w
        packed = self.pipe._pack_latents(x, b, c, h, w)
        ids = self.pipe._prepare_latent_image_ids(b, h // 2, w // 2, packed.device, self.torch_dtype)
        return packed, ids, pixel_h, pixel_w

    def _packed_to_spatial(self, packed: torch.Tensor, pixel_h: int, pixel_w: int) -> np.ndarray:
        lat = self.pipe._unpack_latents(packed, pixel_h, pixel_w, self.vae_scale_factor)
        return lat.float().cpu().permute(0, 2, 3, 1).numpy().astype(np.float64)[0]

    def _setup_schedule(self, packed: torch.Tensor, device):
        sigmas = np.linspace(1.0, 1.0 / self.steps, self.steps)
        mu = _calculate_shift(
            packed.shape[1],
            self.pipe.scheduler.config.get("base_image_seq_len", 256),
            self.pipe.scheduler.config.get("max_image_seq_len", 4096),
            self.pipe.scheduler.config.get("base_shift", 0.5),
            self.pipe.scheduler.config.get("max_shift", 1.15),
        )
        timesteps, _ = self._retrieve_timesteps(
            self.pipe.scheduler,
            self.steps,
            device,
            sigmas=sigmas,
            mu=mu,
        )
        # scheduler.sigmas has length steps+1
        sch_sigmas = self.pipe.scheduler.sigmas
        return timesteps, sch_sigmas

    def _velocity(self, latents: torch.Tensor, t: torch.Tensor, latent_image_ids: torch.Tensor) -> torch.Tensor:
        pipe = self.pipe
        device = latents.device
        if pipe.transformer.config.guidance_embeds:
            guidance = torch.full([latents.shape[0]], self.guidance_scale, device=device, dtype=torch.float32)
        else:
            guidance = None
        timestep = t.expand(latents.shape[0]).to(latents.dtype) / 1000.0
        return pipe.transformer(
            hidden_states=latents,
            timestep=timestep,
            guidance=guidance,
            pooled_projections=self.pooled_prompt_embeds.to(device=device, dtype=latents.dtype),
            encoder_hidden_states=self.prompt_embeds.to(device=device, dtype=latents.dtype),
            txt_ids=self.text_ids.to(device=device, dtype=latents.dtype),
            img_ids=latent_image_ids.to(device=device, dtype=latents.dtype),
            return_dict=False,
        )[0]

    @torch.no_grad()
    def noise_to_latent(self, noise_nhwc: np.ndarray, tag: str = "") -> np.ndarray:
        """Gaussian noise (NHWC Flux space) -> clean latent (NHWC Flux space)."""
        packed, ids, ph, pw = self._spatial_to_packed(noise_nhwc)
        device = self.pipe._execution_device
        packed = packed.to(device)
        ids = ids.to(device)
        timesteps, sch_sigmas = self._setup_schedule(packed, device)
        prefix = f"[{tag}] " if tag else ""

        for i, t in enumerate(timesteps):
            if i == 0 or (i + 1) % 5 == 0 or i + 1 == len(timesteps):
                print(f"  {prefix}noise→latent step {i+1}/{len(timesteps)}", flush=True)
            v = self._velocity(packed, t, ids)
            # Euler along decreasing sigma (official Flux / RF-Inversion style)
            dt = sch_sigmas[i] - sch_sigmas[i + 1]
            packed = packed + v * dt

        return self._packed_to_spatial(packed, ph, pw)

    @torch.no_grad()
    def latent_to_noise(self, lat_nhwc: np.ndarray, tag: str = "") -> np.ndarray:
        """Clean latent -> noise via reverse Euler of noise_to_latent."""
        packed, ids, ph, pw = self._spatial_to_packed(lat_nhwc)
        device = self.pipe._execution_device
        packed = packed.to(device)
        ids = ids.to(device)
        timesteps, sch_sigmas = self._setup_schedule(packed, device)
        prefix = f"[{tag}] " if tag else ""
        order = list(reversed(range(len(timesteps))))

        for j, i in enumerate(order):
            if j == 0 or (j + 1) % 5 == 0 or j + 1 == len(order):
                print(f"  {prefix}latent→noise step {j+1}/{len(order)}", flush=True)
            t = timesteps[i]
            v = self._velocity(packed, t, ids)
            dt = sch_sigmas[i] - sch_sigmas[i + 1]
            packed = packed - v * dt

        return self._packed_to_spatial(packed, ph, pw)

    def batch_latent_to_noise(self, lats: np.ndarray, tag: str = "embed") -> np.ndarray:
        outs = []
        for i in range(lats.shape[0]):
            print(f"=== {tag} latent→noise image {i+1}/{lats.shape[0]} ===", flush=True)
            outs.append(self.latent_to_noise(lats[i], tag=f"{tag}:{i}"))
        return np.stack(outs, 0)

    def batch_noise_to_latent(self, noises: np.ndarray, tag: str = "extract") -> np.ndarray:
        outs = []
        for i in range(noises.shape[0]):
            print(f"=== {tag} noise→latent image {i+1}/{noises.shape[0]} ===", flush=True)
            outs.append(self.noise_to_latent(noises[i], tag=f"{tag}:{i}"))
        return np.stack(outs, 0)

    def unload(self):
        """Free FLUX weights before loading other GPU models."""
        import gc

        try:
            self.pipe.to("cpu")
        except Exception:
            pass
        del self.pipe
        self.pipe = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("FluxLatentRF unloaded", flush=True)
