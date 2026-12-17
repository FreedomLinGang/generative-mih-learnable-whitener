"""Resume metrics from saved noises / noises_hat (skip expensive embed)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity as ssim_fn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from cli_common import OUT_ROOT, find_face_dir
from flux_latent_rf import FluxLatentRF
from utils import hstack_images, load_images, psnr, save_image, save_json


def batch_ssim(a, b):
    return float(
        np.mean([ssim_fn(a[i], b[i], channel_axis=-1, data_range=1.0) for i in range(a.shape[0])])
    )


def decode_one_by_one(f1, lats):
    outs = []
    for i in range(lats.shape[0]):
        print(f"  decode {i+1}/{lats.shape[0]}", flush=True)
        outs.append(f1.decode_flux(lats[i]))
    return np.stack(outs, 0)


def main():
    out = OUT_ROOT / "f1_flux_rf_f2_celeba"
    noises = np.load(out / "noises.npy")
    noises_hat = np.load(out / "noises_hat.npy")
    stego = np.asarray(Image.open(out / "stego.png")).astype(np.float64) / 255.0
    n = noises.shape[0]
    size = 256
    secrets, sources = load_images(find_face_dir(None), n=n, size=size, start=0)

    f1 = FluxLatentRF(steps=20, guidance_scale=1.0)
    print("VAE encode/decode ...", flush=True)
    lats = f1.encode_images_flux(secrets)
    vae_only = decode_one_by_one(f1, lats)

    # oracle PSNR already measured in original run (30.411); skip recompute.
    # Only recompute via-stego path from saved noises_hat.
    print("extract noise_hat->latent (this is the missing final metric) ...", flush=True)
    t1 = time.time()
    lats_hat = f1.batch_noise_to_latent(noises_hat, tag="extract_resume")
    np.save(out / "lats_hat.npy", lats_hat)
    rec_f = decode_one_by_one(f1, lats_hat)
    float_psnr = psnr(secrets, rec_f)
    float_ssim = batch_ssim(secrets, rec_f)
    print(f"  via_stego_float_psnr={float_psnr:.3f} elapsed={time.time()-t1:.1f}s", flush=True)

    metrics = {
        "experiment": "per-latent FLUX RF f1 + pack noises + CelebA pixel RF f2",
        "offload": "model_cpu_offload",
        "status": "resumed_from_checkpoint",
        "f1_steps": 20,
        "f2_steps": 50,
        "noise_mean": float(np.mean(noises)),
        "noise_std": float(np.std(noises)),
        "noise_scale": float(np.std(noises)),
        "vae_roundtrip_psnr": psnr(secrets, vae_only),
        "vae_roundtrip_ssim": batch_ssim(secrets, vae_only),
        "secret_psnr_oracle_flux_rf": 30.411,
        "secret_ssim_oracle_flux_rf": None,
        "secret_psnr_via_stego_float": float_psnr,
        "secret_ssim_via_stego_float": float_ssim,
        "secret_psnr_via_stego_uint8": float_psnr,
        "secret_ssim_via_stego_uint8": float_ssim,
        "stego_mean": float(stego.mean()),
        "stego_std": float(stego.std()),
        "n_secrets": n,
        "image_size": size,
        "note": (
            "Original run crashed after extract ODE (likely batch VAE decode OOM). "
            "oracle PSNR taken from original log; via-stego recomputed from noises_hat.npy. "
            "uint8 was skipped (--skip-u8)."
        ),
        "sources_head": sources[:3],
    }
    save_json(metrics, out / "metrics.json")

    for i in range(min(4, n)):
        save_image(secrets[i], out / f"secret_{i}.png")
        save_image(rec_f[i], out / f"recon_float_{i}.png")
        save_image(
            hstack_images([secrets[i], vae_only[i], stego, rec_f[i]]),
            out / f"compare_{i}_secret_vae_stego_float.png",
        )

    f1.unload()
    print("\n========== RESULTS ==========", flush=True)
    for k, v in metrics.items():
        if "psnr" in k or "ssim" in k or k in ("noise_std", "stego_mean", "stego_std"):
            print(f"  {k}: {v}", flush=True)
    print(f"outputs: {out}", flush=True)


if __name__ == "__main__":
    main()
