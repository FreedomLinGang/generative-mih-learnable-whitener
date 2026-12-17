"""
Correct Scheme-C path @256 (model_cpu_offload):
  secrets -> VAE Enc -> per-latent FLUX RF (latent->noise)
       -> pack 12 noises -> f2 (pretrained CelebA pixel RF) -> stego
  extract: reverse
"""
from __future__ import annotations

import argparse
import gc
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
from packing import pack_reshape, unpack_reshape
from pixel_invert import NoiseScaledF2
from pretrained_pixel_rf import PretrainedCelebaHQRF
from utils import capacity_n, hstack_images, load_images, psnr, save_image, save_json


def batch_ssim(a: np.ndarray, b: np.ndarray) -> float:
    return float(
        np.mean(
            [
                ssim_fn(a[i], b[i], channel_axis=-1, data_range=1.0)
                for i in range(a.shape[0])
            ]
        )
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgs", type=str, default=None)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--preview", type=int, default=4)
    ap.add_argument("--f1-steps", type=int, default=20)
    ap.add_argument("--f2-steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=1.0)
    ap.add_argument("--skip-u8", action="store_true")
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    t0 = time.time()
    imgs = find_face_dir(args.imgs)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = OUT_ROOT / "f1_flux_rf_f2_celeba"
    out.mkdir(parents=True, exist_ok=True)
    print(f"imgs={imgs} device={device} out={out}", flush=True)
    print(
        f"config: f1_steps={args.f1_steps} f2_steps={args.f2_steps} "
        f"guidance={args.guidance} offload=model_cpu_offload",
        flush=True,
    )

    f1 = FluxLatentRF(
        steps=args.f1_steps,
        guidance_scale=args.guidance,
        device=device,
    )
    n = capacity_n(args.size, 8, f1.latent_ch, 3)
    cover_shape = (args.size, args.size, 3)
    latent_shape = (args.size // 8, args.size // 8, f1.latent_ch)
    secrets, sources = load_images(imgs, n=n, size=args.size, start=0)
    print(f"N={n} secrets loaded, cover={cover_shape}", flush=True)

    print("VAE encode (Flux scaling) ...", flush=True)
    lats = f1.encode_images_flux(secrets)
    vae_only = f1.decode_flux(lats)
    vae_psnr = psnr(secrets, vae_only)
    print(f"  vae_roundtrip_psnr={vae_psnr:.3f}", flush=True)

    print(f"f1: latent->noise for {n} latents ({args.f1_steps} steps each) ...", flush=True)
    t1 = time.time()
    noises = f1.batch_latent_to_noise(lats, tag="embed")
    np.save(out / "noises.npy", noises)
    print(
        f"  noise mean={noises.mean():.4f} std={noises.std():.4f} "
        f"elapsed={time.time()-t1:.1f}s",
        flush=True,
    )

    print("oracle: noise->latent->decode ...", flush=True)
    t2 = time.time()
    lats_from_noise = f1.batch_noise_to_latent(noises, tag="oracle")
    rec_oracle = f1.decode_flux(lats_from_noise)
    oracle_psnr = psnr(secrets, rec_oracle)
    print(f"  oracle_flux_rf_psnr={oracle_psnr:.3f} elapsed={time.time()-t2:.1f}s", flush=True)

    z = pack_reshape(noises, cover_shape)
    scale = max(float(np.std(z)), 1e-3)
    np.save(out / "z_packed.npy", z)

    # free GPU cache before loading CelebA RF (FLUX stays CPU-offloaded)
    gc.collect()
    torch.cuda.empty_cache()
    print("loading f2 CelebA-HQ pixel RF ...", flush=True)
    f2_raw = PretrainedCelebaHQRF(device=device, steps=args.f2_steps)
    f2 = NoiseScaledF2(f2_raw, scale=scale)

    z_g = np.random.default_rng(0).standard_normal(cover_shape).astype(np.float64)
    y_g = f2_raw.generate(z_g)
    save_image(y_g, out / "sample_from_pure_gaussian.png")

    print(f"f2 generate (noise_scale={scale:.4f}) ...", flush=True)
    stego = f2.generate(z)
    save_image(stego, out / "stego.png")

    print("f2 invert ...", flush=True)
    z_hat = f2.invert(stego)
    noises_hat = unpack_reshape(z_hat, n, latent_shape)
    np.save(out / "noises_hat.npy", noises_hat)

    # drop pixel RF before more FLUX steps
    del f2_raw, f2
    gc.collect()
    torch.cuda.empty_cache()

    print("extract: noise->latent->decode (float stego) ...", flush=True)
    t3 = time.time()
    lats_hat = f1.batch_noise_to_latent(noises_hat, tag="extract_f")
    rec_f = f1.decode_flux(lats_hat)
    float_psnr = psnr(secrets, rec_f)
    print(f"  via_stego_float_psnr={float_psnr:.3f} elapsed={time.time()-t3:.1f}s", flush=True)

    if args.skip_u8:
        rec_u8 = rec_f
        u8_psnr = float_psnr
        u8_ssim = batch_ssim(secrets, rec_f)
    else:
        stego_u8 = np.asarray(Image.open(out / "stego.png")).astype(np.float64) / 255.0
        # reload lightweight f2 invert only
        f2_raw = PretrainedCelebaHQRF(device=device, steps=args.f2_steps)
        f2 = NoiseScaledF2(f2_raw, scale=scale)
        z_u8 = f2.invert(stego_u8)
        del f2_raw, f2
        gc.collect()
        torch.cuda.empty_cache()
        noises_u8 = unpack_reshape(z_u8, n, latent_shape)
        print("extract: noise->latent->decode (uint8 stego) ...", flush=True)
        rec_u8 = f1.decode_flux(f1.batch_noise_to_latent(noises_u8, tag="extract_u8"))
        u8_psnr = psnr(secrets, rec_u8)
        u8_ssim = batch_ssim(secrets, rec_u8)
        print(f"  via_stego_uint8_psnr={u8_psnr:.3f}", flush=True)

    def prev(x):
        lo, hi = np.percentile(x, 1), np.percentile(x, 99)
        return np.clip((x - lo) / (hi - lo + 1e-8), 0, 1)

    save_image(prev(z), out / "z_packed_preview.png")
    save_image(prev(noises[0]), out / "noise0_preview.png")

    metrics = {
        "experiment": "per-latent FLUX RF f1 + pack noises + CelebA pixel RF f2",
        "offload": "model_cpu_offload",
        "f1": "FluxLatentRF",
        "f1_steps": args.f1_steps,
        "f1_guidance": args.guidance,
        "f2": "PretrainedCelebaHQRF",
        "f2_steps": args.f2_steps,
        "noise_scale": scale,
        "z_mean": float(np.mean(z)),
        "z_std": float(np.std(z)),
        "noise_mean": float(np.mean(noises)),
        "noise_std": float(np.std(noises)),
        "vae_roundtrip_psnr": vae_psnr,
        "vae_roundtrip_ssim": batch_ssim(secrets, vae_only),
        "secret_psnr_oracle_flux_rf": oracle_psnr,
        "secret_ssim_oracle_flux_rf": batch_ssim(secrets, rec_oracle),
        "secret_psnr_via_stego_float": float_psnr,
        "secret_ssim_via_stego_float": batch_ssim(secrets, rec_f),
        "secret_psnr_via_stego_uint8": u8_psnr,
        "secret_ssim_via_stego_uint8": u8_ssim,
        "stego_mean": float(stego.mean()),
        "stego_std": float(stego.std()),
        "n_secrets": n,
        "image_size": args.size,
        "elapsed_sec": float(time.time() - t0),
        "sources_head": sources[:3],
        "pipeline": (
            "secret -> FLUX-VAE Enc -> FluxLatentRF(latent->noise) xN "
            "-> pack -> CelebA-RF generate -> stego"
        ),
    }
    save_json(metrics, out / "metrics.json")

    for i in range(min(args.preview, secrets.shape[0])):
        save_image(secrets[i], out / f"secret_{i}.png")
        save_image(rec_oracle[i], out / f"recon_oracle_{i}.png")
        save_image(rec_f[i], out / f"recon_float_{i}.png")
        save_image(rec_u8[i], out / f"recon_u8_{i}.png")
        save_image(
            hstack_images(
                [secrets[i], vae_only[i], rec_oracle[i], stego, rec_f[i], rec_u8[i]]
            ),
            out / f"compare_{i}_secret_vae_oracleRF_stego_float_u8.png",
        )

    f1.unload()

    print("\n========== RESULTS ==========", flush=True)
    for k in (
        "vae_roundtrip_psnr",
        "secret_psnr_oracle_flux_rf",
        "secret_psnr_via_stego_float",
        "secret_psnr_via_stego_uint8",
        "secret_ssim_via_stego_float",
        "noise_std",
        "stego_mean",
        "stego_std",
        "elapsed_sec",
    ):
        print(f"  {k}: {metrics[k]}", flush=True)
    print(f"outputs: {out}", flush=True)


if __name__ == "__main__":
    main()
