"""
End-to-end @256 with:
  f1 = Gaussianizing RF (trained) or exact ortho
  f2 = official pretrained CelebA-HQ pixel Rectified Flow
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity as ssim_fn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from cli_common import OUT_ROOT, find_face_dir
from exact_flows import make_f1
from pipeline import ExpConfig, Stego256Pipeline
from pixel_invert import NoiseScaledF2
from pretrained_pixel_rf import PretrainedCelebaHQRF
from rf_f1 import GaussianizingRF
from utils import capacity_n, hstack_images, load_images, psnr, save_image, save_json
from vae_wrapper import DiffusersVAE


def batch_ssim(a: np.ndarray, b: np.ndarray) -> float:
    return float(
        np.mean(
            [
                ssim_fn(a[i], b[i], channel_axis=-1, data_range=1.0)
                for i in range(a.shape[0])
            ]
        )
    )


def build_f1(args, device: str, cover_shape):
    ckpt = OUT_ROOT / "f1_rf_gauss" / "f1_rf.pt"
    if ckpt.exists() and not args.f1_ortho:
        rf = GaussianizingRF(device=device, steps=args.f1_steps)
        rf.load(ckpt)
        print(f"f1 = GaussianizingRF from {ckpt}")
        return rf, "GaussianizingRF"
    f1 = make_f1(int(np.prod(cover_shape)), key=20260729, block=256)
    print("f1 = exact ortho/perm-scale")
    return f1, "exact_ortho"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgs", type=str, default=None)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--preview", type=int, default=4)
    ap.add_argument("--f2-steps", type=int, default=50)
    ap.add_argument("--f1-steps", type=int, default=40)
    ap.add_argument("--f1-ortho", action="store_true")
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--ckpt", type=str, default=None, help="path to CelebA HQ.pth")
    args = ap.parse_args()

    imgs = find_face_dir(args.imgs)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = OUT_ROOT / "f2_pretrained_rf"
    out.mkdir(parents=True, exist_ok=True)
    print(f"imgs={imgs} device={device} out={out}")

    vae = DiffusersVAE(
        model_id="black-forest-labs/FLUX.1-dev",
        subfolder="vae",
        device=device,
        batch_size=2,
        local_files_only=True,
    )
    n = capacity_n(args.size, 8, vae.latent_ch, 3)
    cover_shape = (args.size, args.size, 3)
    secrets, sources = load_images(imgs, n=n, size=args.size, start=0)
    print(f"N={n} secrets loaded")

    f1, f1_name = build_f1(args, device, cover_shape)
    f2_raw = PretrainedCelebaHQRF(ckpt=args.ckpt, device=device, steps=args.f2_steps)

    cfg = ExpConfig(image_size=args.size, latent_ch=vae.latent_ch, pack_mode="reshape")
    pipe0 = Stego256Pipeline(vae, NoiseScaledF2(f2_raw, 1.0), cfg)
    pipe0.f1 = f1
    lats = vae.encode(secrets)
    packed = pipe0._pack(lats)
    z = f1.forward(packed)
    z = np.asarray(z).reshape(cover_shape)
    scale = max(float(np.std(z)), 1e-3)
    f2 = NoiseScaledF2(f2_raw, scale=scale)
    pipe = Stego256Pipeline(vae, f2, cfg)
    pipe.f1 = f1
    print(f"noise_scale={scale:.4f}")

    # generative sanity check
    z_g = np.random.default_rng(0).standard_normal(cover_shape).astype(np.float64)
    y_g = f2_raw.generate(z_g)
    save_image(y_g, out / "sample_from_pure_gaussian.png")
    print(f"pure-gauss sample mean={y_g.mean():.3f} std={y_g.std():.3f}")

    vae_only = vae.decode(lats)
    stego, aux = pipe.embed(secrets)
    rec_z = pipe.extract_from_z(aux["z"])
    rec_f = pipe.extract(stego)
    save_image(stego, out / "stego.png")
    stego_u8 = np.asarray(Image.open(out / "stego.png")).astype(np.float64) / 255.0
    rec_u8 = pipe.extract(stego_u8)

    def prev(x):
        lo, hi = np.percentile(x, 1), np.percentile(x, 99)
        return np.clip((x - lo) / (hi - lo + 1e-8), 0, 1)

    save_image(prev(aux["z"]), out / "z_preview.png")

    metrics = {
        "experiment": "f1 + pretrained CelebA-HQ pixel RF f2",
        "f1": f1_name,
        "f2": "PretrainedCelebaHQRF",
        "f2_model": f2_raw.model_id,
        "f2_steps": args.f2_steps,
        "noise_scale": scale,
        "z_mean": float(np.mean(aux["z"])),
        "z_std": float(np.std(aux["z"])),
        "vae_roundtrip_psnr": psnr(secrets, vae_only),
        "vae_roundtrip_ssim": batch_ssim(secrets, vae_only),
        "secret_psnr_oracle_z": psnr(secrets, rec_z),
        "secret_ssim_oracle_z": batch_ssim(secrets, rec_z),
        "secret_psnr_via_stego_float": psnr(secrets, rec_f),
        "secret_ssim_via_stego_float": batch_ssim(secrets, rec_f),
        "secret_psnr_via_stego_uint8": psnr(secrets, rec_u8),
        "secret_ssim_via_stego_uint8": batch_ssim(secrets, rec_u8),
        "stego_mean": float(stego.mean()),
        "stego_std": float(stego.std()),
        "n_secrets": n,
        "image_size": args.size,
        "sources_head": sources[:3],
    }
    save_json(metrics, out / "metrics.json")

    for i in range(min(args.preview, secrets.shape[0])):
        save_image(secrets[i], out / f"secret_{i}.png")
        save_image(rec_f[i], out / f"recon_float_{i}.png")
        save_image(rec_u8[i], out / f"recon_u8_{i}.png")
        save_image(
            hstack_images([secrets[i], vae_only[i], rec_z[i], stego, rec_f[i], rec_u8[i]]),
            out / f"compare_{i}_secret_vae_oracleZ_stego_float_u8.png",
        )

    print("\n========== RESULTS ==========")
    for k in (
        "vae_roundtrip_psnr",
        "secret_psnr_oracle_z",
        "secret_psnr_via_stego_float",
        "secret_psnr_via_stego_uint8",
        "secret_ssim_via_stego_float",
        "stego_mean",
        "stego_std",
    ):
        print(f"  {k}: {metrics[k]}")
    print(f"outputs: {out}")


if __name__ == "__main__":
    main()
