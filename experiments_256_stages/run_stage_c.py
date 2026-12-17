"""Stage C: end-to-end preferred stack @256 — FLUX VAE + f1 exact + best f2 from Stage B."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from cli_common import OUT_ROOT, add_common_args, find_face_dir
from pipeline import ExpConfig, Stego256Pipeline
from pixel_invert import NoiseScaledF2, PixelDDIM256, PixelRFProxy256
from utils import hstack_images, load_images, psnr, save_image, save_json
from vae_wrapper import DiffusersVAE


def pick_backend_name(args) -> str:
    summary = OUT_ROOT / "stage_b" / "summary.json"
    if args.f2 == "auto" and summary.exists():
        data = json.loads(summary.read_text(encoding="utf-8"))
        runs = [r for r in data.get("runs", []) if "secret_psnr_via_stego_float" in r]
        if runs:
            best = max(runs, key=lambda r: r["secret_psnr_via_stego_float"])
            print(
                f"auto-selected f2 from Stage B: {best['backend']} "
                f"(psnr={best['secret_psnr_via_stego_float']:.3f})"
            )
            return best["backend"]
    if args.f2 == "auto":
        return "ddim"
    return args.f2


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--f2", choices=["auto", "ddim", "rf_proxy"], default="auto")
    args = ap.parse_args()
    imgs = find_face_dir(args.imgs)
    out = OUT_ROOT / "stage_c"
    out.mkdir(parents=True, exist_ok=True)

    backend = pick_backend_name(args)
    raw = (
        PixelDDIM256(device=args.device, steps=args.steps)
        if backend == "ddim"
        else PixelRFProxy256(device=args.device, steps=args.steps)
    )
    print(f"\n=== Stage C end-to-end backend={backend} steps={args.steps} ===")
    print(f"imgs={imgs}")

    vae = DiffusersVAE(
        model_id="black-forest-labs/FLUX.1-dev",
        subfolder="vae",
        device=args.device,
        batch_size=2,
        local_files_only=True,
    )
    cfg = ExpConfig(image_size=args.size, latent_ch=16, pack_mode="reshape")
    pipe = Stego256Pipeline(vae, NoiseScaledF2(raw, 1.0), cfg)
    secrets, sources = load_images(imgs, n=pipe.n, size=args.size, start=args.start)

    lats = vae.encode(secrets)
    packed = pipe._pack(lats)
    z = pipe.f1.forward(packed).reshape(pipe.cover_shape)
    scale = max(float(np.std(z)), 1e-3)
    pipe.f2 = NoiseScaledF2(raw, scale)
    print(f"noise_scale={scale:.4f}")

    vae_only = vae.decode(lats)
    stego, aux = pipe.embed(secrets)
    rec_f = pipe.extract(stego)
    save_image(stego, out / "stego.png")
    stego_u8 = np.asarray(Image.open(out / "stego.png")).astype(np.float64) / 255.0
    rec_u8 = pipe.extract(stego_u8)
    rec_z = pipe.extract_from_z(aux["z"])

    metrics = {
        "stage": "C_e2e",
        "priority": "secret_recovery_quality",
        "image_size": args.size,
        "vae": vae.model_id,
        "f2_backend": backend,
        "f2_model": getattr(raw, "model_id", None),
        "steps": args.steps,
        "noise_scale": scale,
        "n_secrets": pipe.n,
        "latent_shape": list(pipe.latent_shape),
        "vae_roundtrip_psnr": psnr(secrets, vae_only),
        "secret_psnr_oracle_z": psnr(secrets, rec_z),
        "secret_psnr_via_stego_float": psnr(secrets, rec_f),
        "secret_psnr_via_stego_uint8": psnr(secrets, rec_u8),
        "vs_vae_only_float": psnr(vae_only, rec_f),
        "sources_head": sources[:3],
        "recipe": "FLUX-VAE -> pack(N=12) -> f1(exact) -> noise-scaled f2(DDIM|RF-proxy)",
    }
    save_json(metrics, out / "metrics.json")
    for i in range(min(args.preview, pipe.n)):
        save_image(secrets[i], out / f"secret_{i}.png")
        save_image(rec_f[i], out / f"recon_float_{i}.png")
        save_image(
            hstack_images([secrets[i], vae_only[i], rec_f[i], rec_u8[i]]),
            out / f"compare_{i}_secret_vae_float_u8.png",
        )
    print({k: v for k, v in metrics.items() if k != "sources_head"})
    print(f"Stage C done -> {out}")


if __name__ == "__main__":
    main()
