"""Stage B: FLUX VAE + exact f1 + pixel DDIM / RF-proxy inversion @256."""
from __future__ import annotations

import argparse
import gc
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


def _calibrate_scale(pipe_f1_z: np.ndarray) -> float:
    s = float(np.std(pipe_f1_z))
    return max(s, 1e-3)


def run_backend(name: str, f2_raw, imgs: Path, args) -> dict:
    out = OUT_ROOT / "stage_b" / name
    out.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Stage B [{name}] steps={args.steps} ===")

    vae = DiffusersVAE(
        model_id="black-forest-labs/FLUX.1-dev",
        subfolder="vae",
        device=args.device,
        batch_size=2,
        local_files_only=True,
    )
    cfg = ExpConfig(image_size=args.size, latent_ch=16, pack_mode="reshape")
    # temporary exact-scale probe with identity-scale wrapper
    probe = NoiseScaledF2(f2_raw, scale=1.0)
    pipe = Stego256Pipeline(vae, probe, cfg)
    secrets, sources = load_images(imgs, n=pipe.n, size=args.size, start=args.start)
    print(f"N={pipe.n} latent={pipe.latent_shape}")

    # calibrate noise scale from one embed's z (no f2 yet)
    lats = vae.encode(secrets)
    packed = pipe._pack(lats)
    z = pipe.f1.forward(packed).reshape(pipe.cover_shape)
    scale = _calibrate_scale(z)
    print(f"calibrated noise scale={scale:.4f} (z_std)")
    f2 = NoiseScaledF2(f2_raw, scale=scale)
    pipe.f2 = f2

    # pure gaussian roundtrip diagnostic
    z_gauss = np.random.default_rng(0).standard_normal(pipe.cover_shape).astype(np.float64)
    try:
        rt = float(f2_raw.roundtrip_noise_mse(z_gauss))
    except Exception as e:
        rt = -1.0
        print(f"roundtrip diag failed: {e}")
    print(f"gaussian z->y->z mse (unscaled inner)={rt:.6f}")

    vae_only = vae.decode(lats)
    stego, aux = pipe.embed(secrets)
    rec_z = pipe.extract_from_z(aux["z"])
    rec_f = pipe.extract(stego)
    save_image(stego, out / "stego.png")
    stego_u8 = np.asarray(Image.open(out / "stego.png")).astype(np.float64) / 255.0
    rec_u8 = pipe.extract(stego_u8)

    z_hat = pipe.f2.invert(stego)
    z_err = float(np.mean((z_hat - aux["z"]) ** 2))

    metrics = {
        "stage": "B_pixel_inversion",
        "backend": name,
        "f2_model": getattr(f2_raw, "model_id", None),
        "steps": args.steps,
        "noise_scale": scale,
        "gauss_roundtrip_mse": rt,
        "vae": vae.model_id,
        "n_secrets": pipe.n,
        "image_size": args.size,
        "z_mse_after_invert": z_err,
        "vae_roundtrip_psnr": psnr(secrets, vae_only),
        "secret_psnr_oracle_z": psnr(secrets, rec_z),
        "secret_psnr_via_stego_float": psnr(secrets, rec_f),
        "secret_psnr_via_stego_uint8": psnr(secrets, rec_u8),
        "vs_vae_only_float": psnr(vae_only, rec_f),
        "sources_head": sources[:3],
        "note": (
            "Quality-first FLUX VAE N=12. "
            "DDIM/RF-proxy are approximate; expect gap vs oracle_z."
        ),
    }
    save_json(metrics, out / "metrics.json")
    for i in range(min(args.preview, pipe.n)):
        save_image(
            hstack_images([secrets[i], vae_only[i], rec_f[i], rec_u8[i]]),
            out / f"compare_{i}_secret_vae_float_u8.png",
        )
    print({k: v for k, v in metrics.items() if k != "sources_head"})

    del vae, pipe, f2, f2_raw
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass
    return metrics


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--backend", nargs="*", default=["ddim", "rf_proxy"])
    args = ap.parse_args()
    imgs = find_face_dir(args.imgs)
    print(f"imgs={imgs}")

    results = []
    if "ddim" in args.backend:
        f2 = PixelDDIM256(device=args.device, steps=args.steps)
        results.append(run_backend("ddim", f2, imgs, args))
    if "rf_proxy" in args.backend:
        f2 = PixelRFProxy256(device=args.device, steps=args.steps)
        results.append(run_backend("rf_proxy", f2, imgs, args))

    save_json({"runs": results}, OUT_ROOT / "stage_b" / "summary.json")
    print(f"\nStage B done -> {OUT_ROOT / 'stage_b'}")


if __name__ == "__main__":
    main()
