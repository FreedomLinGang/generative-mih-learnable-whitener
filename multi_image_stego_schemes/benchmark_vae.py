"""Benchmark VAE reconstruction PSNR across SD / SDXL / SD3 / FLUX / Sana."""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from common import load_folder_images, mse, psnr, save_image, save_json

IMGS = ROOT.parent / "imgs"
OUT = ROOT / "outputs" / "vae_benchmark"

# name, model_id, subfolder|None, kind: kl | dc
CANDIDATES = [
    ("sd15_vae_ft_mse", "stabilityai/sd-vae-ft-mse", None, "kl"),
    ("sd15_vae_ft_ema", "stabilityai/sd-vae-ft-ema", None, "kl"),
    ("sd15_pipeline_vae", "runwayml/stable-diffusion-v1-5", "vae", "kl"),
    ("sdxl_vae_fp16_fix", "madebyollin/sdxl-vae-fp16-fix", None, "kl"),
    ("sdxl_base_vae", "stabilityai/stable-diffusion-xl-base-1.0", "vae", "kl"),
    ("sd3_medium_vae", "stabilityai/stable-diffusion-3-medium-diffusers", "vae", "kl"),
    ("sd35_large_vae", "stabilityai/stable-diffusion-3.5-large", "vae", "kl"),
    ("flux_dev_vae", "black-forest-labs/FLUX.1-dev", "vae", "kl"),
    ("flux_schnell_vae", "black-forest-labs/FLUX.1-schnell", "vae", "kl"),
    ("sana_dcae_f32c32", "mit-han-lab/dc-ae-f32c32-sana-1.1-diffusers", None, "dc"),
]


def _token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def _to_nchw01(images: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(images.astype(np.float32))
    if x.ndim == 3:
        x = x.unsqueeze(0)
    return x.permute(0, 3, 1, 2).contiguous()  # [0,1]


def roundtrip_kl(vae, images: np.ndarray, device: str, batch: int) -> np.ndarray:
    """images [0,1] NHWC -> recon NHWC."""
    sf = float(getattr(vae.config, "scaling_factor", 1.0) or 1.0)
    outs = []
    n = images.shape[0]
    with torch.no_grad():
        for i in range(0, n, batch):
            t = _to_nchw01(images[i : i + batch]).to(device)
            t = t * 2 - 1
            # prefer mean for determinism
            post = vae.encode(t)
            if hasattr(post, "latent_dist"):
                z = post.latent_dist.mean
            else:
                z = post.latents
            z = z * sf
            img = vae.decode(z / sf).sample
            img = ((img.float().clamp(-1, 1) + 1) / 2).cpu()
            outs.append(img.permute(0, 2, 3, 1).numpy())
    return np.concatenate(outs, axis=0).astype(np.float64)


def roundtrip_dc(ae, images: np.ndarray, device: str, batch: int) -> np.ndarray:
    """
    AutoencoderDC: encode().latent then decode(latent).
    Try decode(z) and decode(z/sf); keep the better batch recon (API varies by checkpoint).
    """
    sf = float(getattr(ae.config, "scaling_factor", 1.0) or 1.0)
    outs = []
    n = images.shape[0]
    with torch.no_grad():
        for i in range(0, n, batch):
            t01 = _to_nchw01(images[i : i + batch]).to(device=device, dtype=ae.dtype)
            t = t01 * 2 - 1
            enc = ae.encode(t)
            z = enc.latent if hasattr(enc, "latent") else enc.latents
            cands = [ae.decode(z).sample, ae.decode(z / sf).sample]
            best = None
            best_mse = 1e9
            for img in cands:
                img01 = ((img.float().clamp(-1, 1) + 1) / 2)
                err = float(torch.mean((img01 - t01.float()) ** 2).cpu())
                if err < best_mse:
                    best_mse = err
                    best = img01
            outs.append(best.cpu().permute(0, 2, 3, 1).numpy())
    return np.concatenate(outs, axis=0).astype(np.float64)


def load_model(name: str, model_id: str, subfolder: str | None, kind: str, device: str):
    token = _token()
    kwargs = dict(torch_dtype=torch.float32, local_files_only=False)
    if token:
        kwargs["token"] = token
    t0 = time.time()
    if kind == "kl":
        from diffusers import AutoencoderKL

        if subfolder:
            vae = AutoencoderKL.from_pretrained(model_id, subfolder=subfolder, **kwargs)
        else:
            vae = AutoencoderKL.from_pretrained(model_id, **kwargs)
        vae = vae.to(device).eval()
        meta = {
            "latent_channels": int(vae.config.latent_channels),
            "scaling_factor": float(vae.config.scaling_factor),
            "block_out": list(vae.config.block_out_channels)
            if hasattr(vae.config, "block_out_channels")
            else None,
        }
    elif kind == "dc":
        from diffusers import AutoencoderDC

        vae = AutoencoderDC.from_pretrained(model_id, **kwargs)
        vae = vae.to(device).eval()
        meta = {
            "latent_channels": int(getattr(vae.config, "latent_channels", -1)),
            "scaling_factor": float(getattr(vae.config, "scaling_factor", 1.0) or 1.0),
            "encoder_type": str(getattr(vae.config, "encoder", None)),
        }
    else:
        raise ValueError(kind)
    return vae, meta, time.time() - t0


def eval_one(vae, kind: str, images: np.ndarray, device: str, batch: int):
    t0 = time.time()
    if kind == "kl":
        recon = roundtrip_kl(vae, images, device, batch)
    else:
        recon = roundtrip_dc(vae, images, device, batch)
    elapsed = time.time() - t0
    # also per-image stats
    per = [psnr(images[i], recon[i]) for i in range(images.shape[0])]
    return {
        "psnr_mean": float(np.mean(per)),
        "psnr_std": float(np.std(per)),
        "psnr_min": float(np.min(per)),
        "mse_mean": mse(images, recon),
        "encode_decode_sec": elapsed,
        "per_image_psnr": per,
    }, recon


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--mode", choices=["crop", "resize"], default="crop")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--imgs", type=str, default=None, help="image folder (default: ../imgs)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="optional subset of candidate names",
    )
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    img_dir = Path(args.imgs) if args.imgs else IMGS
    secrets, sources = load_folder_images(
        img_dir, n=args.n, size=args.size, start_index=args.start, mode=args.mode
    )
    print(f"images={args.n} size={args.size} device={args.device}")
    print(f"HF token set: {bool(_token())}")

    rows = []
    for name, mid, sub, kind in CANDIDATES:
        if args.only and name not in args.only:
            continue
        print(f"\n=== {name} ({mid}) ===")
        try:
            vae, meta, load_t = load_model(name, mid, sub, kind, args.device)
            print(f"  loaded in {load_t:.1f}s meta={meta}")
            # Sana f32 needs size % 32 == 0
            if kind == "dc" and args.size % 32 != 0:
                raise ValueError(f"Sana DC-AE needs size multiple of 32, got {args.size}")
            stats, recon = eval_one(vae, kind, secrets, args.device, args.batch)
            row = {
                "name": name,
                "model_id": mid,
                "subfolder": sub,
                "kind": kind,
                "ok": True,
                "error": None,
                "load_sec": load_t,
                **meta,
                **{k: v for k, v in stats.items() if k != "per_image_psnr"},
            }
            rows.append(row)
            print(
                f"  PSNR={stats['psnr_mean']:.3f} ± {stats['psnr_std']:.3f} "
                f"MSE={stats['mse_mean']:.6f} time={stats['encode_decode_sec']:.2f}s"
            )
            # save first 2 compares
            for i in range(min(2, args.n)):
                comp = np.concatenate([secrets[i], recon[i]], axis=1)
                save_image(comp, OUT / f"{name}_compare_{i}.png")
            del vae, recon
        except Exception as e:
            print(f"  FAIL: {type(e).__name__}: {e}")
            rows.append(
                {
                    "name": name,
                    "model_id": mid,
                    "subfolder": sub,
                    "kind": kind,
                    "ok": False,
                    "error": f"{type(e).__name__}: {e}",
                }
            )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ok_rows = [r for r in rows if r.get("ok")]
    ok_rows.sort(key=lambda r: r.get("psnr_mean", -1), reverse=True)
    summary = {
        "image_size": args.size,
        "n_images": args.n,
        "preprocess": args.mode,
        "device": args.device,
        "sources": sources,
        "ranking_by_psnr": [
            {"name": r["name"], "psnr_mean": r["psnr_mean"], "mse_mean": r["mse_mean"]}
            for r in ok_rows
        ],
        "all": rows,
    }
    save_json(summary, OUT / f"metrics_size{args.size}.json")
    print("\n========== RANKING (PSNR mean) ==========")
    for i, r in enumerate(ok_rows, 1):
        print(f"{i:2d}. {r['name']:22s}  PSNR={r['psnr_mean']:.3f}  MSE={r['mse_mean']:.6f}")
    print(f"\nSaved: {OUT / f'metrics_size{args.size}.json'}")


if __name__ == "__main__":
    main()
