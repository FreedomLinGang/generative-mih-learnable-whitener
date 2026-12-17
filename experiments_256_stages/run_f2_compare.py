"""
Compare f2 backends with the same f1:
  1) proper DDIM sampling (CelebAHQ-256)
  2) trained pixel-space RF (faces @256)
Save stego / recon / metrics for both.
"""
from __future__ import annotations

import argparse
import gc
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
from packing import pack_reshape
from pipeline import ExpConfig, Stego256Pipeline
from pixel_invert import NoiseScaledF2, PixelDDIM256
from pixel_rf_real import PixelRFReal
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


def load_face_tensor_dataset(imgs: Path, size: int, max_n: int | None = None) -> torch.Tensor:
    files = sorted(
        [p for p in imgs.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}],
        key=lambda p: (0, int(p.stem)) if p.stem.isdigit() else (1, p.name),
    )
    if max_n:
        files = files[:max_n]
    arrs = []
    for p in files:
        im = Image.open(p).convert("RGB")
        w, h = im.size
        s = min(w, h)
        im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))
        im = im.resize((size, size), Image.Resampling.LANCZOS)
        arrs.append(np.asarray(im).astype(np.float32) / 255.0)
    x = np.stack(arrs, 0)  # NHWC
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()  # NCHW [0,1]


def build_f1(args, device: str, cover_shape, n: int, lats_cache: Path, vae, imgs: Path):
    """Prefer trained Gaussianizing RF; fallback to exact ortho."""
    ckpt = OUT_ROOT / "f1_rf_gauss" / "f1_rf.pt"
    if ckpt.exists() and not args.f1_ortho:
        rf = GaussianizingRF(device=device, steps=args.f1_steps)
        rf.load(ckpt)
        print(f"f1 = GaussianizingRF from {ckpt}")
        return rf, "GaussianizingRF"
    f1 = make_f1(int(np.prod(cover_shape)), key=20260729, block=256)
    print("f1 = exact ortho/perm-scale")
    return f1, "exact_ortho"


def run_one(
    name: str,
    f2_raw,
    f1,
    f1_name: str,
    vae,
    secrets: np.ndarray,
    out_root: Path,
    args,
) -> dict:
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)

    # calibrate noise scale from f1(z)
    cfg = ExpConfig(image_size=args.size, latent_ch=vae.latent_ch, pack_mode="reshape")
    pipe0 = Stego256Pipeline(vae, NoiseScaledF2(f2_raw, 1.0), cfg)
    pipe0.f1 = f1
    lats = vae.encode(secrets)
    packed = pipe0._pack(lats)
    z = f1.forward(packed)
    if getattr(z, "ndim", 1) == 1:
        z = z.reshape(pipe0.cover_shape)
    else:
        z = np.asarray(z).reshape(pipe0.cover_shape)
    scale = max(float(np.std(z)), 1e-3)
    f2 = NoiseScaledF2(f2_raw, scale=scale)
    pipe = Stego256Pipeline(vae, f2, cfg)
    pipe.f1 = f1

    print(f"\n=== f2={name} scale={scale:.4f} ===")

    # pure gaussian sample (show generative ability)
    z_g = np.random.default_rng(0).standard_normal(pipe.cover_shape).astype(np.float64)
    y_g = f2_raw.generate(z_g)
    save_image(y_g, out / "sample_from_pure_gaussian.png")

    vae_only = vae.decode(lats)
    stego, aux = pipe.embed(secrets)
    rec_z = pipe.extract_from_z(aux["z"])
    rec_f = pipe.extract(stego)
    save_image(stego, out / "stego.png")
    stego_u8 = np.asarray(Image.open(out / "stego.png")).astype(np.float64) / 255.0
    rec_u8 = pipe.extract(stego_u8)

    # previews
    def prev(x):
        lo, hi = np.percentile(x, 1), np.percentile(x, 99)
        return np.clip((x - lo) / (hi - lo + 1e-8), 0, 1)

    save_image(prev(aux["z"]), out / "z_preview.png")

    metrics = {
        "f2": name,
        "f2_model": getattr(f2_raw, "model_id", None),
        "f1": f1_name,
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

    print({k: metrics[k] for k in metrics})
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgs", type=str, default=None)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--preview", type=int, default=4)
    ap.add_argument("--ddim-steps", type=int, default=50)
    ap.add_argument("--rf-steps", type=int, default=40)
    ap.add_argument("--rf-train-steps", type=int, default=2500)
    ap.add_argument("--rf-batch", type=int, default=4)
    ap.add_argument("--f1-steps", type=int, default=40)
    ap.add_argument("--f1-ortho", action="store_true", help="force exact f1 instead of RF")
    ap.add_argument("--skip-rf-train", action="store_true")
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    imgs = find_face_dir(args.imgs)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_root = OUT_ROOT / "f2_compare"
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"imgs={imgs} device={device}")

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

    f1, f1_name = build_f1(args, device, cover_shape, n, out_root / "unused.npy", vae, imgs)

    results = []

    # ---- 1) Proper DDIM ----
    ddim = PixelDDIM256(device=device, steps=args.ddim_steps)
    results.append(
        run_one("ddim", ddim, f1, f1_name, vae, secrets, out_root, args)
    )
    del ddim
    gc.collect()
    torch.cuda.empty_cache()

    # ---- 2) Trained pixel RF ----
    rf_ckpt = out_root / "pixel_rf_face256.pt"
    pixel_rf = PixelRFReal(device=device, steps=args.rf_steps, base_ch=64)
    if args.skip_rf_train and rf_ckpt.exists():
        pixel_rf.load(rf_ckpt)
        print(f"loaded {rf_ckpt}")
    else:
        print(f"training pixel RF on faces for {args.rf_train_steps} steps ...")
        data = load_face_tensor_dataset(imgs, args.size)
        print(f"face tensor dataset: {tuple(data.shape)}")
        rng = np.random.default_rng(0)
        losses = []
        for step in range(1, args.rf_train_steps + 1):
            idx = rng.choice(data.shape[0], size=min(args.rf_batch, data.shape[0]), replace=False)
            loss = pixel_rf.train_step(data[idx])
            losses.append(loss)
            if step % 200 == 0 or step == 1:
                print(
                    f"  step {step}/{args.rf_train_steps} loss={loss:.4f} "
                    f"avg200={np.mean(losses[-200:]):.4f}"
                )
        pixel_rf.save(rf_ckpt)
        save_json(
            {
                "train_steps": args.rf_train_steps,
                "final_loss": losses[-1],
                "avg_last200": float(np.mean(losses[-200:])),
            },
            out_root / "pixel_rf_train_log.json",
        )
        print(f"saved {rf_ckpt}")
        del data

    results.append(
        run_one("pixel_rf", pixel_rf, f1, f1_name, vae, secrets, out_root, args)
    )

    # ranking
    best = max(results, key=lambda r: r["secret_psnr_via_stego_float"])
    summary = {
        "f1": f1_name,
        "n_secrets": n,
        "image_size": args.size,
        "runs": results,
        "best_by_secret_psnr": best["f2"],
        "note": (
            "sample_from_pure_gaussian.png shows generative quality; "
            "stego.png is cover from payload noise z."
        ),
        "sources_head": sources[:3],
    }
    save_json(summary, out_root / "summary.json")
    print("\n========== SUMMARY ==========")
    for r in results:
        print(
            f"{r['f2']:10s}  stego_std={r['stego_std']:.3f}  "
            f"PSNR={r['secret_psnr_via_stego_float']:.3f}  "
            f"SSIM={r['secret_ssim_via_stego_float']:.3f}"
        )
    print(f"best secret recovery: {best['f2']}")
    print(f"outputs: {out_root}")


if __name__ == "__main__":
    main()
