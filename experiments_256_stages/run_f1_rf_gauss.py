"""
Train Gaussianizing RF as f1; f2 = RF-proxy; eval PSNR/SSIM on 256 crops.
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
from packing import pack_reshape
from pipeline import ExpConfig, Stego256Pipeline
from pixel_invert import NoiseScaledF2, PixelRFProxy256
from rf_f1 import GaussianizingRF, RFNormStats
from utils import capacity_n, hstack_images, load_images, psnr, save_image, save_json
from vae_wrapper import DiffusersVAE


def batch_ssim(a: np.ndarray, b: np.ndarray) -> float:
    vals = []
    for i in range(a.shape[0]):
        vals.append(
            ssim_fn(
                a[i],
                b[i],
                channel_axis=-1,
                data_range=1.0,
            )
        )
    return float(np.mean(vals))


def precompute_latents(vae: DiffusersVAE, imgs: Path, size: int, cache: Path) -> np.ndarray:
    if cache.exists():
        print(f"load latent cache {cache}")
        return np.load(cache)
    # load all images that fit
    files = sorted(
        [p for p in imgs.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}],
        key=lambda p: (0, int(p.stem)) if p.stem.isdigit() else (1, p.name),
    )
    print(f"encoding {len(files)} images with FLUX VAE @ {size} ...")
    arrs = []
    for i in range(0, len(files), 8):
        chunk = files[i : i + 8]
        batch = []
        for p in chunk:
            im = Image.open(p).convert("RGB")
            w, h = im.size
            s = min(w, h)
            im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))
            im = im.resize((size, size), Image.Resampling.LANCZOS)
            batch.append(np.asarray(im).astype(np.float64) / 255.0)
        lat = vae.encode(np.stack(batch, 0))
        arrs.append(lat)
        print(f"  encoded {min(i+8, len(files))}/{len(files)}")
    all_lat = np.concatenate(arrs, 0)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, all_lat)
    print(f"saved {cache} shape={all_lat.shape}")
    return all_lat


def sample_pack(lats: np.ndarray, n: int, cover_shape, rng: np.random.Generator) -> np.ndarray:
    idx = rng.choice(lats.shape[0], size=n, replace=False)
    return pack_reshape(lats[idx], cover_shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgs", type=str, default=None)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--train-steps", type=int, default=1500)
    ap.add_argument("--rf-steps", type=int, default=40, help="ODE steps for f1")
    ap.add_argument("--f2-steps", type=int, default=50, help="RF-proxy steps for f2")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--preview", type=int, default=4)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    imgs = find_face_dir(args.imgs)
    out = OUT_ROOT / "f1_rf_gauss"
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "f1_rf.pt"
    cache = out / f"flux_latents_{args.size}.npy"

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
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
    print(f"FLUX ch={vae.latent_ch} => N={n} cover={cover_shape}")

    lats_all = precompute_latents(vae, imgs, args.size, cache)
    assert lats_all.shape[0] >= n

    # estimate norm stats from random packs
    rng = np.random.default_rng(0)
    packs = [sample_pack(lats_all, n, cover_shape, rng) for _ in range(32)]
    stacks = np.stack(packs, 0)
    stats = RFNormStats(mean=float(stacks.mean()), std=float(stacks.std()) + 1e-6)
    print(f"P norm stats mean={stats.mean:.4f} std={stats.std:.4f}")

    rf = GaussianizingRF(device=device, steps=args.rf_steps, base_ch=64, stats=stats)

    if args.skip_train and ckpt.exists():
        rf.load(ckpt)
        print(f"loaded {ckpt}")
    else:
        print(f"training f1 RF for {args.train_steps} steps ...")
        losses = []
        for step in range(1, args.train_steps + 1):
            batch = []
            for _ in range(args.batch):
                p = sample_pack(lats_all, n, cover_shape, rng)
                p = stats.encode(p)
                batch.append(torch.from_numpy(p.astype(np.float32)).permute(2, 0, 1))
            x = torch.stack(batch, 0)
            loss = rf.train_step(x)
            losses.append(loss)
            if step % 100 == 0 or step == 1:
                print(f"  step {step}/{args.train_steps} loss={loss:.6f} avg100={np.mean(losses[-100:]):.6f}")
        rf.save(ckpt)
        save_json(
            {"train_steps": args.train_steps, "final_loss": losses[-1], "avg_last100": float(np.mean(losses[-100:]))},
            out / "train_log.json",
        )
        print(f"saved {ckpt}")

    # ---- eval: f1 RF + f2 RF-proxy ----
    print("loading RF-proxy f2 ...")
    f2_raw = PixelRFProxy256(device=device, steps=args.f2_steps)
    # calibrate scale using one pack through f1
    p0 = sample_pack(lats_all, n, cover_shape, np.random.default_rng(1))
    z0 = rf.forward(p0)
    scale = max(float(np.std(z0)), 1e-3)
    print(f"f2 noise_scale={scale:.4f} z_std={float(np.std(z0)):.4f} z_mean={float(np.mean(z0)):.4f}")

    f2 = NoiseScaledF2(f2_raw, scale=scale)
    cfg = ExpConfig(image_size=args.size, latent_ch=vae.latent_ch, pack_mode="reshape")
    pipe = Stego256Pipeline(vae, f2, cfg)
    pipe.f1 = rf  # replace exact ortho with RF

    secrets, sources = load_images(imgs, n=n, size=args.size, start=0)
    print(f"eval on first {n} images")

    # diagnostics: f1 only roundtrip
    lats = vae.encode(secrets)
    packed = pipe._pack(lats)
    z = rf.forward(packed)
    packed_back = rf.inverse(z)
    f1_psnr = psnr(packed, packed_back)
    f1_mse = float(np.mean((packed - packed_back) ** 2))
    print(f"f1 only pack roundtrip PSNR={f1_psnr:.3f} MSE={f1_mse:.6f}")

    vae_only = vae.decode(lats)
    stego, aux = pipe.embed(secrets)
    rec_z = pipe.extract_from_z(aux["z"])  # skip f2
    rec_f = pipe.extract(stego)
    save_image(stego, out / "stego.png")
    stego_u8 = np.asarray(Image.open(out / "stego.png")).astype(np.float64) / 255.0
    rec_u8 = pipe.extract(stego_u8)

    metrics = {
        "experiment": "f1_rf_gauss + f2_rf_proxy",
        "image_size": args.size,
        "n_secrets": n,
        "vae": vae.model_id,
        "f1": "GaussianizingRF",
        "f1_train_steps": args.train_steps if not args.skip_train else "ckpt",
        "f1_ode_steps": args.rf_steps,
        "f2": "RF-proxy CelebAHQ-256",
        "f2_steps": args.f2_steps,
        "noise_scale": scale,
        "z_mean": float(np.mean(aux["z"])),
        "z_std": float(np.std(aux["z"])),
        "f1_pack_roundtrip_psnr": f1_psnr,
        "f1_pack_roundtrip_mse": f1_mse,
        "vae_roundtrip_psnr": psnr(secrets, vae_only),
        "vae_roundtrip_ssim": batch_ssim(secrets, vae_only),
        "secret_psnr_oracle_z": psnr(secrets, rec_z),
        "secret_ssim_oracle_z": batch_ssim(secrets, rec_z),
        "secret_psnr_via_stego_float": psnr(secrets, rec_f),
        "secret_ssim_via_stego_float": batch_ssim(secrets, rec_f),
        "secret_psnr_via_stego_uint8": psnr(secrets, rec_u8),
        "secret_ssim_via_stego_uint8": batch_ssim(secrets, rec_u8),
        "vs_vae_only_psnr_float": psnr(vae_only, rec_f),
        "vs_vae_only_ssim_float": batch_ssim(vae_only, rec_f),
        "sources_head": sources[:3],
    }
    save_json(metrics, out / "metrics.json")

    # visualizations: stego + compares
    # normalize packed/z for preview
    def prev(x):
        lo, hi = np.percentile(x, 1), np.percentile(x, 99)
        return np.clip((x - lo) / (hi - lo + 1e-8), 0, 1)

    save_image(prev(packed), out / "packed_P_preview.png")
    save_image(prev(aux["z"]), out / "z_after_f1_preview.png")

    for i in range(min(args.preview, n)):
        save_image(secrets[i], out / f"secret_{i}.png")
        save_image(rec_f[i], out / f"recon_float_{i}.png")
        save_image(rec_u8[i], out / f"recon_u8_{i}.png")
        save_image(
            hstack_images([secrets[i], vae_only[i], rec_z[i], rec_f[i], rec_u8[i]]),
            out / f"compare_{i}_secret_vae_oracleZ_float_u8.png",
        )

    print("\n=== metrics ===")
    for k, v in metrics.items():
        if k != "sources_head":
            print(f"  {k}: {v}")
    print(f"outputs: {out}")

    del vae, f2_raw, pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
