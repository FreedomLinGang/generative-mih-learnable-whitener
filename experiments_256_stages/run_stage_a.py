"""Stage A: error budget with exact f1/f2 (FLUX VAE quality-first, optional SD capacity)."""
from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from cli_common import add_common_args, find_face_dir, stage_out_root
from exact_flows import PixelSigmoidGenerator
from pipeline import ExpConfig, Stego256Pipeline
from utils import hstack_images, load_images, psnr, save_image, save_json
from vae_wrapper import DiffusersVAE


def run_one(tag: str, vae_id: str, subfolder, imgs: Path, args) -> dict:
    out_root = stage_out_root(args.size)
    out = out_root / "stage_a" / tag
    out.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Stage A [{tag}] size={args.size} VAE={vae_id} ===")
    vae = DiffusersVAE(
        model_id=vae_id,
        subfolder=subfolder,
        device=args.device,
        batch_size=1 if args.size >= 512 else 2,
        local_files_only=True,
    )
    cfg = ExpConfig(
        image_size=args.size,
        latent_ch=vae.latent_ch,
        pack_mode="reshape" if vae.latent_ch != 4 else "mosaic",
    )
    # temporary f2; rebuilt after pipe knows cover_shape
    f2 = PixelSigmoidGenerator((args.size, args.size, 3), cfg.cover_key, cfg.gen_scale)
    pipe = Stego256Pipeline(vae, f2, cfg)
    pipe.f2 = PixelSigmoidGenerator(pipe.cover_shape, cfg.cover_key, cfg.gen_scale)

    secrets, sources = load_images(imgs, n=pipe.n, size=args.size, start=args.start)
    print(f"N={pipe.n} latent={pipe.latent_shape} D={pipe.D}")

    vae_only = vae.decode(vae.encode(secrets))
    stego, aux = pipe.embed(secrets)
    rec_z = pipe.extract_from_z(aux["z"])
    rec_f = pipe.extract(stego)
    save_image(stego, out / "stego.png")
    stego_u8 = np.asarray(Image.open(out / "stego.png")).astype(np.float64) / 255.0
    rec_u8 = pipe.extract(stego_u8)

    z_back = pipe.f2.invert(stego)
    f2_err = float(np.max(np.abs(z_back - aux["z"])))
    p_back = pipe.f1.inverse(aux["z"]).reshape(pipe.cover_shape)
    f1_err = float(np.max(np.abs(p_back - aux["packed"])))

    metrics = {
        "stage": "A_exact_flows",
        "tag": tag,
        "vae": vae.model_id,
        "latent_ch": vae.latent_ch,
        "n_secrets": pipe.n,
        "image_size": args.size,
        "pack_mode": pipe.cfg.pack_mode,
        "f1_max_abs_err": f1_err,
        "f2_max_abs_err": f2_err,
        "vae_roundtrip_psnr": psnr(secrets, vae_only),
        "secret_psnr_via_z": psnr(secrets, rec_z),
        "secret_psnr_via_stego_float": psnr(secrets, rec_f),
        "secret_psnr_via_stego_uint8": psnr(secrets, rec_u8),
        "vs_vae_only_float": psnr(vae_only, rec_f),
        "sources_head": sources[:3],
    }
    save_json(metrics, out / "metrics.json")
    for i in range(min(args.preview, pipe.n)):
        save_image(
            hstack_images([secrets[i], vae_only[i], rec_f[i], rec_u8[i]]),
            out / f"compare_{i}_secret_vae_float_u8.png",
        )
    print({k: metrics[k] for k in metrics if k != "sources_head"})

    del vae, pipe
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
    ap.add_argument(
        "--which",
        nargs="*",
        default=["flux", "sd15"],
        help="flux and/or sd15",
    )
    args = ap.parse_args()
    imgs = find_face_dir(args.imgs)
    print(f"imgs={imgs}")

    results = []
    if "flux" in args.which:
        results.append(
            run_one(
                "flux_n12",
                "black-forest-labs/FLUX.1-dev",
                "vae",
                imgs,
                args,
            )
        )
    if "sd15" in args.which:
        results.append(
            run_one(
                "sd15_n48",
                "stabilityai/sd-vae-ft-mse",
                None,
                imgs,
                args,
            )
        )
    save_json({"runs": results}, stage_out_root(args.size) / "stage_a" / "summary.json")
    print(f"\nStage A done -> {stage_out_root(args.size) / 'stage_a'}")


if __name__ == "__main__":
    main()
