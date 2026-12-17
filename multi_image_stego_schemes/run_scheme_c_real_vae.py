"""Scheme C + real SD VAE on ../imgs (f1/f2 still exact mock flows)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from common import hstack_images, load_folder_images, mse, psnr, save_image, save_json
from common.real_vae import DiffusersVAE
from scheme_c_dual_flow.pipeline import SchemeCConfig, SchemeCPipeline


IMGS = ROOT.parent / "imgs"
OUT = ROOT / "outputs" / "scheme_c_real_vae"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=128, help="H=W; N=48 always for f=8,C=4")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--mode", choices=["resize", "crop"], default="crop")
    ap.add_argument("--imgs", type=str, default=None, help="image folder (default: ../imgs)")
    ap.add_argument("--out", type=str, default=None, help="output dir")
    ap.add_argument(
        "--vae",
        default="stabilityai/sd-vae-ft-mse",
        help="HF model id (local cache preferred)",
    )
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16"])
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--preview", type=int, default=6, help="how many secret previews to save")
    ap.add_argument("--quant-bits", type=int, default=None)
    ap.add_argument("--ortho-block", type=int, default=None, help="f1 block size (auto if omitted)")
    args = ap.parse_args()

    out = Path(args.out) if args.out else OUT
    out.mkdir(parents=True, exist_ok=True)

    # large H×W×3: keep f1 RAM ~ D*block*8 modest (auto ~64 for 1024)
    D = args.size * args.size * 3
    ortho = args.ortho_block
    if ortho is None:
        ortho = 64 if D >= 512 * 512 * 3 else 256

    cfg = SchemeCConfig(
        image_size=args.size,
        quant_bits=args.quant_bits,
        ortho_block=ortho,
    )
    n = cfg.n_secrets
    img_dir = Path(args.imgs) if args.imgs else IMGS
    print(f"Loading {n} images @ {args.size} ({args.mode}) from {img_dir}")
    secrets, sources = load_folder_images(
        img_dir, n=n, size=args.size, start_index=args.start, mode=args.mode
    )

    print(f"Loading VAE: {args.vae}")
    vae = DiffusersVAE(
        model_id=args.vae,
        device=args.device,
        dtype=args.dtype,
        local_files_only=True,
        batch_size=args.batch_size,
    )
    print(f"  device={vae.device} scaling_factor={vae.scaling_factor} ch={vae.latent_ch}")
    print(f"  ortho_block={cfg.ortho_block} D={cfg.image_size**2 * 3}")

    pipe = SchemeCPipeline(cfg, pack_mode="mosaic", vae=vae)

    print("VAE-only roundtrip (upper bound)...")
    vae_only = vae.decode(vae.encode(secrets))
    vae_psnr = psnr(secrets, vae_only)
    print(f"  vae_roundtrip_psnr={vae_psnr:.4f}")

    print("Embed (pack + f1 + f2)...")
    stego, aux = pipe.embed(secrets)
    print(f"  latent_shape={pipe.latent_shape} D={pipe.D} stego_mean={stego.mean():.4f}")

    print("Extract float / uint8...")
    rec_float = pipe.extract_from_stego(stego)
    save_image(stego, out / "stego.png")
    stego_u8 = np.asarray(Image.open(out / "stego.png")).astype(np.float64) / 255.0
    rec_u8 = pipe.extract_from_stego(stego_u8)

    # flow isolation: reconstruct from packed latents without pixel path
    rec_from_lats = vae.decode(aux["lats"])

    packed_back = pipe.f1.inverse(aux["z"]).reshape(pipe.cover_shape)
    flow_err = float(np.max(np.abs(packed_back - aux["packed_f"])))

    metrics = {
        "scheme": "C_real_vae",
        "vae": vae.model_id,
        "device": vae.device,
        "dtype": args.dtype,
        "preprocess": args.mode,
        "image_size": args.size,
        "n_secrets": n,
        "ortho_block": cfg.ortho_block,
        "latent_shape": list(pipe.latent_shape),
        "D": pipe.D,
        "quant_bits": args.quant_bits,
        "img_dir": str(img_dir),
        "sources_head": sources[:5],
        "sources_n": len(sources),
        "f1_pack_max_abs_err": flow_err,
        "vae_roundtrip_psnr": vae_psnr,
        "vae_roundtrip_mse": mse(secrets, vae_only),
        "secret_psnr_from_stored_lats": psnr(secrets, rec_from_lats),
        "secret_psnr_via_stego_float": psnr(secrets, rec_float),
        "secret_psnr_via_stego_uint8": psnr(secrets, rec_u8),
        "secret_vs_vae_only_psnr_float": psnr(vae_only, rec_float),
        "note": (
            "Real SD VAE for secrets; f1/f2 still exact mocks. "
            "secret_vs_vae_only ~99 means flow path lossless vs VAE bottleneck."
        ),
    }
    save_json(metrics, out / "metrics.json")

    n_prev = min(args.preview, n)
    for i in range(n_prev):
        save_image(secrets[i], out / f"secret_{i}.png")
        save_image(vae_only[i], out / f"vae_only_{i}.png")
        save_image(rec_float[i], out / f"recon_float_{i}.png")
        save_image(rec_u8[i], out / f"recon_u8_{i}.png")
        save_image(
            hstack_images([secrets[i], vae_only[i], rec_float[i], rec_u8[i]]),
            out / f"compare_{i}_secret_vae_float_u8.png",
        )

    p = aux["packed"]
    lo, hi = np.percentile(p, 1), np.percentile(p, 99)
    save_image(np.clip((p - lo) / (hi - lo + 1e-8), 0, 1), out / "packed_P_preview.png")

    print("[Scheme C real VAE] done")
    for k, v in metrics.items():
        if k != "sources_head":
            print(f"  {k}: {v}")
    print(f"Outputs: {out}")


if __name__ == "__main__":
    main()
