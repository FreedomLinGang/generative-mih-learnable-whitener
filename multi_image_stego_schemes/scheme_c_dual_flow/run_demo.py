"""Run Scheme C demo: 48-pack + dual exact flows (mock)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import make_synthetic_images, mse, psnr, save_image, save_json
from scheme_c_dual_flow.pipeline import SchemeCConfig, SchemeCPipeline


def main() -> None:
    out = ROOT / "outputs" / "scheme_c"
    out.mkdir(parents=True, exist_ok=True)

    cfg = SchemeCConfig(image_size=64, quant_bits=None)
    pipe = SchemeCPipeline(cfg, pack_mode="mosaic")
    secrets = make_synthetic_images(cfg.n_secrets, cfg.image_size, seed=2)

    stego, aux = pipe.embed(secrets)

    # Path 1: oracle via z (skip pixel f2)
    rec_z = pipe.extract_from_noise(aux["z"])
    # Path 2: float stego (exact f2 on open (0,1))
    rec_float = pipe.extract_from_stego(stego)
    # Path 3: uint8 PNG (approx)
    png_path = out / "stego.png"
    save_image(stego, png_path)
    from PIL import Image

    stego_u8 = np.asarray(Image.open(png_path)).astype(np.float64) / 255.0
    rec_u8 = pipe.extract_from_stego(stego_u8)

    # pack / f1 roundtrip checks
    packed_back = pipe.f1.inverse(aux["z"]).reshape(pipe.cover_shape)
    pack_err = float(np.max(np.abs(packed_back - aux["packed_f"])))
    z_back = pipe.f2.invert(stego).reshape(pipe.cover_shape)
    z_err = float(np.max(np.abs(z_back - aux["z"])))

    # reshape-pack ablation (same secrets)
    pipe_r = SchemeCPipeline(cfg, pack_mode="reshape")
    stego_r, aux_r = pipe_r.embed(secrets)
    rec_r = pipe_r.extract_from_stego(stego_r)

    metrics = {
        "scheme": "C_dual_flow_pack",
        "n_secrets": cfg.n_secrets,
        "image_size": cfg.image_size,
        "cover_shape": list(pipe.cover_shape),
        "latent_shape": list(pipe.latent_shape),
        "D": pipe.D,
        "pack_mode": "mosaic",
        "quant_bits": cfg.quant_bits,
        "f1_pack_max_abs_err": pack_err,
        "f2_z_max_abs_err_float": z_err,
        "secret_psnr_via_z_oracle": psnr(secrets, rec_z),
        "secret_psnr_via_stego_float": psnr(secrets, rec_float),
        "secret_psnr_via_stego_uint8": psnr(secrets, rec_u8),
        "secret_mse_via_stego_float": mse(secrets, rec_float),
        "reshape_ablation_psnr_float": psnr(secrets, rec_r),
        "stego_mean": float(stego.mean()),
        "note": (
            "N=48 exact dim pack; f1=block orthogonal; f2=sigmoid affine. "
            "Mock VAE still lossy (pool+upsample); float path isolates flow error."
        ),
    }
    save_json(metrics, out / "metrics.json")

    # save a few previews (not all 48)
    preview_idx = [0, 1, 2, 3, 24, 47]
    for i in preview_idx:
        save_image(secrets[i], out / f"secret_{i}.png")
        save_image(rec_float[i], out / f"recon_float_{i}.png")
        save_image(rec_u8[i], out / f"recon_u8_{i}.png")

    # packed P preview
    p = aux["packed"]
    lo, hi = np.percentile(p, 1), np.percentile(p, 99)
    prev = np.clip((p - lo) / (hi - lo + 1e-8), 0, 1)
    save_image(prev, out / "packed_P_preview.png")

    print("[Scheme C] done")
    for k, v in metrics.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
