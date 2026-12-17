"""Run Scheme A & B on real images from ../imgs."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from common import (
    hstack_images,
    load_folder_images,
    mse,
    psnr,
    save_image,
    save_json,
)
from scheme_a_noise_payload.pipeline import SchemeAConfig, SchemeAPipeline
from scheme_b_midas_inn.pipeline import SchemeBConfig, SchemeBPipeline


IMGS = ROOT.parent / "imgs"
OUT = ROOT / "outputs" / "real_imgs"
SIZE = 128
N = 4


def _preview_mosaic(mosaic: np.ndarray) -> np.ndarray:
    x = mosaic[..., 0]
    lo, hi = np.percentile(x, 1), np.percentile(x, 99)
    if hi - lo < 1e-6:
        lo, hi = float(x.min()), float(x.max() + 1e-6)
    y = np.clip((x - lo) / (hi - lo), 0, 1)
    return np.stack([y, y, y], axis=-1)


def run_scheme_a(secrets: np.ndarray, sources: list) -> dict:
    out = OUT / "scheme_a"
    out.mkdir(parents=True, exist_ok=True)
    cfg = SchemeAConfig(n_secrets=N, image_size=SIZE)
    pipe = SchemeAPipeline(cfg)

    stego, aux = pipe.embed(secrets)
    rec_exact = pipe.extract_from_latent(aux["c"], aux["meta"], aux["n_codes"])
    rec_stego = pipe.extract_from_stego(stego, aux["meta"], aux["n_codes"])

    save_image(stego, out / "stego.png")
    # uint8 roundtrip
    stego_u8 = np.asarray(Image.open(out / "stego.png")).astype(np.float64) / 255.0
    rec_u8 = pipe.extract_from_stego(stego_u8, aux["meta"], aux["n_codes"])

    # VAE roundtrip upper bound (no stego)
    vae_only = pipe.vae.decode(pipe.vae.encode(secrets))

    for i in range(N):
        save_image(secrets[i], out / f"secret_{i}.png")
        save_image(rec_exact[i], out / f"recon_exact_{i}.png")
        save_image(rec_u8[i], out / f"recon_u8_{i}.png")
        save_image(
            hstack_images([secrets[i], vae_only[i], rec_exact[i], rec_u8[i]]),
            out / f"compare_{i}_secret_vae_exact_u8.png",
        )

    metrics = {
        "scheme": "A_noise_payload",
        "sources": sources,
        "image_size": SIZE,
        "n_secrets": N,
        "payload_codes": aux["n_codes"],
        "latent_dims_D": pipe.D,
        "vae_roundtrip_psnr": psnr(secrets, vae_only),
        "secret_psnr_exact_latent_path": psnr(secrets, rec_exact),
        "secret_psnr_via_stego_float": psnr(secrets, rec_stego),
        "secret_psnr_via_stego_uint8": psnr(secrets, rec_u8),
        "note": "N latents projected into one D-dim carrier (heavy capacity loss)",
    }
    save_json(metrics, out / "metrics.json")
    return metrics


def run_scheme_b(secrets: np.ndarray, sources: list) -> dict:
    out = OUT / "scheme_b"
    out.mkdir(parents=True, exist_ok=True)
    cfg = SchemeBConfig(n_secrets=N, image_size=SIZE, hide_scale=0.08)
    pipe = SchemeBPipeline(cfg)

    mosaic_r, aux_r = pipe.embed_residual(secrets)
    rec_r = pipe.extract_residual(mosaic_r)
    mosaic_i, aux_i = pipe.embed_inn(secrets)
    rec_i = pipe.extract_inn_oracle(aux_i)

    vae_only = pipe.vae.decode(pipe.vae.encode(secrets))

    save_image(_preview_mosaic(mosaic_r), out / "stego_mosaic_residual_preview.png")
    save_image(aux_r["a_preview"], out / "cover_A_preview.png")
    save_image(aux_r["c_preview"], out / "stego_C_mean_preview.png")
    np.save(out / "mosaic_residual_float.npy", mosaic_r)

    for i in range(N):
        save_image(secrets[i], out / f"secret_{i}.png")
        save_image(rec_r[i], out / f"recon_residual_{i}.png")
        save_image(rec_i[i], out / f"recon_inn_oracle_{i}.png")
        save_image(
            hstack_images([secrets[i], vae_only[i], rec_r[i], rec_i[i]]),
            out / f"compare_{i}_secret_vae_residual_inn.png",
        )

    metrics = {
        "scheme": "B_midas_residual_inn",
        "sources": sources,
        "image_size": SIZE,
        "n_secrets": N,
        "hide_scale": cfg.hide_scale,
        "vae_roundtrip_psnr": psnr(secrets, vae_only),
        "residual_secret_psnr": psnr(secrets, rec_r),
        "residual_vs_vae_psnr": psnr(vae_only, rec_r),
        "inn_oracle_secret_psnr": psnr(secrets, rec_i),
        "cover_vs_stego_preview_mse": mse(aux_r["a_preview"], aux_r["c_preview"]),
        "note": "residual extract from mosaic; PSNR vs original limited by mock VAE",
    }
    save_json(metrics, out / "metrics.json")
    return metrics


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    secrets, sources = load_folder_images(IMGS, n=N, size=SIZE, start_index=0)
    print(f"Loaded {N} images @ {SIZE} from {IMGS}")
    for s in sources:
        print(f"  - {s}")

    print("\n=== Scheme A ===")
    ma = run_scheme_a(secrets, sources)
    for k, v in ma.items():
        if k != "sources":
            print(f"  {k}: {v}")

    print("\n=== Scheme B ===")
    mb = run_scheme_b(secrets, sources)
    for k, v in mb.items():
        if k != "sources":
            print(f"  {k}: {v}")

    print(f"\nOutputs: {OUT}")


if __name__ == "__main__":
    main()
