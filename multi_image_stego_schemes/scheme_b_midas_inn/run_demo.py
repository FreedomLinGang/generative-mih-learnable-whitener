"""Run Scheme B demo."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import make_synthetic_images, mse, psnr, save_image, save_json
from scheme_b_midas_inn.pipeline import SchemeBConfig, SchemeBPipeline


def _preview_to_01(mosaic: np.ndarray) -> np.ndarray:
    """Map float latent mosaic to [0,1] for PNG preview."""
    x = mosaic[..., 0]
    # robust norm
    lo, hi = np.percentile(x, 1), np.percentile(x, 99)
    if hi - lo < 1e-6:
        lo, hi = x.min(), x.max() + 1e-6
    y = np.clip((x - lo) / (hi - lo), 0, 1)
    return np.stack([y, y, y], axis=-1)


def main() -> None:
    out = ROOT / "outputs" / "scheme_b"
    out.mkdir(parents=True, exist_ok=True)

    cfg = SchemeBConfig(n_secrets=4, image_size=64, hide_scale=0.08)
    pipe = SchemeBPipeline(cfg)
    secrets = make_synthetic_images(cfg.n_secrets, cfg.image_size, seed=1)

    # --- Residual MIDAS-like (extract from mosaic, A reproducible by key) ---
    mosaic_r, aux_r = pipe.embed_residual(secrets)
    rec_r = pipe.extract_residual(mosaic_r)

    # --- INN oracle (D kept) ---
    mosaic_i, aux_i = pipe.embed_inn(secrets)
    rec_i = pipe.extract_inn_oracle(aux_i)

    # cover vs stego closeness in latent preview
    cover_vs_c = mse(aux_r["a_preview"], aux_r["c_preview"])

    metrics = {
        "scheme": "B_midas_inn",
        "n_secrets": cfg.n_secrets,
        "hide_scale": cfg.hide_scale,
        "residual_secret_psnr": psnr(secrets, rec_r),
        "residual_secret_mse": mse(secrets, rec_r),
        "inn_oracle_secret_psnr": psnr(secrets, rec_i),
        "inn_oracle_secret_mse": mse(secrets, rec_i),
        "cover_vs_stego_preview_mse": cover_vs_c,
        "note": (
            "residual: C=A+s*RB(B), mosaic packs C invertibly; "
            "INN oracle needs D branch (aux) for exact inverse"
        ),
    }
    save_json(metrics, out / "metrics.json")

    save_image(_preview_to_01(mosaic_r), out / "stego_mosaic_residual_preview.png")
    save_image(aux_r["a_preview"], out / "cover_A_preview.png")
    save_image(aux_r["c_preview"], out / "stego_C_mean_preview.png")

    for i in range(cfg.n_secrets):
        save_image(secrets[i], out / f"secret_{i}.png")
        save_image(rec_r[i], out / f"recon_residual_{i}.png")
        save_image(rec_i[i], out / f"recon_inn_oracle_{i}.png")

    # float mosaic exactness check
    np.save(out / "mosaic_residual_float.npy", mosaic_r)

    print("[Scheme B] done")
    for k, v in metrics.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
