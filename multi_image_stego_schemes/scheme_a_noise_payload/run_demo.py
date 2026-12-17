"""Run Scheme A demo."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import make_synthetic_images, mse, psnr, save_image, save_json
from scheme_a_noise_payload.pipeline import SchemeAConfig, SchemeAPipeline


def main() -> None:
    out = ROOT / "outputs" / "scheme_a"
    out.mkdir(parents=True, exist_ok=True)

    cfg = SchemeAConfig(n_secrets=4, image_size=64)
    pipe = SchemeAPipeline(cfg)
    secrets = make_synthetic_images(cfg.n_secrets, cfg.image_size, seed=0)

    stego, aux = pipe.embed(secrets)

    # Path 1: exact latent carrier roundtrip
    rec_exact = pipe.extract_from_latent(aux["c"], aux["meta"], aux["n_codes"])
    # Path 2: through stego pixels (float) + mock VAE encode
    rec_stego = pipe.extract_from_stego(stego, aux["meta"], aux["n_codes"])
    # Path 3: through uint8 PNG
    png_path = out / "stego.png"
    save_image(stego, png_path)
    from PIL import Image

    stego_u8 = np.asarray(Image.open(png_path)).astype(np.float64) / 255.0
    rec_u8 = pipe.extract_from_stego(stego_u8, aux["meta"], aux["n_codes"])

    # code-level check
    z_back = pipe.diff.invert(aux["c"], aux["prior"], scale=cfg.blend_scale)
    codes_back = pipe.mapper.unpack_z_to_codes(z_back, aux["n_codes"])
    code_err = float(np.mean(np.abs(codes_back - aux["codes"])))

    metrics = {
        "scheme": "A_noise_payload",
        "n_secrets": cfg.n_secrets,
        "payload_codes": aux["n_codes"],
        "latent_dims_D": pipe.D,
        "note": "N latents projected to D dims before quantize (capacity bottleneck)",
        "code_abs_err_mean": code_err,
        "secret_psnr_exact_latent_path": psnr(secrets, rec_exact),
        "secret_mse_exact_latent_path": mse(secrets, rec_exact),
        "secret_psnr_via_stego_float": psnr(secrets, rec_stego),
        "secret_psnr_via_stego_uint8": psnr(secrets, rec_u8),
        "stego_mean": float(stego.mean()),
    }
    save_json(metrics, out / "metrics.json")

    for i in range(cfg.n_secrets):
        save_image(secrets[i], out / f"secret_{i}.png")
        save_image(rec_exact[i], out / f"recon_exact_{i}.png")
        save_image(rec_u8[i], out / f"recon_u8_{i}.png")

    print("[Scheme A] done")
    for k, v in metrics.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
