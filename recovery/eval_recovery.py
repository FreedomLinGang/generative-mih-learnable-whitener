"""Recovery quality evaluation across color datasets.

Methods: fair JointINN (FLUX R=12 / SD1.5 R=48 / Sana R=96) + AFHQ-Cat RF.
No security metrics. Saves stego / recon / per-group metrics.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim_fn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from compare_rflow_weights_rk45 import MODELS as RF_MODELS
from multi_cap.model_cfgs import MODELS
from multi_cap.run_eval import joint_forward, joint_inverse, load_joint
from multi_cap.vae_wrapper import UnifiedVAE
from packing import pack_reshape, unpack_reshape
from recovery.datasets import DATASETS, load_from_list, resolve_dataset
from recovery.learned_whitener import LearnedBlockWhitener, load_whitener
from recovery.midas_gaussianize import (
    MidasGaussConfig,
    from_args as midas_from_args,
    gaussianize_forward,
    gaussianize_inverse,
)
from run_inn_schemeB import RK45WithXEnd, hard_decode, hard_encode
from run_inn_u8_u16_multigroup import load_png01, save_png_u8, save_png_u16
from utils import capacity_n, hstack_images, psnr, save_image, save_json

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
JOINT_MAP = {"fair_flux": "flux", "fair_sd15": "sd15", "fair_sana": "sana"}


def batch_ssim(a: np.ndarray, b: np.ndarray) -> float:
    return float(
        np.mean([ssim_fn(a[i], b[i], channel_axis=-1, data_range=1.0) for i in range(a.shape[0])])
    )


def batch_mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def encode_batched(vae, imgs, batch=8):
    outs = []
    for i in range(0, len(imgs), batch):
        outs.append(vae.encode(imgs[i : i + batch]))
    return np.concatenate(outs, 0)


def decode_batched(vae, lats, batch=8):
    outs = []
    for i in range(0, len(lats), batch):
        outs.append(vae.decode(lats[i : i + batch]))
    return np.concatenate(outs, 0)


def fair_ckpt(model_key: str) -> Path:
    return ROOT / "fair_tri_rgb" / JOINT_MAP[model_key] / "outputs" / "joint_inn_train" / "checkpoints" / "best.pt"


def metrics_pair(secrets, rec) -> dict:
    return {
        "psnr": float(psnr(secrets, rec)),
        "ssim": batch_ssim(secrets, rec),
        "mae": batch_mae(secrets, rec),
        "mse": float(np.mean((secrets.astype(np.float64) - rec.astype(np.float64)) ** 2)),
    }


@torch.no_grad()
def eval_one_group(
    rk,
    joint,
    vae,
    secrets: np.ndarray,
    sources: list[str],
    model_key: str,
    gdir: Path,
    preview: int,
    device: str,
    midas: MidasGaussConfig | None = None,
    whitener=None,
) -> dict:
    cfg = MODELS[model_key]
    pack_n = secrets.shape[0]
    latent_shape = (256 // cfg.f_down, 256 // cfg.f_down, cfg.latent_ch)
    gdir.mkdir(parents=True, exist_ok=True)

    lats = encode_batched(vae, secrets, 8)
    vae_rec = decode_batched(vae, lats, 8)
    vae_m = metrics_pair(secrets, vae_rec)

    z_pack = pack_reshape(lats, (256, 256, 3))
    z_joint = joint_forward(joint, z_pack, device)
    midas = midas or MidasGaussConfig()
    if whitener is not None:
        z_rf = whitener.forward_numpy(z_joint)
    else:
        z_rf = gaussianize_forward(z_joint, midas)
    scale = max(float(z_rf.std()), 1e-3)
    z_unit = z_rf / scale

    t0 = time.time()
    x_end, nfe_g = rk.generate_x_end(z_unit)
    gen_sec = time.time() - t0
    y = hard_encode(x_end)
    y01 = np.clip(y, 0, 1)

    save_image(y01, gdir / "stego_float.png")
    save_png_u8(y01, gdir / "stego_u8.png")
    save_png_u16(y01, gdir / "stego_u16.png")

    def recover(yq: np.ndarray, tag: str) -> dict:
        t1 = time.time()
        z_hat, nfe = rk.invert_from_x(hard_decode(yq))
        z_pre = z_hat * scale
        if whitener is not None:
            z_pre = whitener.inverse_numpy(z_pre)
        else:
            z_pre = gaussianize_inverse(z_pre, midas)
        packed = joint_inverse(joint, z_pre, device)
        rec = decode_batched(vae, unpack_reshape(packed, pack_n, latent_shape), 8)
        m = metrics_pair(secrets, rec)
        m.update({"nfe_invert": int(nfe), "invert_sec": time.time() - t1, "rec": rec})
        # save all recovered images for the group (may be many; keep first preview + grid)
        rec_dir = gdir / f"recon_{tag}"
        rec_dir.mkdir(parents=True, exist_ok=True)
        for i in range(min(preview, pack_n)):
            save_image(secrets[i], gdir / "secrets" / f"{i:03d}.png")
            save_image(rec[i], rec_dir / f"{i:03d}.png")
            save_image(
                hstack_images([secrets[i], y01, rec[i]]),
                gdir / f"compare_{tag}_{i:03d}.png",
            )
        # also save full recon stack as npz for offline analysis (optional size)
        np.savez_compressed(gdir / f"recon_{tag}.npz", rec=rec.astype(np.float32))
        return m

    m_float = recover(y01, "float")
    m_u8 = recover(load_png01(gdir / "stego_u8.png"), "u8")
    m_u16 = recover(load_png01(gdir / "stego_u16.png"), "u16")

    # save a few secrets always
    (gdir / "secrets").mkdir(parents=True, exist_ok=True)
    for i in range(min(preview, pack_n)):
        save_image(secrets[i], gdir / "secrets" / f"{i:03d}.png")
        save_image(vae_rec[i], gdir / "vae_recon" / f"{i:03d}.png")

    row = {
        "N": pack_n,
        "sources_head": sources[:4],
        "vae": vae_m,
        "scale": scale,
        "nfe_generate": int(nfe_g),
        "generate_sec": gen_sec,
        "x_end_max_abs": float(np.max(np.abs(x_end))),
        "x_end_frac_gt1": float((np.abs(x_end) > 1.0).mean()),
        "float": {k: m_float[k] for k in ("psnr", "ssim", "mae", "mse", "nfe_invert", "invert_sec")},
        "u8": {k: m_u8[k] for k in ("psnr", "ssim", "mae", "mse", "nfe_invert", "invert_sec")},
        "u16": {k: m_u16[k] for k in ("psnr", "ssim", "mae", "mse", "nfe_invert", "invert_sec")},
    }
    save_json(row, gdir / "metrics.json")
    print(
        f"    float={row['float']['psnr']:.2f}/{row['float']['ssim']:.3f} "
        f"u8={row['u8']['psnr']:.2f}/{row['u8']['ssim']:.3f} "
        f"u16={row['u16']['psnr']:.2f}/{row['u16']['ssim']:.3f} "
        f"vae={row['vae']['psnr']:.2f}",
        flush=True,
    )
    return row


def flatten_row(dataset: str, model_key: str, group: int, row: dict) -> dict:
    out = {
        "dataset": dataset,
        "model": model_key,
        "group": group,
        "N": row["N"],
        "vae_psnr": row["vae"]["psnr"],
        "vae_ssim": row["vae"]["ssim"],
        "scale": row["scale"],
        "x_end_frac_gt1": row["x_end_frac_gt1"],
        "nfe_generate": row.get("nfe_generate"),
        "generate_sec": row.get("generate_sec"),
    }
    for bit in ("float", "u8", "u16"):
        for k in ("psnr", "ssim", "mae", "mse"):
            out[f"{bit}_{k}"] = row[bit][k]
        if isinstance(row.get(bit), dict):
            out[f"{bit}_nfe_invert"] = row[bit].get("nfe_invert")
            out[f"{bit}_invert_sec"] = row[bit].get("invert_sec")
    return out


def run_combo(
    model_key: str,
    dataset: str,
    files: list[Path],
    num_groups: int,
    preview: int,
    device: str,
    ode_tol: float,
    img_start: int,
    rk: RK45WithXEnd,
    midas: MidasGaussConfig | None = None,
    whitener=None,
    skip_existing: bool = False,
) -> list[dict]:
    cfg = MODELS[model_key]
    pack_n = capacity_n(256, cfg.f_down, cfg.latent_ch, 3)
    need = img_start + num_groups * pack_n
    if len(files) < need:
        raise RuntimeError(f"{dataset}/{model_key}: need {need} images, have {len(files)}")

    out_root = OUT / dataset / model_key
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"\n===== {dataset} × {model_key} (R={pack_n}, groups={num_groups}) =====", flush=True)

    joint = load_joint(fair_ckpt(model_key), device)
    vae = UnifiedVAE(cfg, device=device, local_files_only=True)

    flat_rows = []
    group_summaries = []
    for g in range(num_groups):
        print(f"  group {g}/{num_groups-1}", flush=True)
        gdir = out_root / f"group_{g:02d}"
        mj = gdir / "metrics.json"
        if skip_existing and mj.exists():
            row = json.loads(mj.read_text(encoding="utf-8"))
            print(f"    skip existing {gdir.name}", flush=True)
        else:
            secrets, sources = load_from_list(files, img_start + g * pack_n, pack_n, 256)
            row = eval_one_group(
                rk, joint, vae, secrets, sources, model_key, gdir, preview, device, midas, whitener
            )
        group_summaries.append({"group": g, **row})
        flat_rows.append(flatten_row(dataset, model_key, g, row))
        save_json({"groups": group_summaries}, out_root / "summary_partial.json")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # aggregate mean±std
    agg = {"dataset": dataset, "model": model_key, "N": pack_n, "num_groups": num_groups}
    for key in flat_rows[0].keys():
        if key in ("dataset", "model", "group", "N"):
            continue
        vals = [r[key] for r in flat_rows if r[key] is not None]
        if not vals:
            continue
        agg[f"{key}_mean"] = float(np.mean(vals))
        agg[f"{key}_std"] = float(np.std(vals))
    save_json({"aggregate": agg, "groups": group_summaries}, out_root / "summary.json")
    print(
        f"  >> mean u8={agg['u8_psnr_mean']:.2f}±{agg['u8_psnr_std']:.2f} "
        f"u16={agg['u16_psnr_mean']:.2f}±{agg['u16_psnr_std']:.2f}",
        flush=True,
    )

    del joint, vae
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return flat_rows, agg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["fair_flux", "fair_sd15", "fair_sana"])
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS.keys()))
    ap.add_argument("--num-groups", type=int, default=4)
    ap.add_argument("--preview", type=int, default=4)
    ap.add_argument("--img-start", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ode-tol", type=float, default=1e-5)
    ap.add_argument(
        "--midas-gamma",
        type=float,
        default=0.0,
        help="MIDAS Random Basis mix ratio; 0 disables (default, matches published tables)",
    )
    ap.add_argument(
        "--midas-alpha",
        type=float,
        default=1.0,
        help="Latent fusion weight; 1.0 disables mixing with public Gaussian",
    )
    ap.add_argument("--midas-seed", type=int, default=20260723)
    ap.add_argument(
        "--whitener-ckpt",
        type=Path,
        default=None,
        help="Learned invertible whitener checkpoint (overrides MIDAS if set)",
    )
    ap.add_argument(
        "--whitener-perm-only",
        action="store_true",
        help="Permutation + identity Q (ablation). Uses --midas-gamma/--midas-seed.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Write CSVs and per-group folders here instead of outputs/",
    )
    ap.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse group folders that already have metrics.json",
    )
    args = ap.parse_args()
    midas = midas_from_args(args.midas_gamma, args.midas_alpha, args.midas_seed)
    whitener = None
    if args.whitener_perm_only:
        gamma = args.midas_gamma if args.midas_gamma > 0 else 0.8
        whitener = LearnedBlockWhitener(
            hw=256, channels=3, block_size=256, gamma=gamma, perm_seed=args.midas_seed
        ).to(args.device).eval()
        print(f"using perm-only whitener gamma={gamma} seed={args.midas_seed}", flush=True)
    elif args.whitener_ckpt is not None:
        whitener = load_whitener(args.whitener_ckpt, args.device)

    global OUT
    if args.out_dir is not None:
        OUT = args.out_dir if args.out_dir.is_absolute() else (HERE / args.out_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    # resolve datasets once
    cache = {}
    for ds in args.datasets:
        files = resolve_dataset(ds)
        cache[ds] = files
        print(f"dataset {ds}: {len(files)} images", flush=True)

    spec = next(m for m in RF_MODELS if m["name"] == "AFHQ-Cat" and m["size"] == 256)
    rk = RK45WithXEnd(spec["ckpt"], spec["config"], args.device, ode_tol=args.ode_tol)

    all_flat, all_agg = [], []
    t0 = time.time()
    for ds in args.datasets:
        for mk in args.models:
            try:
                flat, agg = run_combo(
                    mk,
                    ds,
                    cache[ds],
                    args.num_groups,
                    args.preview,
                    args.device,
                    args.ode_tol,
                    args.img_start,
                    rk,
                    midas,
                    whitener,
                    args.skip_existing,
                )
            except Exception as e:
                print(f"[FAIL] {ds}/{mk}: {type(e).__name__}: {e}", flush=True)
                save_json(
                    {"error": f"{type(e).__name__}: {e}"},
                    OUT / ds / mk / "error.json",
                )
                continue
            all_flat.extend(flat)
            all_agg.append(agg)
            # incremental CSV
            _write_csvs(all_flat, all_agg)

    _write_csvs(all_flat, all_agg)
    save_json(
        {
            "elapsed_sec": time.time() - t0,
            "models": args.models,
            "datasets": args.datasets,
            "num_groups": args.num_groups,
            "midas": {
                "gamma": midas.gamma,
                "alpha": midas.alpha,
                "pub_seed": midas.pub_seed,
            },
            "whitener_ckpt": str(args.whitener_ckpt) if args.whitener_ckpt else None,
            "whitener_perm_only": bool(args.whitener_perm_only),
            "aggregates": all_agg,
        },
        OUT / "recovery.json",
    )
    print(f"DONE -> {OUT}", flush=True)


def _write_csvs(flat_rows: list[dict], aggs: list[dict]) -> None:
    if flat_rows:
        p = OUT / "per_group_metrics.csv"
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(flat_rows[0].keys()))
            w.writeheader()
            w.writerows(flat_rows)
    if aggs:
        p = OUT / "aggregate_metrics.csv"
        keys = sorted({k for r in aggs for k in r.keys()})
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(aggs)


if __name__ == "__main__":
    main()
