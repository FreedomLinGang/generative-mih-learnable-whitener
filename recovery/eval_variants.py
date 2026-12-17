"""Multi-dataset eval: upscale 512/1024 + dual pixel_residual / hf_detail.

Saves per-group stego/recon/metrics and aggregate CSVs under
recovery/outputs/variants/.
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
from dual_latent_residual.codecs import decode_pair, encode_pair, pack_dual_pairs, unpack_dual_pairs
from dual_latent_residual.settings import SETTINGS as DUAL_SETTINGS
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
from run_inn_schemeB import RK45WithXEnd, hard_decode, hard_encode, scale_decode, scale_encode
from run_inn_u8_u16_multigroup import load_png01, save_png_u8, save_png_u16
from upscale_inn_boost.common import V1 as UPSCALE_V1
from upscale_inn_boost.common import OUT as UPSCALE_V2
from upscale_inn_boost.common import resize_batch
from upscale_pack_inn.settings import COVER, SETTINGS as UPSCALE_SETTINGS
from utils import hstack_images, psnr, save_image, save_json

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs" / "variants"

# Preferred encode mode per upscale setting (from prior best.json)
UPSCALE_PREF_ENC = {
    "flux_512_n3": "hard",
    "sd15_512_n12": "hard",
    "sana_512_n24": "hard",
    "sd15_1024_n3": "scale",
    "sana_1024_n6": "scale",
}

DUAL_SETTING_MAP = {
    "fair_flux": "flux_dual6",
    "fair_sd15": "sd15_dual24",
    "fair_sana": "sana_dual48",
}


def batch_ssim(a: np.ndarray, b: np.ndarray) -> float:
    return float(
        np.mean([ssim_fn(a[i], b[i], channel_axis=-1, data_range=1.0) for i in range(a.shape[0])])
    )


def metrics_pair(gt: np.ndarray, rec: np.ndarray) -> dict:
    return {
        "psnr": float(psnr(gt, rec)),
        "ssim": batch_ssim(gt, rec),
        "mae": float(np.mean(np.abs(gt.astype(np.float64) - rec.astype(np.float64)))),
        "mse": float(np.mean((gt.astype(np.float64) - rec.astype(np.float64)) ** 2)),
    }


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


def resolve_upscale_ckpt(name: str) -> Path:
    v2 = UPSCALE_V2 / name / "joint_inn_train" / "checkpoints" / "best.pt"
    if v2.exists():
        return v2
    v1 = UPSCALE_V1 / name / "joint_inn_train" / "checkpoints" / "best.pt"
    if v1.exists():
        return v1
    raise FileNotFoundError(f"no upscale JointINN for {name}")


def resolve_dual_ckpt(setting: str, scheme: str) -> Path:
    p = (
        ROOT
        / "dual_latent_residual"
        / "outputs"
        / setting
        / "joint_inn_train"
        / scheme
        / "checkpoints"
        / "best.pt"
    )
    if not p.exists():
        raise FileNotFoundError(p)
    return p


@torch.no_grad()
def rf_recover_chain(
    rk,
    joint,
    z_field: np.ndarray,
    undo_to_rec,  # callable(z_hat_scaled) -> rec images @256
    gdir: Path,
    preview: int,
    secrets256: np.ndarray,
    enc: str = "hard",
) -> dict:
    gdir.mkdir(parents=True, exist_ok=True)
    scale = max(float(z_field.std()), 1e-3)
    x_end, nfe_g = rk.generate_x_end(z_field / scale)
    if enc == "hard":
        y = hard_encode(x_end)
        to_x = hard_decode
        side = 1.0
    elif enc == "scale":
        y, s = scale_encode(x_end)
        to_x = lambda y01, _s=s: scale_decode(y01, _s)
        side = float(s)
    else:
        raise ValueError(enc)

    save_image(np.clip(y, 0, 1), gdir / "stego_float.png")
    save_png_u8(y, gdir / "stego_u8.png")
    save_png_u16(y, gdir / "stego_u16.png")

    def recover(yq: np.ndarray, tag: str) -> dict:
        z_hat, nfe = rk.invert_from_x(to_x(yq))
        rec = undo_to_rec(z_hat * scale)
        m = metrics_pair(secrets256, rec)
        m["nfe_invert"] = int(nfe)
        rdir = gdir / f"recon_{tag}"
        rdir.mkdir(parents=True, exist_ok=True)
        for i in range(min(preview, secrets256.shape[0])):
            save_image(secrets256[i], gdir / "secrets" / f"{i:03d}.png")
            save_image(rec[i], rdir / f"{i:03d}.png")
            save_image(
                hstack_images([secrets256[i], np.clip(y, 0, 1), rec[i]]),
                gdir / f"compare_{tag}_{i:03d}.png",
            )
        return m

    (gdir / "secrets").mkdir(parents=True, exist_ok=True)
    out = {
        "enc": enc,
        "side_s": side,
        "scale_z": scale,
        "nfe_generate": int(nfe_g),
        "oob_pct": float((np.abs(x_end) > 1.0).mean() * 100.0),
        "float": recover(np.clip(y, 0, 1), "float"),
        "u8": recover(load_png01(gdir / "stego_u8.png"), "u8"),
        "u16": recover(load_png01(gdir / "stego_u16.png"), "u16"),
    }
    return out


@torch.no_grad()
def eval_upscale_group(
    st,
    joint,
    vae,
    rk,
    secrets256: np.ndarray,
    sources: list[str],
    gdir: Path,
    preview: int,
    device: str,
    enc: str = "hard",
    midas: MidasGaussConfig | None = None,
    whitener=None,
) -> dict:
    n, L = st.pack_n, st.secret_size
    latent_shape = st.latent_shape
    enc_batch = 1 if L >= 1024 else 4
    secrets_L = resize_batch(secrets256, L)
    lats = encode_batched(vae, secrets_L, enc_batch)
    vae_rec = resize_batch(decode_batched(vae, lats, enc_batch), 256)
    vae_m = metrics_pair(secrets256, vae_rec)

    z_pack = pack_reshape(lats, (COVER, COVER, 3))
    z_joint = joint_forward(joint, z_pack, device)
    midas = midas or MidasGaussConfig()
    native_buf: list[np.ndarray] = []
    if whitener is not None:
        z_rf = whitener.forward_numpy(z_joint)

        def undo_to_rec(z_scaled):
            packed = joint_inverse(joint, whitener.inverse_numpy(z_scaled), device)
            rec_L = decode_batched(vae, unpack_reshape(packed, n, latent_shape), enc_batch)
            native_buf.append(rec_L)
            return resize_batch(rec_L, 256)

    else:
        z_rf = gaussianize_forward(z_joint, midas)

        def undo_to_rec(z_scaled):
            packed = joint_inverse(joint, gaussianize_inverse(z_scaled, midas), device)
            rec_L = decode_batched(vae, unpack_reshape(packed, n, latent_shape), enc_batch)
            native_buf.append(rec_L)
            return resize_batch(rec_L, 256)

    rec = rf_recover_chain(rk, joint, z_rf, undo_to_rec, gdir, preview, secrets256, enc)
    if len(native_buf) >= 3:
        for tag, rec_L in zip(("float", "u8", "u16"), native_buf[:3]):
            nm = metrics_pair(secrets_L, rec_L)
            rec[tag]["native_psnr"] = nm["psnr"]
            rec[tag]["native_ssim"] = nm["ssim"]
    row = {
        "method": f"upscale_{L}",
        "setting": st.name,
        "L": L,
        "N": n,
        "sources_head": sources[:4],
        "vae": vae_m,
        **{k: rec[k] for k in ("enc", "side_s", "scale_z", "nfe_generate", "oob_pct", "float", "u8", "u16")},
    }
    save_json(row, gdir / "metrics.json")
    print(
        f"      u8={row['u8']['psnr']:.2f}/{row['u8']['ssim']:.3f} "
        f"u16={row['u16']['psnr']:.2f}/{row['u16']['ssim']:.3f} "
        f"vae={vae_m['psnr']:.2f} oob={row['oob_pct']:.3f}%",
        flush=True,
    )
    return row


@torch.no_grad()
def eval_dual_group(
    st,
    scheme: str,
    joint,
    vae,
    rk,
    secrets256: np.ndarray,
    sources: list[str],
    gdir: Path,
    preview: int,
    device: str,
    midas: MidasGaussConfig | None = None,
    whitener=None,
) -> dict:
    n = st.pack_n
    zb, zr = encode_pair(scheme, vae, secrets256, batch=8)
    vae_rec = decode_pair(scheme, vae, zb, zr, batch=8)
    vae_m = metrics_pair(secrets256, vae_rec)
    z_pack = pack_dual_pairs(zb, zr, (COVER, COVER, 3))
    z_joint = joint_forward(joint, z_pack, device)
    midas = midas or MidasGaussConfig()
    if whitener is not None:
        z_rf = whitener.forward_numpy(z_joint)

        def undo_to_rec(z_scaled):
            packed = joint_inverse(joint, whitener.inverse_numpy(z_scaled), device)
            b, r = unpack_dual_pairs(packed, n, st.latent_shape)
            return decode_pair(scheme, vae, b, r, batch=8)

    else:
        z_rf = gaussianize_forward(z_joint, midas)

        def undo_to_rec(z_scaled):
            packed = joint_inverse(joint, gaussianize_inverse(z_scaled, midas), device)
            b, r = unpack_dual_pairs(packed, n, st.latent_shape)
            return decode_pair(scheme, vae, b, r, batch=8)

    rec = rf_recover_chain(rk, joint, z_rf, undo_to_rec, gdir, preview, secrets256, "hard")
    row = {
        "method": scheme,
        "setting": st.name,
        "L": 256,
        "N": n,
        "sources_head": sources[:4],
        "vae": vae_m,
        **{k: rec[k] for k in ("enc", "side_s", "scale_z", "nfe_generate", "oob_pct", "float", "u8", "u16")},
    }
    save_json(row, gdir / "metrics.json")
    print(
        f"      u8={row['u8']['psnr']:.2f}/{row['u8']['ssim']:.3f} "
        f"u16={row['u16']['psnr']:.2f}/{row['u16']['ssim']:.3f} "
        f"vae={vae_m['psnr']:.2f}",
        flush=True,
    )
    return row


def flatten(dataset: str, model_key: str, method: str, setting: str, group: int, row: dict) -> dict:
    out = {
        "dataset": dataset,
        "model": model_key,
        "method": method,
        "setting": setting,
        "group": group,
        "N": row["N"],
        "L": row.get("L", 256),
        "enc": row.get("enc", "hard"),
        "vae_psnr": row["vae"]["psnr"],
        "vae_ssim": row["vae"]["ssim"],
        "oob_pct": row.get("oob_pct", 0.0),
    }
    for bit in ("float", "u8", "u16"):
        for k in ("psnr", "ssim", "mae", "mse"):
            out[f"{bit}_{k}"] = row[bit][k]
        if "native_psnr" in row[bit]:
            out[f"{bit}_native_psnr"] = row[bit]["native_psnr"]
            out[f"{bit}_native_ssim"] = row[bit]["native_ssim"]
        if "nfe_invert" in row[bit]:
            out[f"{bit}_nfe_invert"] = row[bit]["nfe_invert"]
    out["nfe_generate"] = row.get("nfe_generate")
    return out


def write_csvs(flat: list[dict], aggs: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if flat:
        p = OUT / "per_group_variants.csv"
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(flat[0].keys()))
            w.writeheader()
            w.writerows(flat)
    if aggs:
        p = OUT / "aggregate_variants.csv"
        keys = sorted({k for r in aggs for k in r.keys()})
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(aggs)


def aggregate(flat_rows: list[dict], meta: dict) -> dict:
    agg = dict(meta)
    skip = ("dataset", "model", "method", "setting", "group", "N", "L", "enc")
    keys = [k for k in flat_rows[0].keys() if k not in skip]
    for k in keys:
        vals = [r[k] for r in flat_rows if r.get(k) is not None]
        if not vals:
            continue
        agg[f"{k}_mean"] = float(np.mean(vals))
        agg[f"{k}_std"] = float(np.std(vals))
    return agg


def run_upscale(
    setting_name: str,
    datasets: dict[str, list[Path]],
    num_groups: int,
    preview: int,
    device: str,
    rk: RK45WithXEnd,
    flat_all: list,
    agg_all: list,
    midas: MidasGaussConfig | None = None,
    whitener=None,
    skip_existing: bool = False,
) -> None:
    st = UPSCALE_SETTINGS[setting_name]
    enc = UPSCALE_PREF_ENC[setting_name]
    cfg = MODELS[st.model_key]
    ckpt = resolve_upscale_ckpt(setting_name)
    print(f"\n######## UPSCALE {setting_name} enc={enc} ckpt={ckpt} ########", flush=True)
    joint = load_joint(ckpt, device)
    vae = UnifiedVAE(cfg, device=device, local_files_only=True)

    for ds, files in datasets.items():
        need = num_groups * st.pack_n
        if len(files) < need:
            print(f"[skip] {ds}/{setting_name}: need {need}, have {len(files)}", flush=True)
            continue
        print(f"\n===== {ds} × {setting_name} (L={st.secret_size}, N={st.pack_n}) =====", flush=True)
        flat_rows = []
        for g in range(num_groups):
            secrets, sources = load_from_list(files, g * st.pack_n, st.pack_n, 256)
            gdir = OUT / ds / setting_name / f"group_{g:02d}"
            print(f"  group {g}", flush=True)
            mj = gdir / "metrics.json"
            if skip_existing and mj.exists():
                row = json.loads(mj.read_text(encoding="utf-8"))
                print(f"    skip existing {gdir.name}", flush=True)
            else:
                row = eval_upscale_group(
                    st, joint, vae, rk, secrets, sources, gdir, preview, device, enc, midas, whitener
                )
            flat_rows.append(flatten(ds, st.model_key, f"upscale_{st.secret_size}", setting_name, g, row))
            write_csvs(flat_all + flat_rows, agg_all)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        agg = aggregate(
            flat_rows,
            {
                "dataset": ds,
                "model": st.model_key,
                "method": f"upscale_{st.secret_size}",
                "setting": setting_name,
                "N": st.pack_n,
                "L": st.secret_size,
                "enc": enc,
                "num_groups": num_groups,
            },
        )
        agg_all.append(agg)
        flat_all.extend(flat_rows)
        write_csvs(flat_all, agg_all)
        print(
            f"  >> mean u8={agg['u8_psnr_mean']:.2f} u16={agg['u16_psnr_mean']:.2f}",
            flush=True,
        )

    del joint, vae
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_dual(
    model_key: str,
    scheme: str,
    datasets: dict[str, list[Path]],
    num_groups: int,
    preview: int,
    device: str,
    rk: RK45WithXEnd,
    flat_all: list,
    agg_all: list,
    midas: MidasGaussConfig | None = None,
    whitener=None,
    skip_existing: bool = False,
) -> None:
    setting_name = DUAL_SETTING_MAP[model_key]
    st = DUAL_SETTINGS[setting_name]
    cfg = MODELS[model_key]
    ckpt = resolve_dual_ckpt(setting_name, scheme)
    print(f"\n######## DUAL {setting_name}/{scheme} ########", flush=True)
    joint = load_joint(ckpt, device)
    vae = UnifiedVAE(cfg, device=device, local_files_only=True)

    for ds, files in datasets.items():
        need = num_groups * st.pack_n
        if len(files) < need:
            print(f"[skip] {ds}/{setting_name}/{scheme}: need {need}, have {len(files)}", flush=True)
            continue
        print(f"\n===== {ds} × {setting_name}/{scheme} (N={st.pack_n}) =====", flush=True)
        flat_rows = []
        for g in range(num_groups):
            secrets, sources = load_from_list(files, g * st.pack_n, st.pack_n, 256)
            gdir = OUT / ds / f"{setting_name}_{scheme}" / f"group_{g:02d}"
            print(f"  group {g}", flush=True)
            mj = gdir / "metrics.json"
            if skip_existing and mj.exists():
                row = json.loads(mj.read_text(encoding="utf-8"))
                print(f"    skip existing {gdir.name}", flush=True)
            else:
                row = eval_dual_group(
                    st, scheme, joint, vae, rk, secrets, sources, gdir, preview, device, midas, whitener
                )
            flat_rows.append(flatten(ds, model_key, scheme, setting_name, g, row))
            write_csvs(flat_all + flat_rows, agg_all)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        agg = aggregate(
            flat_rows,
            {
                "dataset": ds,
                "model": model_key,
                "method": scheme,
                "setting": setting_name,
                "N": st.pack_n,
                "L": 256,
                "enc": "hard",
                "num_groups": num_groups,
            },
        )
        agg_all.append(agg)
        flat_all.extend(flat_rows)
        write_csvs(flat_all, agg_all)
        print(
            f"  >> mean u8={agg['u8_psnr_mean']:.2f} u16={agg['u16_psnr_mean']:.2f}",
            flush=True,
        )

    del joint, vae
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS.keys()))
    ap.add_argument(
        "--upscale-settings",
        nargs="*",
        default=list(UPSCALE_PREF_ENC.keys()),
    )
    ap.add_argument(
        "--dual-models",
        nargs="*",
        default=["fair_flux", "fair_sd15", "fair_sana"],
    )
    ap.add_argument("--dual-schemes", nargs="*", default=["pixel_residual", "hf_detail"])
    ap.add_argument("--num-groups", type=int, default=4)
    ap.add_argument("--preview", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ode-tol", type=float, default=1e-5)
    ap.add_argument("--skip-upscale", action="store_true")
    ap.add_argument("--skip-dual", action="store_true")
    ap.add_argument("--midas-gamma", type=float, default=0.0)
    ap.add_argument("--midas-alpha", type=float, default=1.0)
    ap.add_argument("--midas-seed", type=int, default=20260723)
    ap.add_argument("--whitener-ckpt", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()
    midas = midas_from_args(args.midas_gamma, args.midas_alpha, args.midas_seed)
    whitener = None
    if args.whitener_ckpt is not None:
        whitener = load_whitener(args.whitener_ckpt, args.device)

    global OUT
    if args.out_dir is not None:
        OUT = args.out_dir if args.out_dir.is_absolute() else (HERE / args.out_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    ds_cache = {}
    for ds in args.datasets:
        files = resolve_dataset(ds)
        ds_cache[ds] = files
        print(f"dataset {ds}: {len(files)} images", flush=True)

    spec = next(m for m in RF_MODELS if m["name"] == "AFHQ-Cat" and m["size"] == 256)
    rk = RK45WithXEnd(spec["ckpt"], spec["config"], args.device, ode_tol=args.ode_tol)

    flat_all: list[dict] = []
    agg_all: list[dict] = []
    t0 = time.time()

    if not args.skip_upscale:
        for name in args.upscale_settings:
            try:
                run_upscale(
                    name, ds_cache, args.num_groups, args.preview, args.device, rk, flat_all, agg_all,
                    midas, whitener, args.skip_existing,
                )
            except Exception as e:
                print(f"[FAIL upscale {name}] {type(e).__name__}: {e}", flush=True)
                save_json({"error": f"{type(e).__name__}: {e}"}, OUT / f"error_upscale_{name}.json")

    if not args.skip_dual:
        for mk in args.dual_models:
            for scheme in args.dual_schemes:
                try:
                    run_dual(
                        mk, scheme, ds_cache, args.num_groups, args.preview, args.device, rk, flat_all, agg_all,
                        midas, whitener, args.skip_existing,
                    )
                except Exception as e:
                    print(f"[FAIL dual {mk}/{scheme}] {type(e).__name__}: {e}", flush=True)
                    save_json(
                        {"error": f"{type(e).__name__}: {e}"},
                        OUT / f"error_dual_{mk}_{scheme}.json",
                    )

    write_csvs(flat_all, agg_all)
    save_json(
        {
            "elapsed_sec": time.time() - t0,
            "datasets": args.datasets,
            "upscale_settings": args.upscale_settings,
            "dual_models": args.dual_models,
            "dual_schemes": args.dual_schemes,
            "num_groups": args.num_groups,
            "midas": {"gamma": midas.gamma, "alpha": midas.alpha, "pub_seed": midas.pub_seed},
            "whitener_ckpt": str(args.whitener_ckpt) if args.whitener_ckpt else None,
            "n_flat": len(flat_all),
            "n_agg": len(agg_all),
        },
        OUT / "variants_summary.json",
    )
    print(f"DONE variants -> {OUT}  rows={len(flat_all)} agg={len(agg_all)}", flush=True)


if __name__ == "__main__":
    main()
