#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Diagnose JointINN output vs N(0,I), with optional MIDAS Gaussianization.

Does not run the rectified flow. Measures mean/std/excess kurtosis/spatial
correlation/spectral log-power variance, plus Random Basis invertibility.

Example:
  python recovery/diag_inn_gaussian.py --models fair_flux --device cuda
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from multi_cap.run_eval import joint_forward, load_joint
from recovery.eval_recovery import fair_ckpt
from recovery.midas_gaussianize import (
    MidasGaussConfig,
    gaussianize_forward,
    gaussianize_inverse,
)


def spatial_corr(z: np.ndarray, lag: int = 1) -> float:
    """Mean |Pearson corr| at lag along H and W. z: (H,W,C)."""
    vals = []
    for axis in (0, 1):
        a = np.take(z, indices=range(0, z.shape[axis] - lag), axis=axis)
        b = np.take(z, indices=range(lag, z.shape[axis]), axis=axis)
        a0 = a - a.mean()
        b0 = b - b.mean()
        den = float(a0.std() * b0.std()) + 1e-8
        vals.append(abs(float((a0 * b0).mean()) / den))
    return float(np.mean(vals))


def excess_kurtosis(z: np.ndarray) -> float:
    x = z.reshape(-1).astype(np.float64)
    x = x - x.mean()
    m2 = np.mean(x**2) + 1e-12
    m4 = np.mean(x**4)
    return float(m4 / (m2**2) - 3.0)


def spectral_logp_var(z: np.ndarray) -> float:
    chans = []
    for c in range(z.shape[-1]):
        spec = np.fft.rfft2(z[..., c])
        power = (spec.real**2 + spec.imag**2).clip(min=1e-12)
        chans.append(np.log(power).var())
    return float(np.mean(chans))


def gauss_report(name: str, z: np.ndarray) -> dict:
    x = z.reshape(-1).astype(np.float64)
    row = {
        "name": name,
        "mean": float(x.mean()),
        "std": float(x.std()),
        "excess_kurtosis": excess_kurtosis(z),
        "spatial_corr_lag1": spatial_corr(z, 1),
        "spatial_corr_lag4": spatial_corr(z, 4),
        "spectral_logp_var": spectral_logp_var(z),
        "frac_abs_gt3": float(np.mean(np.abs(x) > 3.0)),
        "nll_unit_gauss": float(0.5 * (np.mean(x**2) + math.log(2 * math.pi))),
    }
    return row


def structured_pack(hw: int = 256) -> np.ndarray:
    """Synthetic packed field with strong block structure (worst-case residual)."""
    g = np.linspace(-1.5, 1.5, hw, dtype=np.float32)
    yy, xx = np.meshgrid(g, g, indexing="ij")
    field = np.stack(
        [
            np.sin(8 * xx) * np.cos(4 * yy),
            np.sign(xx) * np.abs(yy) ** 0.5,
            ((xx * 16).astype(np.int32) % 7 - 3) / 3.0,
        ],
        axis=-1,
    )
    return field.astype(np.float64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["fair_flux", "fair_sd15", "fair_sana"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--midas-gamma", type=float, default=0.8)
    ap.add_argument("--midas-alpha", type=float, default=1.0)
    ap.add_argument("--midas-seed", type=int, default=20260723)
    args = ap.parse_args()

    cfg = MidasGaussConfig(
        gamma=args.midas_gamma,
        alpha=args.midas_alpha,
        pub_seed=args.midas_seed,
        ref_seed=args.midas_seed + 1,
    )
    pack = structured_pack()
    rng = np.random.default_rng(0)
    gauss = rng.standard_normal(pack.shape)

    out = {
        "midas": {"gamma": cfg.gamma, "alpha": cfg.alpha, "seed": cfg.pub_seed},
        "reference_N01": gauss_report("true_N01", gauss),
        "structured_pack": gauss_report("structured_pack", pack),
        "models": {},
    }

    # invertibility of MIDAS on a random field
    mixed = gaussianize_forward(gauss, cfg)
    rec = gaussianize_inverse(mixed, cfg)
    out["midas_roundtrip_max_abs"] = float(np.max(np.abs(rec - gauss)))
    out["midas_on_N01"] = gauss_report("midas(N01)", mixed)
    out["midas_on_structured"] = gauss_report("midas(structured)", gaussianize_forward(pack, cfg))

    for mk in args.models:
        ckpt = fair_ckpt(mk)
        if not ckpt.is_file():
            out["models"][mk] = {"error": f"missing {ckpt}"}
            continue
        joint = load_joint(ckpt, args.device)
        z = joint_forward(joint, pack, args.device)
        z_m = gaussianize_forward(z, cfg)
        z_back = gaussianize_inverse(z_m, cfg)
        rec_pack_max = float(np.max(np.abs(z_back - z)))
        out["models"][mk] = {
            "inn_on_structured": gauss_report("T(structured)", z),
            "inn_then_midas": gauss_report("midas(T(structured))", z_m),
            "midas_roundtrip_max_abs_on_z": rec_pack_max,
        }
        del joint
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    dest = Path(__file__).resolve().parent / "outputs" / "inn_gaussian_diag.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"saved {dest}")


if __name__ == "__main__":
    main()
