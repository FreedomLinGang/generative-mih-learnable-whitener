#!/usr/bin/env python3
"""Fill P0 items 1,3,4 (skip HiNet/ISN/DeepMIH SOTA).

1. Main table: remaining SD1.5/Sana datasets, 8 groups, learned Q
3. CelebA-HQ upscale + dual hf-detail with dedicated W
4. W hyperparam ablation (gamma/block) on FLUX CelebA
Native PSNR is recorded in upscale W eval.
Efficiency is harvested separately by collect_efficiency.py
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PY = r"E:\Anaconda3\envs\torchgpu\python.exe"
if not Path(PY).exists():
    PY = sys.executable

PILOT = HERE / "outputs" / "midas_pilot"
WROOT = HERE / "outputs" / "whitener_train"
UPSCALE_CACHE = ROOT / "upscale_pack_inn" / "outputs"
UPSCALE_V2 = ROOT / "upscale_inn_boost" / "outputs"
FAIR = ROOT / "fair_tri_rgb"

UPSCALE = {
    "flux_512_n3": ("fair_flux", 3, "flux"),
    "sd15_512_n12": ("fair_sd15", 12, "sd15"),
    "sana_512_n24": ("fair_sana", 24, "sana"),
    "sd15_1024_n3": ("fair_sd15", 3, "sd15"),
    "sana_1024_n6": ("fair_sana", 6, "sana"),
}
DUAL = {
    "fair_flux": ("flux_dual6", 12, "flux"),
    "fair_sd15": ("sd15_dual24", 48, "sd15"),
    "fair_sana": ("sana_dual48", 96, "sana"),
}
REST_DS = ["COCO", "DIV2K", "VOC2012", "VOC2007"]


def run(cmd: list[str]) -> None:
    print(">>>", " ".join(cmd), flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    rc = subprocess.call(cmd, cwd=str(ROOT), env=env)
    if rc != 0:
        raise SystemExit(rc)


def upscale_ckpt(name: str) -> Path:
    v2 = UPSCALE_V2 / name / "joint_inn_train" / "checkpoints" / "best.pt"
    if v2.exists():
        return v2
    v1 = ROOT / "upscale_pack_inn" / "outputs" / name / "joint_inn_train" / "checkpoints" / "best.pt"
    if v1.exists():
        return v1
    raise FileNotFoundError(name)


def dual_ckpt(setting: str, scheme: str) -> Path:
    p = ROOT / "dual_latent_residual" / "outputs" / setting / "joint_inn_train" / scheme / "checkpoints" / "best.pt"
    if not p.exists():
        raise FileNotFoundError(p)
    return p


def train_w(out: Path, model: str, joint: Path, cache: Path, pack_n: int, extra: list[str] | None = None) -> Path:
    ckpt = out / "checkpoints" / "best.pt"
    if ckpt.exists():
        print(f"skip train, have {ckpt}", flush=True)
        return ckpt
    cmd = [
        PY, "-u", str(HERE / "train_whitener.py"),
        "--model", model,
        "--joint-ckpt", str(joint),
        "--latent-cache", str(cache),
        "--pack-n", str(pack_n),
        "--epochs", "12",
        "--batch", "4",
        "--packs-per-epoch", "256",
        "--val-packs", "32",
        "--out-dir", str(out),
    ]
    if extra:
        cmd.extend(extra)
    run(cmd)
    return ckpt


def main() -> None:
    w_sd = WROOT / "fair_sd15" / "checkpoints" / "best.pt"
    w_sa = WROOT / "fair_sana" / "checkpoints" / "best.pt"
    if not w_sd.exists() or not w_sa.exists():
        raise SystemExit("need fair_sd15 / fair_sana whitener ckpts")

    # --- 1. remaining 8-group main table ---
    run([
        PY, "-u", str(HERE / "eval_recovery.py"),
        "--models", "fair_sd15",
        "--datasets", *REST_DS,
        "--num-groups", "8", "--preview", "1",
        "--whitener-ckpt", str(w_sd),
        "--out-dir", str(PILOT / "sd15_learned_more"),
        "--skip-existing",
    ])
    run([
        PY, "-u", str(HERE / "eval_recovery.py"),
        "--models", "fair_sana",
        "--datasets", *REST_DS,
        "--num-groups", "8", "--preview", "1",
        "--whitener-ckpt", str(w_sa),
        "--out-dir", str(PILOT / "sana_learned_more"),
        "--skip-existing",
    ])

    # --- 3a. upscale W + CelebA eval (native PSNR included) ---
    for name, (mk, pack_n, _tag) in UPSCALE.items():
        cache = UPSCALE_CACHE / name / "latent_cache"
        wdir = WROOT / f"upscale_{name}"
        wckpt = train_w(wdir, mk, upscale_ckpt(name), cache, pack_n)
        run([
            PY, "-u", str(HERE / "eval_variants.py"),
            "--datasets", "CelebA-HQ",
            "--upscale-settings", name,
            "--skip-dual",
            "--num-groups", "4", "--preview", "1",
            "--whitener-ckpt", str(wckpt),
            "--out-dir", str(PILOT / "variants_w" / name),
            "--skip-existing",
        ])

    # --- 3b. dual hf W + CelebA eval ---
    for mk, (setting, pack_n, sub) in DUAL.items():
        cache = FAIR / sub / "outputs" / "latent_cache"
        wdir = WROOT / f"dual_{setting}_hf"
        wckpt = train_w(wdir, mk, dual_ckpt(setting, "hf_detail"), cache, pack_n)
        run([
            PY, "-u", str(HERE / "eval_variants.py"),
            "--datasets", "CelebA-HQ",
            "--skip-upscale",
            "--dual-models", mk,
            "--dual-schemes", "hf_detail",
            "--num-groups", "4", "--preview", "1",
            "--whitener-ckpt", str(wckpt),
            "--out-dir", str(PILOT / "dual_w" / setting),
            "--skip-existing",
        ])

    # --- 4. FLUX W hyperparams (CelebA 4 groups) ---
    flux_joint = FAIR / "flux" / "outputs" / "joint_inn_train" / "checkpoints" / "best.pt"
    flux_cache = FAIR / "flux" / "outputs" / "latent_cache"
    for tag, extra in (
        ("gamma05", ["--gamma", "0.5"]),
        ("block128", ["--block-size", "128"]),
    ):
        wdir = WROOT / f"fair_flux_{tag}"
        wckpt = train_w(wdir, "fair_flux", flux_joint, flux_cache, 12, extra)
        run([
            PY, "-u", str(HERE / "eval_recovery.py"),
            "--models", "fair_flux",
            "--datasets", "CelebA-HQ",
            "--num-groups", "4", "--preview", "1",
            "--whitener-ckpt", str(wckpt),
            "--out-dir", str(PILOT / f"ablate_flux_{tag}"),
            "--skip-existing",
        ])

    run([PY, "-u", str(HERE / "summarize_p014.py")])
    print("P014 DONE", flush=True)


if __name__ == "__main__":
    main()
