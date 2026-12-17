#!/usr/bin/env python3
"""Run the paper plan in order on one GPU.

1) FLUX CelebA-HQ perm-only ablation (Q=I)
2) FLUX remaining 4 datasets, 8 groups, learned whitener
3) Train SD1.5 / Sana whiteners
4) CelebA-HQ 8-group three-column for SD1.5 and Sana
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
FLUX_W = HERE / "outputs" / "whitener_train" / "fair_flux" / "checkpoints" / "best.pt"
EVAL = HERE / "eval_recovery.py"
TRAIN = HERE / "train_whitener.py"


def run(cmd: list[str]) -> None:
    print(">>>", " ".join(cmd), flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    rc = subprocess.call(cmd, cwd=str(ROOT), env=env)
    if rc != 0:
        raise SystemExit(rc)


def eval_cmd(**kwargs) -> list[str]:
    cmd = [PY, "-u", str(EVAL), "--preview", "1", "--num-groups", "8"]
    for k, v in kwargs.items():
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            if v:
                cmd.append(flag)
        elif isinstance(v, (list, tuple)):
            cmd.append(flag)
            cmd.extend(str(x) for x in v)
        else:
            cmd.extend([flag, str(v)])
    return cmd


def main() -> None:
    if not FLUX_W.is_file():
        raise SystemExit(f"missing FLUX whitener {FLUX_W}")

    # 1. perm-only ablation
    run(
        eval_cmd(
            models=["fair_flux"],
            datasets=["CelebA-HQ"],
            whitener_perm_only=True,
            midas_gamma="0.8",
            out_dir=PILOT / "perm_g8",
        )
    )

    # 2. FLUX 8-group learned whitener on the other four datasets
    run(
        eval_cmd(
            models=["fair_flux"],
            datasets=["COCO", "DIV2K", "VOC2012", "VOC2007"],
            whitener_ckpt=FLUX_W,
            out_dir=PILOT / "flux_whitener_g8",
        )
    )

    # 3. train SD1.5 / Sana whiteners
    for mk in ("fair_sd15", "fair_sana"):
        run(
            [
                PY,
                "-u",
                str(TRAIN),
                "--model",
                mk,
                "--epochs",
                "12",
                "--batch",
                "4",
                "--packs-per-epoch",
                "256",
                "--val-packs",
                "32",
                "--out-dir",
                str(HERE / "outputs" / "whitener_train" / mk),
            ]
        )

    # 4–5. CelebA-HQ three-column for SD1.5 and Sana
    for mk, tag in (("fair_sd15", "sd15"), ("fair_sana", "sana")):
        wckpt = HERE / "outputs" / "whitener_train" / mk / "checkpoints" / "best.pt"
        run(
            eval_cmd(
                models=[mk],
                datasets=["CelebA-HQ"],
                out_dir=PILOT / f"{tag}_baseline_g8",
            )
        )
        run(
            eval_cmd(
                models=[mk],
                datasets=["CelebA-HQ"],
                midas_gamma="0.8",
                out_dir=PILOT / f"{tag}_midas_g8",
            )
        )
        run(
            eval_cmd(
                models=[mk],
                datasets=["CelebA-HQ"],
                whitener_ckpt=wckpt,
                out_dir=PILOT / f"{tag}_learned_g8",
            )
        )

    run([PY, "-u", str(HERE / "summarize_plan.py")])
    print("PLAN DONE", flush=True)


if __name__ == "__main__":
    main()
