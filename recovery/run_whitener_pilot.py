#!/usr/bin/env python3
"""Train learned whitener on FLUX JointINN, then eval 8 CelebA-HQ groups."""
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

TRAIN_OUT = HERE / "outputs" / "whitener_train" / "fair_flux"
EVAL_OUT = HERE / "outputs" / "midas_pilot" / "learned_g8"
CKPT = TRAIN_OUT / "checkpoints" / "best.pt"


def run(cmd: list[str]) -> None:
    print(">>>", " ".join(cmd), flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    rc = subprocess.call(cmd, cwd=str(ROOT), env=env)
    if rc != 0:
        raise SystemExit(rc)


def main() -> None:
    run(
        [
            PY,
            "-u",
            str(HERE / "train_whitener.py"),
            "--model",
            "fair_flux",
            "--epochs",
            "12",
            "--batch",
            "4",
            "--packs-per-epoch",
            "256",
            "--val-packs",
            "32",
            "--out-dir",
            str(TRAIN_OUT),
        ]
    )
    run(
        [
            PY,
            "-u",
            str(HERE / "eval_recovery.py"),
            "--models",
            "fair_flux",
            "--datasets",
            "CelebA-HQ",
            "--num-groups",
            "8",
            "--preview",
            "2",
            "--whitener-ckpt",
            str(CKPT),
            "--out-dir",
            str(EVAL_OUT),
        ]
    )


if __name__ == "__main__":
    main()
