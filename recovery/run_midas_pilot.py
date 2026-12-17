#!/usr/bin/env python3
"""FLUX × CelebA-HQ 8-group pilot: JointINN vs JointINN+MIDAS random basis.

Writes to outputs/midas_pilot/{baseline_g8,midas_g8} so published tables stay intact.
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


def run(tag: str, extra: list[str]) -> int:
    out = HERE / "outputs" / "midas_pilot" / tag
    cmd = [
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
        "--out-dir",
        str(out),
        *extra,
    ]
    print(">>>", " ".join(cmd), flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    return subprocess.call(cmd, cwd=str(ROOT), env=env)


def main() -> None:
    rc = run("baseline_g8", ["--midas-gamma", "0.0", "--midas-alpha", "1.0"])
    if rc != 0:
        raise SystemExit(rc)
    rc = run("midas_g8", ["--midas-gamma", "0.8", "--midas-alpha", "1.0"])
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
