"""Orchestrate recovery evaluation runs."""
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


def main() -> None:
    cmd = [
        PY,
        "-u",
        str(HERE / "eval_recovery.py"),
        "--models",
        "fair_flux",
        "fair_sd15",
        "fair_sana",
        "--datasets",
        "CelebA-HQ",
        "COCO",
        "DIV2K",
        "VOC2012",
        "VOC2007",
        "--num-groups",
        "4",
        "--preview",
        "4",
    ]
    # allow extra args pass-through
    cmd.extend(sys.argv[1:])
    print(">>>", " ".join(cmd), flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    raise SystemExit(subprocess.call(cmd, cwd=str(ROOT), env=env))


if __name__ == "__main__":
    main()
