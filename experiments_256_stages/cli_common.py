"""Resolve default face_1024 folder and shared CLI bits."""
from __future__ import annotations

import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUT_ROOT = ROOT / "outputs"


def find_face_dir(explicit: str | None = None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_dir():
            raise FileNotFoundError(p)
        return p
    imgs = ROOT.parent / "imgs"
    cands = [p for p in imgs.iterdir() if p.is_dir() and p.name.startswith("face_1024")]
    if not cands:
        raise FileNotFoundError(f"no face_1024* under {imgs}")
    return cands[0]


def add_common_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--imgs", type=str, default=None, help="secret image folder")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--preview", type=int, default=4)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--steps", type=int, default=50, help="DDIM/RF steps (B/C)")


def stage_out_root(size: int) -> Path:
    """Keep 256 results at outputs/stage_*; other sizes under outputs/size{N}/."""
    if size == 256:
        return OUT_ROOT
    return OUT_ROOT / f"size{size}"
