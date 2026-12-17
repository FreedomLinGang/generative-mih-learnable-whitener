#!/usr/bin/env python3
"""Collect plan-seq metrics into one markdown table."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PILOT = HERE / "outputs" / "midas_pilot"


def load_agg(tag: str, dataset: str = "CelebA-HQ", model: str = "fair_flux") -> dict | None:
    p = PILOT / tag / dataset / model / "summary.json"
    if not p.is_file():
        p = PILOT / tag / "CelebA-HQ" / model / "summary.json"
    if not p.is_file():
        # flux_whitener_g8 uses dataset subfolders
        p = PILOT / tag / dataset / model / "summary.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))["aggregate"]


def row(name: str, agg: dict | None) -> str:
    if agg is None:
        return f"| {name} | — | — | — | — |"
    return (
        f"| {name} | {agg['float_psnr_mean']:.2f}±{agg['float_psnr_std']:.2f} "
        f"| {agg['u8_psnr_mean']:.2f}±{agg['u8_psnr_std']:.2f} "
        f"| {agg['x_end_frac_gt1_mean']*100:.3f}% "
        f"| {agg['vae_psnr_mean']:.2f} |"
    )


def main() -> None:
    lines = ["# Plan results", "", "## 1. FLUX CelebA-HQ ablation (8 groups)", ""]
    lines += [
        "| method | float | u8 | oob | VAE |",
        "|---|---:|---:|---:|---:|",
        row("JointINN", load_agg("baseline_g8")),
        row("perm only (Q=I)", load_agg("perm_g8")),
        row("MIDAS random Q", load_agg("midas_g8")),
        row("learned Q", load_agg("learned_g8")),
        "",
        "## 2. FLUX learned whitener, 8 groups",
        "",
        "| dataset | float | u8 | oob | VAE |",
        "|---|---:|---:|---:|---:|",
        row("CelebA-HQ", load_agg("learned_g8")),
    ]
    for ds in ("COCO", "DIV2K", "VOC2012", "VOC2007"):
        lines.append(row(ds, load_agg("flux_whitener_g8", ds, "fair_flux")))
    lines += ["", "## 3. CelebA-HQ three-column, 8 groups", ""]
    for mk, tag, title in (
        ("fair_sd15", "sd15", "SD1.5"),
        ("fair_sana", "sana", "Sana"),
    ):
        lines += [
            f"### {title}",
            "",
            "| method | float | u8 | oob | VAE |",
            "|---|---:|---:|---:|---:|",
            row("JointINN", load_agg(f"{tag}_baseline_g8", "CelebA-HQ", mk)),
            row("MIDAS random Q", load_agg(f"{tag}_midas_g8", "CelebA-HQ", mk)),
            row("learned Q", load_agg(f"{tag}_learned_g8", "CelebA-HQ", mk)),
            "",
        ]
    dest = PILOT / "PLAN_RESULTS.md"
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(dest.read_text(encoding="utf-8"))
    print(f"saved {dest}")


if __name__ == "__main__":
    main()
