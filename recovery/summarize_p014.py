#!/usr/bin/env python3
"""Merge 8-group learned-Q tables, dual VAE ablation, efficiency, native PSNR."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PILOT = HERE / "outputs" / "midas_pilot"
ROOT = HERE.parent


def _read(p: Path) -> pd.DataFrame | None:
    if not p.exists():
        return None
    return pd.read_csv(p)


def merge_main() -> pd.DataFrame:
    parts = []
    mapping = [
        (PILOT / "learned_g8" / "aggregate_metrics.csv", "learned_Q"),
        (PILOT / "flux_whitener_g8" / "aggregate_metrics.csv", "learned_Q"),
        (PILOT / "sd15_learned_g8" / "aggregate_metrics.csv", "learned_Q"),
        (PILOT / "sana_learned_g8" / "aggregate_metrics.csv", "learned_Q"),
        (PILOT / "sd15_learned_more" / "aggregate_metrics.csv", "learned_Q"),
        (PILOT / "sana_learned_more" / "aggregate_metrics.csv", "learned_Q"),
    ]
    for p, tag in mapping:
        df = _read(p)
        if df is None or df.empty:
            continue
        df = df.copy()
        df["source"] = tag
        df["csv"] = str(p.relative_to(HERE))
        parts.append(df)
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    out = out.drop_duplicates(subset=["dataset", "model"], keep="last")
    out.to_csv(PILOT / "aggregate_main_g8_learned.csv", index=False)
    return out


def variant_w_tables() -> pd.DataFrame:
    rows = []
    for p in list((PILOT / "variants_w").glob("*/aggregate_variants.csv")) + list(
        (PILOT / "dual_w").glob("*/aggregate_variants.csv")
    ):
        df = _read(p)
        if df is None:
            continue
        df = df.copy()
        df["csv"] = str(p.relative_to(HERE))
        rows.append(df)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(PILOT / "aggregate_variants_w.csv", index=False)
    return out


def ablate_w() -> pd.DataFrame:
    rows = []
    for tag in ("gamma05", "block128"):
        p = PILOT / f"ablate_flux_{tag}" / "aggregate_metrics.csv"
        df = _read(p)
        if df is None:
            continue
        df = df.copy()
        df["ablation"] = tag
        rows.append(df)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(PILOT / "aggregate_w_ablate.csv", index=False)
    return out


def dual_vae_md() -> str:
    p = ROOT / "unified_tri_methods" / "paper_exps" / "02_ablation_dual" / "vae_ceiling_ablation.csv"
    best = ROOT / "unified_tri_methods" / "paper_exps" / "02_ablation_dual" / "best_configs.json"
    if not p.exists():
        return "(missing vae_ceiling_ablation.csv)\n"
    df = pd.read_csv(p)
    lines = [
        "VAE-only ceiling (no RF). Deployed defaults: residual scale=0.12, hf σ=1.2.",
        "",
        "| model | scheme | default PSNR | best PSNR | best (scale, σ) |",
        "|---|---|---:|---:|---|",
    ]
    cfg = json.loads(best.read_text(encoding="utf-8"))["best"] if best.exists() else {}
    for mk in ("fair_flux", "fair_sd15", "fair_sana"):
        for sch in ("pixel_residual", "hf_detail"):
            sub = df[(df["model"] == mk) & (df["scheme"] == sch)]
            if sub.empty:
                continue
            if sch == "pixel_residual":
                dflt = sub[sub["scale"] == 0.12]
            else:
                dflt = sub[(sub["scale"] == 0.12) & (sub["sigma"] == 1.2)]
            dps = float(dflt["psnr"].iloc[0]) if len(dflt) else float("nan")
            key = f"{mk}/{sch}"
            b = cfg.get(key, {})
            lines.append(
                f"| {mk} | {sch} | {dps:.2f} | {b.get('psnr', float('nan')):.2f} | "
                f"scale={b.get('scale')}, σ={b.get('sigma')} |"
            )
    return "\n".join(lines) + "\n"


def fmt_row(r) -> str:
    return (
        f"| {r['dataset']} | {r['model']} | {int(r['num_groups'])} | "
        f"{r['float_psnr_mean']:.2f}±{r['float_psnr_std']:.2f} | "
        f"{r['u8_psnr_mean']:.2f}±{r['u8_psnr_std']:.2f} | "
        f"{100*r['x_end_frac_gt1_mean']:.3f}% | {r['vae_psnr_mean']:.2f} |"
    )


def main() -> None:
    PILOT.mkdir(parents=True, exist_ok=True)
    main_df = merge_main()
    var_w = variant_w_tables()
    ab = ablate_w()
    eff_p = PILOT / "efficiency.csv"

    lines = [
        "# P0 items 1/3/4 (skip SOTA 复现)",
        "",
        "不含 HiNet/ISN/DeepMIH 同协议对照。数字仍不进安全主表。",
        "",
        "## 1. 满容量 8 组 + 学习 Q",
        "",
    ]
    if main_df.empty:
        lines.append("尚无合并表（满容量补跑进行中）。")
    else:
        lines += [
            "| dataset | model | n | float | u8 | oob | VAE |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        main_df = main_df.sort_values(["model", "dataset"])
        for _, r in main_df.iterrows():
            lines.append(fmt_row(r))
        n_cells = len(main_df)
        lines.append(f"\n已填单元格 **{n_cells}/15**（3 模型 × 5 数据集）。")

    lines += ["", "## 3. CelebA 上采样 / 双槽 hf + 专用 W", ""]
    if var_w.empty:
        lines.append("变体 W 评测尚未完成。无 W 的 4 组数字仍在 `outputs/variants/aggregate_variants.csv`。")
    else:
        cols = ["dataset", "setting", "method", "float_psnr_mean", "u8_psnr_mean", "oob_pct_mean"]
        extra = [c for c in ("float_native_psnr_mean", "u8_native_psnr_mean") if c in var_w.columns]
        lines.append("| " + " | ".join(cols + extra) + " |")
        lines.append("|" + "|".join(["---"] * (len(cols) + len(extra))) + "|")
        for _, r in var_w.iterrows():
            cells = [str(r.get(c, "")) for c in cols]
            for c in extra:
                v = r.get(c)
                cells.append(f"{v:.2f}" if pd.notna(v) else "")
            lines.append("| " + " | ".join(cells) + " |")

    lines += ["", "## 4a. 学习 Q 超参（FLUX CelebA）", ""]
    if ab.empty:
        lines.append("γ=0.5 / block=128 评测尚未完成。默认是 γ=0.8、block=256（learned_g8）。")
    else:
        lines += [
            "| ablation | n | float | u8 | oob |",
            "|---|---:|---:|---:|---:|",
        ]
        for _, r in ab.iterrows():
            lines.append(
                f"| {r['ablation']} | {int(r['num_groups'])} | "
                f"{r['float_psnr_mean']:.2f} | {r['u8_psnr_mean']:.2f} | "
                f"{100*r['x_end_frac_gt1_mean']:.3f}% |"
            )
        lg = _read(PILOT / "learned_g8" / "aggregate_metrics.csv")
        if lg is not None and not lg.empty:
            r = lg.iloc[0]
            lines.append(
                f"| default γ=0.8 block=256 | {int(r['num_groups'])} | "
                f"{r['float_psnr_mean']:.2f} | {r['u8_psnr_mean']:.2f} | "
                f"{100*r['x_end_frac_gt1_mean']:.3f}% |"
            )

    lines += ["", "## 4b. 双槽 VAE 天花板消融（已有，无 RF）", "", dual_vae_md()]
    lines += ["## 4c. 效率", ""]
    if eff_p.exists():
        ed = pd.read_csv(eff_p)
        lines += [
            "| tag | n | NFE gen | gen sec | float NFE | eval sec (gen+3inv) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for _, r in ed.iterrows():
            lines.append(
                f"| {r['tag']} | {int(r['n'])} | {r.get('nfe_generate','')} | "
                f"{r.get('generate_sec','')} | {r.get('float_nfe','')} | "
                f"{r.get('eval_sec_gen_plus_3inv','')} |"
            )
    else:
        lines.append("先跑 `collect_efficiency.py`。")

    (PILOT / "P014.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote", PILOT / "P014.md")


if __name__ == "__main__":
    main()
