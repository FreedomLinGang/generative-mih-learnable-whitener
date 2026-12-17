#!/usr/bin/env python3
"""Harvest NFE / wall-time from existing metrics.json files."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs" / "midas_pilot"
ROOTS = [
    HERE / "outputs" / "variants",
    HERE / "outputs" / "midas_pilot",
    HERE / "outputs",
]


def rows_from(root: Path) -> list[dict]:
    out = []
    seen = set()
    for p in root.rglob("metrics.json"):
        key = str(p.resolve()).lower()
        if key in seen:
            continue
        seen.add(key)
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "nfe_generate" not in d and "float" not in d:
            continue
        rel = str(p.relative_to(root.parent if root.name == "midas_pilot" else HERE))
        rec = {
            "path": rel,
            "nfe_generate": d.get("nfe_generate"),
            "generate_sec": d.get("generate_sec"),
            "oob": d.get("x_end_frac_gt1", d.get("oob_pct")),
        }
        for bit in ("float", "u8", "u16"):
            if isinstance(d.get(bit), dict):
                rec[f"{bit}_nfe"] = d[bit].get("nfe_invert")
                rec[f"{bit}_sec"] = d[bit].get("invert_sec")
                rec[f"{bit}_psnr"] = d[bit].get("psnr")
        out.append(rec)
    return out


def summarize(rows: list[dict], key_substr: str) -> dict | None:
    sub = [r for r in rows if key_substr.replace("\\", "/") in r["path"].replace("\\", "/")]
    if not sub:
        return None

    def mean(k):
        xs = [r[k] for r in sub if r.get(k) is not None]
        return float(np.mean(xs)) if xs else None

    return {
        "tag": key_substr,
        "n": len(sub),
        "nfe_generate": mean("nfe_generate"),
        "generate_sec": mean("generate_sec"),
        "float_nfe": mean("float_nfe"),
        "float_sec": mean("float_sec"),
        "u8_nfe": mean("u8_nfe"),
        "u8_sec": mean("u8_sec"),
        "roundtrip_sec": (
            None
            if mean("generate_sec") is None or mean("float_sec") is None
            else mean("generate_sec") + mean("float_sec") + (mean("u8_sec") or 0) + (mean("u16_sec") if False else 0)
        ),
    }


def main() -> None:
    rows = []
    for r in ROOTS:
        if r.exists():
            rows.extend(rows_from(r))
    OUT.mkdir(parents=True, exist_ok=True)
    tags = [
        "CelebA-HQ/fair_flux",
        "CelebA-HQ/fair_sd15",
        "CelebA-HQ/fair_sana",
        "learned_g8/CelebA-HQ/fair_flux",
        "sd15_learned_g8/CelebA-HQ",
        "sana_learned_g8/CelebA-HQ",
        "flux_512_n3",
        "sd15_1024_n3",
        "sana_1024_n6",
        "flux_dual6_hf_detail",
        "sd15_dual24_hf_detail",
        "sana_dual48_hf_detail",
    ]
    aggs = [s for t in tags if (s := summarize(rows, t))]
    # also add u16_sec into a cleaner roundtrip: gen + 3 inverts
    for a, t in zip(aggs, [x["tag"] for x in aggs]):
        sub = [r for r in rows if t.replace("\\", "/") in r["path"].replace("\\", "/")]
        gens = [r["generate_sec"] for r in sub if r.get("generate_sec") is not None]
        inv = []
        for r in sub:
            if r.get("float_sec") and r.get("u8_sec") and r.get("u16_sec"):
                inv.append(r["float_sec"] + r["u8_sec"] + r["u16_sec"])
            elif r.get("float_sec"):
                inv.append(3 * r["float_sec"])
        a["eval_sec_gen_plus_3inv"] = (
            float(np.mean(gens) + np.mean(inv)) if gens and inv else None
        )

    p = OUT / "efficiency.csv"
    if aggs:
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(aggs[0].keys()))
            w.writeheader()
            w.writerows(aggs)
    print(f"wrote {p}  n_raw={len(rows)} n_agg={len(aggs)}")
    for a in aggs:
        print(
            f"  {a['tag']:40s} n={a['n']:3d}  NFE_gen={a['nfe_generate']}  "
            f"gen={a['generate_sec']}  eval~={a.get('eval_sec_gen_plus_3inv')}"
        )


if __name__ == "__main__":
    main()
