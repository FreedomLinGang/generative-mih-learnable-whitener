#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train learned invertible whitener on frozen JointINN outputs.

Loss: spatial correlation + spectral flatness + std/mean lock + Gaussian NLL
+ light tail penalty. JointINN is frozen.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from multi_cap.model_cfgs import MODELS
from multi_cap.run_eval import load_joint
from multi_cap.train_joint_inn import LatentPackPool
from pack_inn import nhwc_to_nchw
from recovery.learned_whitener import LearnedBlockWhitener
from recovery.midas_gaussianize import MidasGaussConfig, gaussianize_forward
from security_mitigation.losses import multi_lag_corr_loss, spectral_flat_loss, std_lock_loss
from utils import save_json

JOINT_MAP = {"fair_flux": "flux", "fair_sd15": "sd15", "fair_sana": "sana"}


def fair_ckpt(model_key: str) -> Path:
    return ROOT / "fair_tri_rgb" / JOINT_MAP[model_key] / "outputs" / "joint_inn_train" / "checkpoints" / "best.pt"


def gauss_nll(z: torch.Tensor) -> torch.Tensor:
    return 0.5 * (z.pow(2).mean() + np.log(2 * np.pi))


def tail_loss(z: torch.Tensor, thresh: float = 3.0) -> torch.Tensor:
    return (z.abs() - thresh).clamp_min(0.0).pow(2).mean()


@torch.no_grad()
def field_stats(z: torch.Tensor) -> dict:
    return {
        "mean": float(z.mean().item()),
        "std": float(z.std().item()),
        "corr": float(multi_lag_corr_loss(z).item()),
        "spec": float(spectral_flat_loss(z).item()),
        "frac_gt3": float((z.abs() > 3).float().mean().item()),
        "nll": float(gauss_nll(z).item()),
    }


def sample_batch(pool: LatentPackPool, joint, batch: int, device: str) -> torch.Tensor:
    xs = np.stack([pool.sample_pack() for _ in range(batch)], 0)
    x = nhwc_to_nchw(torch.from_numpy(xs).to(device))
    with torch.no_grad():
        z, _ = joint.forward_field(x)
    return z


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="fair_flux")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--packs-per-epoch", type=int, default=256)
    ap.add_argument("--val-packs", type=int, default=64)
    ap.add_argument("--gamma", type=float, default=0.8)
    ap.add_argument("--block-size", type=int, default=256)
    ap.add_argument("--perm-seed", type=int, default=20260723)
    ap.add_argument("--w-corr", type=float, default=1.0)
    ap.add_argument("--w-spec", type=float, default=0.05)
    ap.add_argument("--w-std", type=float, default=1.0)
    ap.add_argument("--w-nll", type=float, default=0.2)
    ap.add_argument("--w-tail", type=float, default=0.5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--joint-ckpt", type=Path, default=None, help="Override default fair JointINN ckpt")
    ap.add_argument("--latent-cache", type=Path, default=None, help="Dir with train_latents.npy / val_latents.npy")
    ap.add_argument("--pack-n", type=int, default=None, help="Images per pack (default: model R)")
    args = ap.parse_args()

    cfg = MODELS[args.model]
    pack_n = int(args.pack_n) if args.pack_n else cfg.r_capacity
    cache = Path(args.latent_cache) if args.latent_cache else (cfg.out_dir / "latent_cache")
    joint_path = Path(args.joint_ckpt) if args.joint_ckpt else fair_ckpt(args.model)
    out = args.out_dir or (
        Path(__file__).resolve().parent / "outputs" / "whitener_train" / args.model
    )
    out = Path(out)
    ckpt_dir = out / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cover_shape = (256, 256, 3)
    train_pool = LatentPackPool(cache / "train_latents.npy", pack_n, cover_shape, seed=args.seed)
    val_npy = cache / "val_latents.npy"
    if not val_npy.exists():
        val_npy = cache / "train_latents.npy"
    val_pool = LatentPackPool(val_npy, pack_n, cover_shape, seed=args.seed + 1)
    print(f"whitener train {args.model} pack_n={pack_n} cache={cache} joint={joint_path} train_lats={len(train_pool.x)}")

    joint = load_joint(joint_path, args.device)
    for p in joint.parameters():
        p.requires_grad_(False)
    joint.eval()

    whitener = LearnedBlockWhitener(
        hw=256, channels=3, block_size=args.block_size, gamma=args.gamma, perm_seed=args.perm_seed
    ).to(args.device)
    opt = torch.optim.AdamW(whitener.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    midas_cfg = MidasGaussConfig(gamma=args.gamma, alpha=1.0, pub_seed=args.perm_seed)
    history = []
    best = float("inf")
    t0 = time.time()
    steps = max(args.packs_per_epoch // args.batch, 1)

    for epoch in range(1, args.epochs + 1):
        whitener.train()
        losses = []
        for _ in range(steps):
            z = sample_batch(train_pool, joint, args.batch, args.device)
            y = whitener(z)
            loss = (
                args.w_corr * multi_lag_corr_loss(y)
                + args.w_spec * spectral_flat_loss(y)
                + args.w_std * std_lock_loss(y)
                + args.w_nll * gauss_nll(y)
                + args.w_tail * tail_loss(y)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(whitener.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.item()))
        sched.step()

        whitener.eval()
        val_pool.rng = np.random.default_rng(args.seed + 1000 + epoch)
        raws, ws, ms = [], [], []
        rt_err = []
        with torch.no_grad():
            left = args.val_packs
            while left > 0:
                bs = min(args.batch, left)
                z = sample_batch(val_pool, joint, bs, args.device)
                y = whitener(z)
                rec = whitener.inverse(y)
                rt_err.append(float((rec - z).abs().max().item()))
                raws.append(field_stats(z))
                ws.append(field_stats(y))
                z_np = z.permute(0, 2, 3, 1).cpu().numpy()
                m_np = np.stack([gaussianize_forward(z_np[i], midas_cfg) for i in range(bs)], 0)
                m = torch.from_numpy(m_np.astype(np.float32)).permute(0, 3, 1, 2).to(z.device)
                ms.append(field_stats(m))
                left -= bs

        def mean_rows(rows: list[dict]) -> dict:
            keys = rows[0].keys()
            return {k: float(np.mean([r[k] for r in rows])) for k in keys}

        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "roundtrip_max_abs": float(np.max(rt_err)),
            "inn": mean_rows(raws),
            "learned": mean_rows(ws),
            "midas": mean_rows(ms),
            "lr": float(opt.param_groups[0]["lr"]),
        }
        history.append(row)
        score = row["learned"]["corr"] + 0.1 * row["learned"]["spec"] + row["learned"]["std"]
        print(
            f"ep{epoch:03d} loss={row['train_loss']:.4f} rt={row['roundtrip_max_abs']:.2e}  "
            f"corr inn/midas/learn={row['inn']['corr']:.3f}/{row['midas']['corr']:.3f}/{row['learned']['corr']:.3f}  "
            f"std learn={row['learned']['std']:.3f}",
            flush=True,
        )
        payload = {
            "epoch": epoch,
            "model": whitener.state_dict(),
            "whitener": {
                "hw": 256,
                "channels": 3,
                "block_size": args.block_size,
                "gamma": args.gamma,
                "perm_seed": args.perm_seed,
            },
            "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            "val": row,
        }
        torch.save(payload, ckpt_dir / "last.pt")
        if score < best:
            best = score
            torch.save(payload, ckpt_dir / "best.pt")
            print("  * best", flush=True)
        save_json({"history": history, "best_score": best, "elapsed_sec": time.time() - t0}, out / "history.json")

    print(f"done best={best:.4f} {(time.time()-t0)/60:.1f} min -> {out}", flush=True)


if __name__ == "__main__":
    main()
