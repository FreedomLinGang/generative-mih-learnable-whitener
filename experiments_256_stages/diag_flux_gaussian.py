"""
Single-image diagnosis: why Flux latent->noise is not ~N(0,I).
Saves stats JSON + histogram PNG under outputs/flux_gauss_diag/
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from cli_common import OUT_ROOT, find_face_dir
from flux_latent_rf import FluxLatentRF, _calculate_shift


def stats(name: str, x: np.ndarray) -> dict:
    flat = np.asarray(x, dtype=np.float64).ravel()
    d = {
        "name": name,
        "shape": list(np.asarray(x).shape),
        "mean": float(flat.mean()),
        "std": float(flat.std()),
        "var": float(flat.var()),
        "min": float(flat.min()),
        "max": float(flat.max()),
        "p01": float(np.percentile(flat, 1)),
        "p50": float(np.percentile(flat, 50)),
        "p99": float(np.percentile(flat, 99)),
        "abs_mean": float(np.abs(flat).mean()),
        "frac_abs_gt_3": float(np.mean(np.abs(flat) > 3)),
        "frac_abs_gt_5": float(np.mean(np.abs(flat) > 5)),
    }
    print(
        f"  {name}: mean={d['mean']:.4f} std={d['std']:.4f} "
        f"min={d['min']:.3f} max={d['max']:.3f} |x|>3={d['frac_abs_gt_3']:.3f}",
        flush=True,
    )
    return d


def hist_compare(out: Path, arrays: dict, title: str):
    fig, ax = plt.subplots(figsize=(8, 4))
    xs = np.linspace(-6, 6, 400)
    ax.plot(xs, np.exp(-0.5 * xs**2) / np.sqrt(2 * np.pi), "k--", label="N(0,1) pdf", lw=2)
    for name, arr in arrays.items():
        flat = np.asarray(arr, dtype=np.float64).ravel()
        # clip for display
        flat = flat[np.isfinite(flat)]
        ax.hist(flat, bins=80, density=True, alpha=0.35, label=f"{name} (std={flat.std():.2f})")
    ax.set_xlim(-6, 6)
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.set_xlabel("value")
    ax.set_ylabel("density")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


@torch.no_grad()
def invert_with_traj(rf: FluxLatentRF, lat_nhwc: np.ndarray, steps_log_every: int = 1):
    """Same as latent_to_noise but log ||x|| and std each step."""
    packed, ids, ph, pw = rf._spatial_to_packed(lat_nhwc)
    device = rf.pipe._execution_device
    packed = packed.to(device)
    ids = ids.to(device)
    timesteps, sch_sigmas = rf._setup_schedule(packed, device)
    traj = []
    order = list(reversed(range(len(timesteps))))
    for j, i in enumerate(order):
        x = packed.float().cpu().numpy().ravel()
        traj.append(
            {
                "j": j,
                "i": i,
                "t": float(timesteps[i].detach().cpu().item() if torch.is_tensor(timesteps[i]) else timesteps[i]),
                "sigma_i": float(sch_sigmas[i].detach().cpu().item()),
                "sigma_ip1": float(sch_sigmas[i + 1].detach().cpu().item()),
                "mean": float(x.mean()),
                "std": float(x.std()),
                "rms": float(np.sqrt(np.mean(x**2))),
            }
        )
        if j % 5 == 0 or j + 1 == len(order):
            print(
                f"  traj[{j}/{len(order)}] t={traj[-1]['t']:.1f} "
                f"sigma={traj[-1]['sigma_i']:.4f}->{traj[-1]['sigma_ip1']:.4f} "
                f"mean={traj[-1]['mean']:.3f} std={traj[-1]['std']:.3f}",
                flush=True,
            )
        t = timesteps[i]
        v = rf._velocity(packed, t, ids)
        dt = sch_sigmas[i] - sch_sigmas[i + 1]
        packed = packed - v * dt
    # final
    x = packed.float().cpu().numpy().ravel()
    traj.append(
        {
            "j": len(order),
            "final": True,
            "mean": float(x.mean()),
            "std": float(x.std()),
            "rms": float(np.sqrt(np.mean(x**2))),
        }
    )
    noise = rf._packed_to_spatial(packed, ph, pw)
    return noise, traj


@torch.no_grad()
def forward_scheduler_step(rf: FluxLatentRF, noise_nhwc: np.ndarray):
    """Official-style: use scheduler.step instead of x+=v*dt."""
    packed, ids, ph, pw = rf._spatial_to_packed(noise_nhwc)
    device = rf.pipe._execution_device
    packed = packed.to(device)
    ids = ids.to(device)
    timesteps, _ = rf._setup_schedule(packed, device)
    rf.pipe.scheduler.set_begin_index(0)
    for i, t in enumerate(timesteps):
        if i % 5 == 0 or i + 1 == len(timesteps):
            print(f"  sched forward {i+1}/{len(timesteps)}", flush=True)
        v = rf._velocity(packed, t, ids)
        packed = rf.pipe.scheduler.step(v, t, packed, return_dict=False)[0]
    return rf._packed_to_spatial(packed, ph, pw)


@torch.no_grad()
def invert_scheduler_reverse(rf: FluxLatentRF, lat_nhwc: np.ndarray):
    """
    Naive reverse of scheduler Euler:
      forward: x_{i+1} = x_i + (sigma_{i+1}-sigma_i) * v   (FlowMatch often)
    We probe both our formula and scheduler sigmas.
    """
    packed, ids, ph, pw = rf._spatial_to_packed(lat_nhwc)
    device = rf.pipe._execution_device
    packed = packed.to(device)
    ids = ids.to(device)
    timesteps, sch_sigmas = rf._setup_schedule(packed, device)
    # FlowMatchEulerDiscreteScheduler.step typically:
    #   prev = sample + (sigma_next - sigma) * model_output
    # Forward i: sigma=sigmas[i], sigma_next=sigmas[i+1], so dx = (sig_{i+1}-sig_i)*v
    # Reverse from i=N-1..0: given x at after step i, undo:
    #   x_i = x_{i+1} - (sig_{i+1}-sig_i)*v(x_{i+1}, t_i)   [approx]
    for j, i in enumerate(reversed(range(len(timesteps)))):
        if j % 5 == 0 or j + 1 == len(timesteps):
            print(f"  sched reverse {j+1}/{len(timesteps)}", flush=True)
        t = timesteps[i]
        v = rf._velocity(packed, t, ids)
        # undo: subtract (sigma_{i+1} - sigma_i) * v
        dsigma = sch_sigmas[i + 1] - sch_sigmas[i]  # negative
        packed = packed - v * dsigma  # = packed + v * (sig_i - sig_{i+1})
    return rf._packed_to_spatial(packed, ph, pw)


def main():
    out = OUT_ROOT / "flux_gauss_diag"
    out.mkdir(parents=True, exist_ok=True)
    steps = 20
    imgs = find_face_dir(None)
    p = sorted([*imgs.glob("*.jpg"), *imgs.glob("*.png")])[0]
    im = Image.open(p).convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))
    im = im.resize((256, 256), Image.Resampling.LANCZOS)
    x = np.asarray(im).astype(np.float64) / 255.0
    im.save(out / "input.png")
    print(f"image={p.name} steps={steps}", flush=True)

    rf = FluxLatentRF(steps=steps, guidance_scale=1.0)
    print("encode ...", flush=True)
    lat = rf.encode_images_flux(x)
    all_stats = []
    all_stats.append(stats("clean_latent_flux_space", lat))

    rng = np.random.default_rng(0)
    true_eps = rng.standard_normal(lat.shape).astype(np.float64)
    all_stats.append(stats("true_randn", true_eps))

    print("\n=== A) our latent_to_noise (x -= v*dt) + trajectory ===", flush=True)
    t0 = time.time()
    noise_a, traj = invert_with_traj(rf, lat)
    print(f"  elapsed={time.time()-t0:.1f}s", flush=True)
    all_stats.append(stats("invert_ours", noise_a))
    np.save(out / "noise_ours.npy", noise_a)
    with open(out / "traj_ours.json", "w", encoding="utf-8") as f:
        json.dump(traj, f, indent=2)

    print("\n=== B) roundtrip ours: noise_a -> latent ===", flush=True)
    lat_rt = rf.noise_to_latent(noise_a, tag="rt")
    all_stats.append(stats("latent_after_roundtrip", lat_rt))
    mse = float(np.mean((lat - lat_rt) ** 2))
    print(f"  latent MSE after invert+forward={mse:.6f}", flush=True)

    print("\n=== C) invert with scheduler-consistent reverse (undo dsigma*v) ===", flush=True)
    t0 = time.time()
    noise_c = invert_scheduler_reverse(rf, lat)
    print(f"  elapsed={time.time()-t0:.1f}s", flush=True)
    all_stats.append(stats("invert_sched_reverse", noise_c))
    np.save(out / "noise_sched_reverse.npy", noise_c)

    print("\n=== D) true_randn -> forward (ours Euler) vs scheduler.step ===", flush=True)
    lat_from_randn_euler = rf.noise_to_latent(true_eps, tag="randn_euler")
    all_stats.append(stats("latent_from_randn_euler", lat_from_randn_euler))
    lat_from_randn_sched = forward_scheduler_step(rf, true_eps)
    all_stats.append(stats("latent_from_randn_sched", lat_from_randn_sched))

    # Also: start from clean, only check packed std before any step
    packed0, _, _, _ = rf._spatial_to_packed(lat)
    all_stats.append(stats("clean_packed_tokens", packed0.float().cpu().numpy()))

    hist_compare(
        out / "hist_invert_vs_gauss.png",
        {"true_randn": true_eps, "invert_ours": noise_a, "invert_sched_rev": noise_c},
        "Inverted noise vs N(0,1)",
    )
    hist_compare(
        out / "hist_clean_latent.png",
        {"clean_latent": lat, "true_randn": true_eps},
        "Clean Flux latent vs N(0,1)",
    )

    # trajectory plot
    fig, ax = plt.subplots(figsize=(7, 3.5))
    js = [t["j"] for t in traj if "std" in t]
    stds = [t["std"] for t in traj if "std" in t]
    means = [t["mean"] for t in traj if "mean" in t]
    ax.plot(js, stds, label="std")
    ax.plot(js, means, label="mean")
    ax.axhline(1.0, color="k", ls="--", lw=1, label="std=1")
    ax.axhline(0.0, color="gray", ls=":", lw=1)
    ax.set_xlabel("reverse step")
    ax.set_title("Packed latent stats during latent→noise")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "traj_std_mean.png", dpi=140)
    plt.close(fig)

    summary = {
        "image": str(p),
        "steps": steps,
        "guidance": 1.0,
        "latent_roundtrip_mse": mse,
        "stats": all_stats,
        "diagnosis_hints": [
            "If invert std >> 1: reverse ODE not landing on training prior.",
            "If clean_latent std already !=1: starting point scale issue.",
            "Compare invert_ours vs invert_sched_reverse.",
            "Compare latents from true_randn via Euler vs scheduler.step.",
        ],
    }
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    rf.unload()
    print("\n========== SUMMARY ==========", flush=True)
    for s in all_stats:
        print(f"  {s['name']}: mean={s['mean']:.4f} std={s['std']:.4f}", flush=True)
    print(f"  latent_roundtrip_mse={mse:.6f}", flush=True)
    print(f"outputs: {out}", flush=True)


if __name__ == "__main__":
    main()
