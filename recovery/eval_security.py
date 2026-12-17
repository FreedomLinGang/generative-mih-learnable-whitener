"""Security: FID + patch TinyStega AUC vs previous AFHQ-Cat cover protocol.

Threat model:
  distinguish clean AFHQ-Cat RF covers from u8 stego cats.
  Not natural-cover undetectability.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

OLD_SEC = ROOT / "reference_security" / "outputs" / "security"
PILOT = HERE / "outputs" / "midas_pilot"
OUT = PILOT / "security"


def roc_auc_score(y_true, y_score) -> float:
    y_true = np.asarray(y_true).astype(np.int32)
    y_score = np.asarray(y_score).astype(np.float64)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    correct = 0.0
    for p in pos:
        correct += float(np.sum(neg < p) + 0.5 * np.sum(neg == p))
    return float(correct / (len(pos) * len(neg)))


def _frechet(mu1, sigma1, mu2, sigma2) -> float:
    from scipy import linalg

    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean))


@torch.no_grad()
def _inception_stats(paths: list[Path], device: str, batch: int = 16):
    from torchvision import models, transforms

    weights = models.Inception_V3_Weights.IMAGENET1K_V1
    model = models.inception_v3(weights=weights, transform_input=False)
    model.fc = nn.Identity()
    model.eval().to(device)
    tfm = transforms.Compose(
        [
            transforms.Resize((299, 299)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    feats = []
    for i in range(0, len(paths), batch):
        chunk = paths[i : i + batch]
        xs = torch.stack([tfm(Image.open(p).convert("RGB")) for p in chunk], 0).to(device)
        f = model(xs)
        if isinstance(f, tuple):
            f = f[0]
        feats.append(f.float().cpu().numpy())
    arr = np.concatenate(feats, 0)
    mu = arr.mean(axis=0)
    sigma = np.cov(arr, rowvar=False)
    return mu, sigma


def fid_score(cover_paths: list[Path], stego_paths: list[Path], device: str, batch: int = 16) -> dict:
    n = min(len(cover_paths), len(stego_paths))
    cover_paths, stego_paths = cover_paths[:n], stego_paths[:n]
    try:
        from pytorch_fid.fid_score import calculate_fid_given_paths

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            cdir, sdir = td / "c", td / "s"
            cdir.mkdir()
            sdir.mkdir()
            for i in range(n):
                shutil.copy2(cover_paths[i], cdir / f"{i:04d}.png")
                shutil.copy2(stego_paths[i], sdir / f"{i:04d}.png")
            val = calculate_fid_given_paths(
                [str(cdir), str(sdir)],
                batch_size=batch,
                device=device,
                dims=2048,
                num_workers=0,
            )
        return {"fid": float(val), "backend": "pytorch_fid", "n": n}
    except Exception as e:
        print(f"[warn] pytorch_fid failed ({type(e).__name__}: {e}); fallback torchvision FID")
        mu1, s1 = _inception_stats(cover_paths, device, batch)
        mu2, s2 = _inception_stats(stego_paths, device, batch)
        return {"fid": _frechet(mu1, s1, mu2, s2), "backend": "torchvision_inception_v3", "n": n}


class PatchDS(Dataset):
    def __init__(self, cover_paths, stego_paths, patch=64, n_patch=32, seed=0):
        self.items = []
        rng = np.random.default_rng(seed)
        for p, y in [(c, 0) for c in cover_paths] + [(s, 1) for s in stego_paths]:
            img = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
            h, w, _ = img.shape
            for _ in range(n_patch):
                y0 = int(rng.integers(0, h - patch + 1))
                x0 = int(rng.integers(0, w - patch + 1))
                self.items.append((img[y0 : y0 + patch, x0 : x0 + patch], y))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        x, y = self.items[i]
        t = torch.from_numpy(x).permute(2, 0, 1)
        return t, torch.tensor(y, dtype=torch.float32)


class TinyStega(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(128, 1)

    def forward(self, x):
        h = self.net(x).flatten(1)
        return self.fc(h).squeeze(1)


def train_steganalysis(cover_paths, stego_paths, device, epochs=15):
    rng = np.random.default_rng(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    c_idx = rng.permutation(len(cover_paths))
    s_idx = rng.permutation(len(stego_paths))
    c_tr = int(0.7 * len(cover_paths))
    s_tr = int(0.7 * len(stego_paths))
    tr = PatchDS(
        [cover_paths[i] for i in c_idx[:c_tr]],
        [stego_paths[i] for i in s_idx[:s_tr]],
        n_patch=40,
        seed=0,
    )
    te = PatchDS(
        [cover_paths[i] for i in c_idx[c_tr:]],
        [stego_paths[i] for i in s_idx[s_tr:]],
        n_patch=40,
        seed=1,
    )
    tr_loader = DataLoader(tr, batch_size=64, shuffle=True)
    te_loader = DataLoader(te, batch_size=64, shuffle=False)
    model = TinyStega().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    auc = float("nan")
    for ep in range(1, epochs + 1):
        model.train()
        losses = []
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            logit = model(x)
            loss = F.binary_cross_entropy_with_logits(logit, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        model.eval()
        probs, ys = [], []
        with torch.no_grad():
            for x, y in te_loader:
                p = torch.sigmoid(model(x.to(device))).cpu().numpy()
                probs.append(p)
                ys.append(y.numpy())
        probs = np.concatenate(probs)
        ys = np.concatenate(ys)
        auc = float(roc_auc_score(ys, probs)) if len(np.unique(ys)) > 1 else float("nan")
        print(f"  stega ep{ep:02d} loss={np.mean(losses):.4f} test_AUC={auc:.4f}")
    return {"test_auc": auc, "n_train_patches": len(tr), "n_test_patches": len(te)}


def pixel_stats(paths: list[Path]) -> dict:
    xs = [np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0 for p in paths]
    arr = np.stack(xs, 0)
    return {"mean": float(arr.mean()), "std": float(arr.std()), "n": len(paths)}


def rglob_stego(tag: str) -> list[Path]:
    d = PILOT / tag
    return sorted(d.rglob("stego_u8.png"))


def build_arms() -> dict[str, list[Path]]:
    old = sorted((OLD_SEC / "stegos").glob("*.png"))
    old_joint = [p for p in old if "_joint" in p.name]
    inn = rglob_stego("baseline_g8") + rglob_stego("sd15_baseline_g8") + rglob_stego("sana_baseline_g8")
    midas = rglob_stego("midas_g8") + rglob_stego("sd15_midas_g8") + rglob_stego("sana_midas_g8")
    learned24 = rglob_stego("learned_g8") + rglob_stego("sd15_learned_g8") + rglob_stego("sana_learned_g8")
    whitener = rglob_stego("flux_whitener_g8")
    # n=48: 3-VAE CelebA (24) + FLUX COCO/DIV2K/VOC2007 (24)
    extra = [p for p in whitener if any(ds in str(p) for ds in ("COCO", "DIV2K", "VOC2007"))]
    learned48 = learned24 + extra
    return {
        "old_mixed_n48": old,
        "old_joint_n24": old_joint,
        "inn_n24": inn,
        "midas_n24": midas,
        "learned_n24": learned24,
        "learned_n48": learned48,
    }


def eval_arm(name: str, covers: list[Path], stegos: list[Path], device: str, epochs: int) -> dict:
    n = min(len(covers), len(stegos))
    covers, stegos = covers[:n], stegos[:n]
    print(f"\n===== {name}  n={n} =====")
    for i, p in enumerate(stegos[:3]):
        print(f"  stego[{i}] {p}")
    print("  FID ...")
    fid_info = fid_score(covers, stegos, device)
    print(f"  FID={fid_info['fid']:.3f} [{fid_info['backend']}]")
    print("  TinyStega ...")
    stega = train_steganalysis(covers, stegos, device, epochs=epochs)
    print(f"  AUC={stega['test_auc']:.4f}")
    return {
        "name": name,
        "n_cover": n,
        "n_stego": n,
        "fid": fid_info["fid"],
        "fid_backend": fid_info["backend"],
        "steganalysis": stega,
        "cover_stats": pixel_stats(covers),
        "stego_stats": pixel_stats(stegos),
        "stego_files": [str(p) for p in stegos],
    }


def _auc_gap(auc: float) -> float:
    return abs(float(auc) - 0.5)


def write_md(results: dict, published: dict) -> str:
    def row(k: str) -> str:
        r = results[k]
        auc = r["steganalysis"]["test_auc"]
        return (
            f"| {k} | {r['n_stego']} | {r['fid']:.3f} | {auc:.4f} | {_auc_gap(auc):.3f} | "
            f"{r['stego_stats']['mean']:.4f} | {r['stego_stats']['std']:.4f} |"
        )

    order = [
        "old_mixed_n48",
        "learned_n48",
        "old_joint_n24",
        "inn_n24",
        "midas_n24",
        "learned_n24",
    ]
    table = "\n".join(row(k) for k in order if k in results)
    pub_fid = published.get("fid")
    pub_auc = published.get("steganalysis", {}).get("test_auc")
    return f"""# 安全性检测：学习白化 vs 以前

威胁模型：**干净 AFHQ-Cat 整流流封面 vs u8 载密猫脸**。
不是自然图不可检测。`|AUC−0.5|` 才是检测强度。

## 参考基线

- n=48，FID = {pub_fid:.3f}，TinyStega AUC = {pub_auc:.4f}

## 本次重算

| arm | n | FID | AUC | \|AUC−0.5\| | stego mean | stego std |
|---|---:|---:|---:|---:|---:|---:|
{table}

- n=48：`old_mixed_n48` 复用当年载密；`learned_n48` = CelebA 三模型学习 Q 24 张 + FLUX 白化 COCO/DIV2K/VOC2007 24 张。
- n=24：仅 joint、三模型 CelebA-HQ 各 8 组。`inn_n24` 无白化，越界伪影会抬高 FID/AUC。
- 更白 ≠ 抗隐写分析。AUC&lt;0.5 只是弱检测器方向反了。
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--arms", type=str, default="all", help="comma list or all")
    args = ap.parse_args()

    covers = sorted((OLD_SEC / "covers").glob("*.png"))
    if len(covers) < 48:
        raise SystemExit(f"need 48 reused covers, found {len(covers)} in {OLD_SEC / 'covers'}")
    print(f"reuse {len(covers)} covers from {OLD_SEC / 'covers'}")

    arms = build_arms()
    for k, v in arms.items():
        print(f"arm {k}: {len(v)} stegos")
        if not v:
            raise SystemExit(f"empty arm {k}")

    want = list(arms.keys()) if args.arms == "all" else [s.strip() for s in args.arms.split(",")]
    results = {}
    for name in want:
        results[name] = eval_arm(name, covers, arms[name], args.device, args.epochs)

    published = json.loads((OLD_SEC / "summary.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "stego_u8 vs reused AFHQ-Cat RF covers from reference_security",
        "published_previous": published,
        "results": results,
        "note": "AUC~0.5 hard to detect; lower FID closer to RF covers. Not a natural-cover claim.",
    }
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md = write_md(results, published)
    (OUT / "SECURITY.md").write_text(md, encoding="utf-8")
    (PILOT / "SECURITY.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"saved -> {OUT / 'summary.json'}")
    print(f"saved -> {PILOT / 'SECURITY.md'}")


if __name__ == "__main__":
    main()
