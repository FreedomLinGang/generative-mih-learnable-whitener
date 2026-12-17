"""Load pretrained CelebA-HQ pixel Rectified Flow (official Liu et al.)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch


def _default_rf_root() -> Path:
    # Prefer env override, then common sibling layouts under <REPO_ROOT>.
    env = os.environ.get("RF_IMAGEGENERATION_ROOT")
    if env:
        p = Path(env)
        if p.is_dir():
            return p
    here = Path(__file__).resolve()
    for cand in (
        here.parents[2] / "img_ge" / "RectifiedFlow-main" / "ImageGeneration",
        here.parents[1] / "RectifiedFlow-main" / "ImageGeneration",
    ):
        if cand.is_dir():
            return cand
    codes = Path(os.environ.get("REPO_ROOT", "<REPO_ROOT>"))
    if codes.is_dir():
        for p in codes.iterdir():
            q = p / "img_ge" / "RectifiedFlow-main" / "ImageGeneration"
            if q.is_dir():
                return q
    raise FileNotFoundError(
        "RectifiedFlow ImageGeneration not found; set RF_IMAGEGENERATION_ROOT"
    )


def _default_ckpt() -> Path:
    codes = Path("<REPO_ROOT>")
    for p in codes.iterdir():
        q = (
            p
            / "RFlow_weights"
            / "RFlow"
            / "RectifiedFlow-main"
            / "ImageGeneration"
            / "weights"
            / "CelebA HQ.pth"
        )
        if q.is_file():
            return q
    for p in codes.iterdir():
        wdir = p / "RFlow_weights" / "RFlow" / "RectifiedFlow-main" / "ImageGeneration" / "weights"
        if wdir.is_dir():
            for f in wdir.iterdir():
                if "CelebA" in f.name and f.suffix == ".pth":
                    return f
    raise FileNotFoundError("CelebA HQ.pth not found")


class PretrainedCelebaHQRF:
    """
    Pixel RF f2 wrapper:
      generate(z HWC N(0,I)) -> y [0,1] HWC
      invert(y) -> z HWC
    Uses official NCSN++ velocity + Euler ODE (configurable steps).
    """

    def __init__(
        self,
        ckpt: Optional[str] = None,
        rf_root: Optional[str] = None,
        device: Optional[str] = None,
        steps: int = 50,
        use_ema: bool = True,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.steps = int(steps)
        self.rf_root = Path(rf_root) if rf_root else _default_rf_root()
        self.ckpt = Path(ckpt) if ckpt else _default_ckpt()
        self.model_id = f"RectifiedFlow-CelebAHQ@{self.ckpt.name}"

        if str(self.rf_root) not in sys.path:
            sys.path.insert(0, str(self.rf_root))

        print(f"Loading pretrained RF from {self.ckpt}")
        orig_cwd = Path.cwd()
        os.chdir(self.rf_root)

        from configs.rectified_flow import celeba_hq_pytorch_rf_gaussian as cfg_mod
        from models import ncsnpp  # noqa: F401
        from models import utils as mutils
        from models.ema import ExponentialMovingAverage
        import losses

        self.cfg = cfg_mod.get_config()
        self.cfg.device = self.device
        self.cfg.sampling.sample_N = self.steps
        self.cfg.sampling.use_ode_sampler = "euler"
        self.cfg.sampling.sigma_variance = 0.0

        self.model = mutils.create_model(self.cfg)
        ema = ExponentialMovingAverage(self.model.parameters(), decay=self.cfg.model.ema_rate)
        opt = losses.get_optimizer(self.cfg, self.model.parameters())
        _ = dict(optimizer=opt, model=self.model, ema=ema, step=0)

        loaded = torch.load(str(self.ckpt), map_location=self.device, weights_only=False)
        if "model" in loaded:
            self.model.load_state_dict(loaded["model"], strict=False)
            if use_ema and "ema" in loaded:
                ema.load_state_dict(loaded["ema"])
                ema.copy_to(self.model.parameters())
            print(f"  loaded state step={loaded.get('step', '?')}")
        else:
            self.model.load_state_dict(loaded, strict=False)
            print("  loaded raw state_dict")

        self.model.eval()
        self._mutils = mutils
        self.inverse_scaler = lambda x: (x + 1.0) / 2.0
        self.scaler = lambda x: x * 2.0 - 1.0
        os.chdir(orig_cwd)

    def _model_fn(self, x: torch.Tensor, t_01: torch.Tensor) -> torch.Tensor:
        return self._mutils.get_model_fn(self.model, train=False)(x, t_01 * 999)

    def _times(self) -> list[float]:
        # Match official euler_sampler: t_i = i/N*(T-eps)+eps, T=1
        eps = 1e-3
        return [i / self.steps * (1.0 - eps) + eps for i in range(self.steps)]

    @torch.no_grad()
    def generate(self, z: np.ndarray) -> np.ndarray:
        if z.ndim == 3:
            z = z[None]
        x = (
            torch.from_numpy(z.astype(np.float32))
            .permute(0, 3, 1, 2)
            .contiguous()
            .to(self.device)
        )
        dt = 1.0 / self.steps
        for num_t in self._times():
            t = torch.ones(x.shape[0], device=self.device) * num_t
            pred = self._model_fn(x, t)
            x = x + pred * dt
        y = self.inverse_scaler(x).clamp(0, 1)
        return y.permute(0, 2, 3, 1).cpu().numpy().astype(np.float64)[0]

    @torch.no_grad()
    def invert(self, y01: np.ndarray) -> np.ndarray:
        """Exact reverse Euler of generate (same t grid, opposite dt)."""
        x = torch.from_numpy(np.asarray(y01, dtype=np.float32))
        if x.ndim == 3:
            x = x.unsqueeze(0)
        x = self.scaler(x.permute(0, 3, 1, 2).contiguous()).to(self.device)
        dt = 1.0 / self.steps
        for num_t in reversed(self._times()):
            t = torch.ones(x.shape[0], device=self.device) * num_t
            pred = self._model_fn(x, t)
            x = x - pred * dt
        return x.permute(0, 2, 3, 1).cpu().numpy().astype(np.float64)[0]
