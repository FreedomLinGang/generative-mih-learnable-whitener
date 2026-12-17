# -*- coding: utf-8 -*-
import types
import torch

def _stub(name: str):
    m = types.ModuleType(name)

    def _noop(*a, **k):
        return None

    def _false(*a, **k):
        return False

    def _zero(*a, **k):
        return 0

    m.empty_cache = _noop
    m.is_available = _false
    m.device_count = _zero
    m.manual_seed = _noop
    m.manual_seed_all = _noop
    m.current_device = _zero
    m.set_device = _noop
    m.synchronize = _noop
    setattr(torch, name, m)

for name in ("xpu", "mps"):
    if not hasattr(torch, name) or not hasattr(getattr(torch, name), "manual_seed"):
        _stub(name)

from diffusers import AutoencoderKL

vae_path = (
    r"C:/Users/<ANON>\.cache\huggingface\hub\models--black-forest-labs--FLUX.1-dev"
    r"\snapshots\3de623fc3c33e44ffbe2bad470d0f45bccf2eb21\vae"
)
vae = AutoencoderKL.from_pretrained(vae_path, torch_dtype=torch.float32)
print(
    "vae ok",
    vae.config.latent_channels,
    getattr(vae.config, "scaling_factor", None),
)
