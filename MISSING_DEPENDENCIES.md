# Missing dependencies for full end-to-end runs

The components below are required for full hide/recover evaluation but are **not** bundled here. They are frozen third-party models or separately trained artifacts referenced by `recovery/eval_recovery.py`.

- `multi_cap/` helpers (`UnifiedVAE`, `load_joint`, `joint_forward` / `joint_inverse`, `model_cfgs`)
- AFHQ-Cat rectified-flow registry / integrator utilities
- Joint INN definition and helpers (`latent_inn` / `pack_inn`, encode/decode utilities)
- Frozen Joint INN checkpoints (e.g. `fair_tri_rgb/*/joint_inn_train/checkpoints/best.pt`)
- AFHQ-Cat rectified-flow `.pth` and its ImageGeneration code
- Hugging Face VAE caches for FLUX / SD1.5 / Sana

## What this repository still enables

- Inspect and re-train the learnable invertible whitener (`learned_whitener.py`, `train_whitener.py`)
- Inspect MIDAS-style random orthogonal mixing (`midas_gaussianize.py`)
- Inspect evaluation entry points and CLI flags
- Load released LIW checkpoints under `recovery/checkpoints/whitener_train/*/checkpoints/best.pt`
- Related packing / VAE prototypes under `experiments_256_stages/` and `multi_image_stego_schemes/`
