# Generative Multi-Image Hiding with Learnable Invertible Whitening

Reference code for a coverless multi-image hiding pipeline:

- Frozen foundation VAEs (FLUX / SD1.5 / Sana) encode secret images
- Latents are packed into a fixed-size field
- A learnable invertible whitener (LIW) aligns the field with a rectified-flow prior
- A separate AFHQ-Cat rectified flow synthesizes the stego image

This repository includes training/evaluation entry points, related scheme prototypes, and released LIW checkpoints.

## Layout

```
.
  packing.py / utils.py          # shared helpers
  recovery/                      # LIW + recovery / variant / security eval
    learned_whitener.py
    train_whitener.py
    midas_gaussianize.py
    eval_recovery.py
    eval_variants.py
    datasets.py
    checkpoints/whitener_train/  # LIW best.pt (13 runs)
  experiments_256_stages/        # packing / RF-related experiments
  multi_image_stego_schemes/     # lightweight scheme prototypes
  requirements.txt
  MISSING_DEPENDENCIES.md
```

## Setup

```bash
pip install -r requirements.txt
```

End-to-end hide/recover also needs frozen VAEs, Joint INN weights, and the AFHQ-Cat rectified-flow assets. See `MISSING_DEPENDENCIES.md`.

## Quick start (LIW)

```bash
python recovery/train_whitener.py --help
```

Included LIW checkpoints:

- `recovery/checkpoints/whitener_train/fair_flux/checkpoints/best.pt`
- `recovery/checkpoints/whitener_train/fair_sd15/checkpoints/best.pt`
- `recovery/checkpoints/whitener_train/fair_sana/checkpoints/best.pt`
- plus dual-slot / upsampling / sensitivity runs under the same tree

## Evaluation (when external weights are available)

```bash
python recovery/eval_recovery.py \
  --datasets CelebA-HQ --models fair_flux --num-groups 8 \
  --whitener-ckpt recovery/checkpoints/whitener_train/fair_flux/checkpoints/best.pt
```

```bash
python recovery/eval_variants.py --help
python -m multi_image_stego_schemes.run_all
```

## Data

Point dataset roots to your local copies (CelebA-HQ, COCO, DIV2K, VOC, AFHQ-Cat, etc.). Absolute machine paths in older notes should be treated as placeholders.

## License

Code in this repository is released for research use. Third-party model weights (FLUX / SD / Sana / rectified flow) remain under their original licenses.
