# Recovery pipeline

Train / evaluate the learnable invertible whitener and run multi-dataset recovery comparisons for FLUX / SD1.5 / Sana with an AFHQ-Cat rectified-flow stego generator.

## Datasets

Configure local paths for:

| name | typical layout |
|---|---|
| CelebA-HQ | `<DATA_ROOT>/CelebA-HQ-img` |
| COCO | `<DATA_ROOT>/coco_rgb/train` |
| DIV2K | `<DATA_ROOT>/DIV2K_data/{train,valid}_HR` |
| VOC2012 | `<DATA_ROOT>/VOC2012` |
| VOC2007 | `<DATA_ROOT>/VOC2007/VOC2007_test` |

## Outputs

`outputs/<dataset>/<model>/group_XX/`

- `stego_float.png` / `stego_u8.png` / `stego_u16.png`
- `secrets/`, `recon_u8/`, `recon_u16/`, `compare_*.png`
- `metrics.json`

Tables:

- `outputs/per_group_metrics.csv`
- `outputs/aggregate_metrics.csv`

## Examples

```bash
python recovery/run_all.py
python recovery/eval_recovery.py --datasets COCO --models fair_flux --num-groups 4
```

Random orthogonal mixing after the Joint INN:

```bash
python recovery/diag_inn_gaussian.py --models fair_flux --midas-gamma 0.8 --midas-alpha 1.0
python recovery/eval_recovery.py --datasets CelebA-HQ --models fair_flux --num-groups 8 --midas-gamma 0.8 --midas-alpha 1.0
```

Variants (upscale / dual-slot):

```bash
python recovery/run_variants.py
python recovery/eval_variants.py --skip-upscale
python recovery/eval_variants.py --skip-dual --upscale-settings flux_512_n3 sd15_1024_n3
```

Notes:

- FLUX has no 1024 setting (single-image latent exceeds pack capacity)
- Upscale metrics are computed at 256 resolution against the original secret
