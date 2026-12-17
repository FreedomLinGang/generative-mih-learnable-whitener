# experiments_256_stages

仅 **256×256** 的三阶段多图像隐写实验（优先秘密恢复质量）。

## 配置

| 项 | 选择 |
|----|------|
| 分辨率 | **256 only** |
| 主 VAE | **FLUX.1-dev VAE**（16ch）→ \(N=12\) |
| 容量对照 | SD1.5 `sd-vae-ft-mse`（4ch）→ \(N=48\)（仅 Stage A） |
| 数据 | `<DATA_ROOT>/imgs/face_1024×1024`（center-crop/resize→256） |
| f₁ | 精确分块正交 |
| f₂ Stage A | 精确 sigmoid 仿射（误差上界） |
| f₂ Stage B/C | `google/ddpm-ema-celebahq-256`：**DDIM** vs **RF-Euler 代理** |

## 运行

```bash
D:\Anaconda3\envs\torchgpu\python.exe run_all_stages.py --imgs "<REPO_ROOT>" --steps 50
```

分阶段：`run_stage_a.py` / `run_stage_b.py` / `run_stage_c.py`

## 实测摘要（face_1024→256）

### Stage A（精确 f₁/f₂）

| VAE | N | 秘密 PSNR (float) | vs VAE-only |
|-----|---|-------------------|-------------|
| FLUX | 12 | **34.43** | 99.0（flow 无损） |
| SD1.5 ft-mse | 48 | 29.40 | 99.0 |

### Stage B（近似像素反演，FLUX N=12）

| f₂ | z 往返 MSE | 秘密 PSNR float | uint8 |
|----|------------|-----------------|-------|
| DDIM@50 | 1.16 | 10.91 | 10.03 |
| **RF-proxy@50** | **0.0027** | **32.57** | **32.46** |

### Stage C（端到端，自动选 B 最优）

- 选用 **rf_proxy**
- 秘密 PSNR float **32.57** / uint8 **32.46**（相对 VAE-only 34.43，损失约 1.9 dB）

## 目录

```
experiments_256_stages/
  pipeline.py packing.py exact_flows.py pixel_invert.py vae_wrapper.py
  run_stage_a.py run_stage_b.py run_stage_c.py run_all_stages.py
  outputs/stage_a|b|c/
```

## f₁ = 指向高斯的 RF（新实验）

```bash
D:\Anaconda3\envs\torchgpu\python.exe run_f1_rf_gauss.py --imgs "<face_1024>" --train-steps 1500
```

输出：`outputs/f1_rf_gauss/`（stego、对比图、`metrics.json`、`f1_rf.pt`）
