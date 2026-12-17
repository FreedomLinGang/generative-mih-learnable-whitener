# 多图像隐写方案对照（可运行原型）

本目录实现三套方案的端到端流程（NumPy 原型，不依赖 SD 权重下载）：

| 方案 | 目录 | 核心思想 |
|------|------|----------|
| **A** | `scheme_a_noise_payload/` | 秘密 latent 量化打包 → 可逆映射为高斯噪声 \(z\) → 生成封面 |
| **B** | `scheme_b_midas_inn/` | MIDAS 风格：封面 latent \(A\) + 秘密 \(B\) → INN → \(C\approx A\) |
| **C** | `scheme_c_dual_flow/` | \(N=48\) 满维 mosaic pack → \(f_1\) 高斯化 → \(f_2\) 像素可逆生成 |

> 真实 SD/FLUX VAE 与扩散可替换 `common` 中的 mock 接口；当前用可逆 mock，保证数值可验证。

## 快速运行

```bash
cd multi_image_stego_schemes
python run_all.py
```

单独运行：

```bash
python -m scheme_a_noise_payload.run_demo
python -m scheme_b_midas_inn.run_demo
python -m scheme_c_dual_flow.run_demo

# 方案 C + 真实 SD VAE（需 GPU 环境，如 torchgpu）
python run_scheme_c_real_vae.py --size 128 --mode crop
```

## 输出

结果写入 `outputs/`：指标 JSON、封面/重建可视化（PNG）。
