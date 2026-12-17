# 方案 C：满容量 Pack + 双可逆流（像素封面）

## 流程

```
嵌入：
  秘密图 ×N (=48)
    → VAE Enc → ℓ_i (h×w×4)
    → mosaic pack → P (H×W×3)     # 维数精确相等
    → f₁（分块正交 + 置换）→ z    # 高斯化 / 白化（精确可逆 mock）
    → f₂（像素仿射 + sigmoid）→ y  # 像素空间「生成」（精确可逆 mock）

提取：
  y → f₂⁻¹ → z → f₁⁻¹ → P → unpack → ℓ̂_i → VAE Dec → 秘密图
```

## 与方案 A/B 的关系

| | A | B | **C** |
|--|--|--|--|
| 容量 | N latent 投影到 1×D（有损） | N 拼进残差/INN | **N=48 满维 pack** |
| 封面 | latent 仿射 + VAE Dec | mosaic / INN | **像素空间 f₂，无第二轮 VAE** |
| 可逆性 | mock 精确 | residual / INN | **f₁∘f₂ 精确（float）** |

## 维数公式

\[
N = \frac{H\cdot W\cdot 3}{(H/f)\cdot(W/f)\cdot C_{\mathrm{lat}}}
= \frac{f^{2}\cdot 3}{C_{\mathrm{lat}}}
\]

SD1.5 / XL 几何（\(f=8, C=4\)）⇒ **\(N=48\)**。本原型默认 `image_size=64`（逻辑与 512 相同，加快跑通）。

## 本原型默认

- mosaic：每个 `8×8×4` latent 填入某一 RGB 平面上的 `16×16` 块（4×4×3=48）
- `f₁`：密钥置换 + 分块正交（避免 \(D\times D\) 大矩阵）
- `f₂`：`y = σ(cover_key + s·z)`，float 精确；uint8 PNG 近似
- 可选 `quant_bits=8`：对 P 量化后再过 f₁（稳健性消融）

## 运行

```bash
# mock 全链路
python -m scheme_c_dual_flow.run_demo

# 真实 SD VAE（需 torch+diffusers；f1/f2 仍为精确 mock）
# 推荐环境: D:\Anaconda3\envs\torchgpu
python run_scheme_c_real_vae.py --size 128 --mode crop
```

`DiffusersVAE` 在 `common/real_vae.py`；默认本地缓存 `stabilityai/sd-vae-ft-mse`。
真实像素 flow 可替换 `BlockOrthogonalFlow` / `PixelInvertibleGenerator`。
