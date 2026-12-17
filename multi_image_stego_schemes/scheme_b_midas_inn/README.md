# 方案 B：MIDAS 风格 Latent INN 融合

## 流程

```
嵌入：
  秘密图 ×N → VAE_s Enc → 拼接/reshape → B
  提示词/噪声 → 扩散 → 封面 latent A
  (A, B) -- INN_K --> (C, D)
      约束：C ≈ A（封面质量），D ≈ 噪声或常数（由密钥承载）
  C → VAE Dec → 隐写图 y

提取：
  y → VAE Enc → Ĉ
  用密钥再生 D̂（或从旁路；本原型用密钥伪随机 D）
  (Ĉ, D̂) -- INN_K^{-1} --> (Â, B̂)
  B̂ → 拆分 → VAE Dec → 秘密图
```

## 与 MIDAS 的对应

| MIDAS 概念 | 本原型 |
|------------|--------|
| Random Basis | 密钥控制的正交/置换混合（在 INN 前对 B） |
| Latent Vector Fusion | 仿射耦合 INN：把 B 藏进 A 的残差 |
| Access Control | 密钥 \(K\) 决定基与 INN 参数 |

## 本原型默认

- `N=4`，图 `64×64`，latent `8×8×4`，拼接后与 \(A\) 同形 `8×8×4` 经投影/裁剪对齐
- INN：若干仿射耦合层（精确可逆）
- 损失观察：`||C-A||`、秘密重建 PSNR、隐写图质量
