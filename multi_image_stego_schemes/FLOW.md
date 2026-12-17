# 两套方案流程对照

## 方案 A — 噪声载荷

```
秘密×N → VAE Enc → ℓ_i
       → 投影到 D 维（容量瓶颈）→ 量化 codes
       → f_K（填充+正交）→ z
       → c = A_cover + s·z
       → VAE Dec → 封面 y

提取：
  y→Enc→ĉ → ẑ=(ĉ-A)/s → f_K^{-1} → codes → 反投影 → Dec → 秘密
```

## 方案 B — MIDAS 风格

### B1 Residual（可从隐写载体提取，推荐主实验）

```
秘密×N → VAE Enc → B
B → RandomBasis_K → B'
A ← 密钥可复现封面 latent（模拟固定提示词）
C = A_tile + s·B'
C → 可逆 mosaic 打包 → 隐写载体

提取：
  mosaic → C
  A ← 同密钥再生
  B'=(C-A)/s → RB^{-1} → B → VAE Dec
```

### B2 INN（消融：需保留 D 分支）

```
(A,B') --INN--> (C,D)
提取需 (C,D)；若丢弃 D 则不可逆（除非改成密钥再生 D 的特殊耦合设计）
```

## 方案 C — 满容量 Pack + 双 Flow

```
秘密×48 → VAE Enc → ℓ_i (h×w×4)
       → mosaic pack → P (H×W×3)          # 维数精确：48·h·w·4 = H·W·3
       → f₁（分块正交+置换）→ z           # 高斯化（精确 mock）
       → f₂（cover + s·z → sigmoid）→ y   # 像素生成（精确 mock；无第二轮 VAE）

提取：
  y → f₂⁻¹ → z → f₁⁻¹ → P → unpack → Dec → 秘密
```

相对 A：不做投影瓶颈，打满容量；相对 B：封面在像素域由 \(f_2\) 生成，不依赖提示词再生 \(A\)。
