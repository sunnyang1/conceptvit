# ConceptViT 系统架构深度解析

本文档解释 ConceptViT **为什么这样设计**，不只是它能做什么。阅读前请确认你已完成 [快速上手教程](tutorials/quickstart.md)。

---

## 目录

1. [设计哲学](#1-设计哲学)
2. [整体数据流](#2-整体数据流)
3. [LaSt-ViT：稳定性感知骨干](#3-last-vit稳定性感知骨干)
4. [Kimi Linear Attention：亚二次方注意力](#4-kimi-linear-attention亚二次方注意力)
5. [Full Attention Residual：跨层聚合](#5-full-attention-residual跨层聚合)
6. [ConceptRouter：动态概念路由](#6-conceptrouter动态概念路由)
7. [ExpertPool：概念专家网络](#7-expertpool概念专家网络)
8. [VisualEngram：外部视觉记忆](#8-visualengram外部视觉记忆)
9. [QTTTAdapter：测试时自适应](#9-qtttadapter测试时自适应)
10. [vRLM：可编程推理](#10-vrlm可编程推理)
11. [StreamingMuon：新一代优化器](#11-streamingmuon新一代优化器)
12. [配置系统](#12-配置系统)

---

## 1. 设计哲学

标准 ViT 的三个固有缺陷：

| 缺陷 | 表现 | ConceptViT 的解法 |
|------|------|-------------------|
| Patch 平等主义 | 背景 patch 和前景 patch 消耗相同计算 | **稳定性评分** — 只聚合信息丰富的 patch |
| 二次方复杂度 | 长序列下 attention 计算爆炸 | **KDA 线性注意力** — 核心层 O(N)，偶发完整层 O(N²) |
| 无语义层级 | 模型不知道"眼睛"和"车轮"是不同概念 | **概念路由** — 动态匹配到特定领域专家 |

ConceptViT 不是在已有架构上打补丁，而是将这三个方向系统整合为一个四阶段训练体系。

---

## 2. 整体数据流

```
输入: x [B, 3, H, W]
  │
  ▼ patch_embed + pos_embed
  │
  ▼ 12 × ViT Block        ← LaSt-ViT
  │   │
  │   ├─ layer_outputs (list of [B, N, D])
  │   └─ final features [B, N, D]
  │
  ▼ compute_stability()    → stability [B, N] ∈ (0, 1]
  │
  ▼ FullAttentionResidual  ← 跨层深度聚合（balanced/deep 模式）
  │
  ▼ KimiLinearAttention    → refined_patches [B, N, D]
  │
  ▼ selective_aggregate()  → cls [B, D]
  │
  ▼ ConceptRouter.route()  → weights [B, K], expert_indices [B, K]
  │
  ├─ ▼ ExpertPool.forward()   → expert_out [B, D]
  │
  ├─ ▼ VisualEngram.query()   → matches (list of dicts)
  │
  ▼ QTTTAdapter.adapt()    → adapted cls [B, D]
  │
  ▼ (deep) VisualRLM       → program → sandbox execute
  │
  ▼ 输出: concepts + routing_weights + latency_ms
```

---

## 3. LaSt-ViT：稳定性感知骨干

**文件**：`conceptvit/models/lastvit.py`

### 为什么需要稳定性评分？

ViT 中不同 patch 的信息量差异巨大。图像背景区域的 patch 特征分布非常"平坦"——它们在经过注意力层后变化很小，贡献的语义信息少。稳定性评分量化了这个现象。

### 稳定性计算公式

```
raw = patch_features                     [B, N, D]
smoothed = avg_pool_1d(raw, kernel=3)    [B, N, D]  # 通道低通滤波
deviation = ||raw - smoothed||₂ / D      [B, N]      # 归一化偏差

stability = exp(-deviation / τ)          [B, N] ∈ (0, 1]
```

- `τ`（tau）是**可学习标量**，初始化为 1.0。通过训练，模型自动学习什么程度的变化算"稳定"。
- 偏差小 → stability 趋近 1（稳定，高信息量）
- 偏差大 → stability 趋近 0（不稳定，低信息量）

> **关键洞察**：稳定性不等于"没变化"。高稳定的 patch 在注意力后保持了结构性信息；低稳定的往往是噪声或边缘过渡区域。

### 选择性聚合

```python
# 取 stability 最高的 top-k% patches，加权聚合为 CLS token
cls = selective_aggregate(patches, stability, k_ratio=0.15)
# k_ratio=0.15 表示只保留最稳定的 15% patches
```

这使得 CLS token 只携带"干净信号"，不被噪声 patch 污染。

### 关键参数

| 参数 | 默认值 | 含义 |
|------|--------|------|
| `patch_size` | 16 | Patch 尺寸（像素） |
| `embed_dim` | 768 | 特征维度 D |
| `depth` | 12 | ViT Block 数量 |
| `num_heads` | 12 | 注意力头数 |
| `k_ratio` | 0.15 | 稳定性聚合保留比例 |

---

## 4. Kimi Linear Attention：亚二次方注意力

**文件**：`conceptvit/models/kimi_linear.py`

### 为什么标准注意力有问题？

标准 Self-Attention 的复杂度是 O(N²D)，对于 224×224 输入（196 个 patch），这可以接受；但在高分辨率场景（784 个 patch）下计算量增加 16 倍。

### KDA（Kernel Decay Attention）

KDA 用循环递推代替全量 attention，状态矩阵 S 维持上下文：

```
S_t = Diag(α_t) · (I - β_t k_t k_tᵀ) · S_{t-1} + β_t k_t v_tᵀ

其中：
  α_t = σ(W_α x_t)  — 通道级遗忘门（决定保留多少历史）
  β_t = σ(W_β x_t)  — 通道级写入门（决定写入多少新信息）
  k_t, v_t         — 当前 token 的键值对
```

**复杂度**：O(ND²)，与序列长度 N 线性相关。

**代价**：KDA 的感受野是渐进衰减的，无法像全量 attention 那样看到任意位置。

### 混合策略（Hybrid Block）

```python
# 每 4 层中，前 3 层用 KDA，第 4 层用完整 MLA
use_full_mla = (layer_idx % 4 == 3)
```

- **前 3 层（KDA）**：高效捕获局部和近距离依赖，O(N)
- **第 4 层（Full MLA）**：捕获全局长程依赖，O(N²)，但只有 1/4 的层

整体复杂度介于 O(N) 和 O(N²) 之间，兼顾效率与表达能力。

### Full MLA（Multi-Head Latent Attention）

Full MLA 是标准多头注意力的延伸，支持 **NoPE（无位置编码）** 模式，适合在已有位置信息的特征上二次聚合。

### FLOPs 验证

```python
# test_kimi_linear.py 中的验证逻辑：
# KDA 的 FLOPs 应随序列长度线性增长（误差 < 5%）
flops_196 = model.get_flops((2, 196, 768))
flops_784 = model.get_flops((2, 784, 768))
ratio = flops_784 / flops_196
assert abs(ratio - (784 / 196)) < 0.05 * (784 / 196)
```

---

## 5. Full Attention Residual：跨层聚合

**文件**：`conceptvit/models/attnres.py`

### 问题背景

标准 ViT 中，浅层特征（边缘、纹理）和深层特征（语义、对象）分别编码在不同 Block 的输出里，但最终只用最后一层。这丢失了大量中间层的互补信息。

### PseudoQuery 残差聚合

AttnRes 引入可学习矩阵 P_l，用来从所有历史层中"查询"有用信息：

```
h_l = h_{l-1} + f(h_{l-1}) + Σᵢ₌₁ˡ⁻¹ softmax(h_{l-1} · Pᵢ) · Vᵢ

其中：
  P_l ∈ ℝ^{D×D}，初始化为 0.01 × I（接近恒等映射，防止训练初期震荡）
  V_i           — 第 i 层的输出特征
```

**分块优化**：为避免全层 O(L²) 的计算，AttnRes 将 L 层分为 `num_blocks=4` 个块，块内深度聚合，块间只传递摘要向量。

### 与主流程的整合

AttnRes 的输出以小权重（0.1）叠加到 Kimi 的输入上：

```python
patches = patches + 0.1 * attnres(layer_outputs)
```

这是一种"残差读取"设计——主流程始终是可靠的骨干，AttnRes 提供额外的跨层信号。

---

## 6. ConceptRouter：动态概念路由

**文件**：`conceptvit/models/router.py`

### 核心思路

每张图像的语义内容可以用少数几个"概念"来描述（例如：猫的眼睛、车轮、天空的颜色）。ConceptRouter 计算 CLS token 与预学习的概念中心的余弦相似度，选出最相关的 top-k 概念。

### 相似度计算

```
sim[b, c] = (cls[b] / ||cls[b]||₂) · (center[c] / ||center[c]||₂) / τ

τ = 0.1  （温度参数，低温度 → 路由更集中）
```

### 训练 vs 推理的不同策略

| 阶段 | 方法 | 原因 |
|------|------|------|
| 训练 | Gumbel-Softmax 采样 | 保持 Top-K 操作可微分，梯度可传播 |
| 推理 | 确定性 Top-K | 快速、稳定、可重现 |

### 负载均衡损失（可选）

防止所有样本都路由到同一个概念（专家崩塌）：

```
L_bal = α · C · Σ_c f_c · p̄_c

其中：
  f_c = 路由到概念 c 的 token 比例
  p̄_c = 概念 c 的平均路由概率
  α   = load_balance_coeff（默认 0.0，表示关闭）
```

### 容量控制

每个专家有容量上限，防止单个专家负载过重：

```python
capacity = int(B * k * capacity_factor // C + 1)
# 超出容量的路由在 overflow_mask 中标记为 True
```

---

## 7. ExpertPool：概念专家网络

**文件**：`conceptvit/models/experts.py`

### 两种专家类型

| 类型 | 结构 | 适用概念 |
|------|------|----------|
| `ExpertMLP` | 窄深 MLP（depth=2-4，width=128-256） | 结构简单、高频概念 |
| `ExpertTransformer` | 轻量 Transformer（2-4 层，2-4 头） | 需要内部注意力的复杂概念 |

`ExpertPool` 是 `nn.ModuleDict`，支持按概念索引**动态创建/销毁**专家，无需在初始化时固定所有概念。

### 并行推理

```python
# 所有激活专家并行计算，加权聚合
expert_out = sum(weights[b, k] * experts[expert_indices[b, k]](x[b])
                 for k in range(K))
```

---

## 8. VisualEngram：外部视觉记忆

**文件**：`conceptvit/models/engram.py`

### 为什么需要外部记忆？

标准 Transformer 的"记忆"只存在于权重中，无法在推理时动态更新。VisualEngram 是一个可在推理时写入/查询的持久化记忆库。

### 写入机制

```python
# N-gram 哈希：将 patch 编码 + 空间位置映射到记忆地址
address = hash((patch_code, spatial_pos)) % vocab_size
embedding_table[address] = patch_feature
```

### 查询机制

```python
matches = engram.query(query_feature, top_k=5)
# 返回最相似的 5 条记忆，每条包含：
# - concept_id: 概念 ID
# - similarity: 余弦相似度
# - spatial_pos: 原始空间位置
```

### 内存管理

| 机制 | 说明 |
|------|------|
| **LRU 淘汰** | 容量满时淘汰最久未访问的记忆，默认容量 100,000 |
| **RaBitQ 量化** | 调用 `compact_quantize()` 将浮点向量压缩为 INT8，节省 4x 内存 |
| **GC 清理** | 调用 `gc(min_access_count=3)` 删除访问次数不足的低价值记忆 |

### RaBitQ 量化原理（`core/rebitq.py`）

```
量化步骤：
1. 随机旋转矩阵 R ∈ ℝ^{D×D}（保距离性质）
2. 旋转向量：x' = R · x
3. 二值化：code = sign(x')（每维 1 bit）
4. 存储：{code, centroid, norm, aux}

距离估计：
dist ≈ f(popcount(q_binary XOR db_binary), norm_q, norm_db, ...)
```

这使得大规模检索（100k 向量）可以用 bitwise 运算高效完成。

---

## 9. QTTTAdapter：测试时自适应

**文件**：`conceptvit/core/qttt.py`

### 解决的问题

训练数据和测试数据之间不可避免地存在分布偏移（domain shift）。标准模型在推理时权重固定，无法自适应。

### 工作原理

qTTT（Query-Targeted Test-Time Training）在推理时对 **仅 W_q（查询投影矩阵）** 做少量梯度更新：

```python
# 目标：让 W_q 产生的查询向量在概念中心方向上具有更大的注意力质量
adapter = QTTTAdapter(w_q_layer, num_steps=3, lr=1e-4)
adapted_feature = adapter.adapt(cls_feature, concept_centers)
```

**为什么只更新 W_q 而不是全部参数？**

- W_q 影响"关注什么"，调整它相当于重定向注意力焦点
- W_k、W_v 保存通用知识，固定可防止遗忘
- 只更新 1 个矩阵，开销极小（3 步 Adam 更新）

### 在不同模式下的步数

| 部署模式 | `qttt_steps` | 说明 |
|----------|-------------|------|
| `fast` | 0 | 禁用 qTTT |
| `balanced` | 1 | 1 步微调 |
| `deep` | 3 | 3 步完整适应 |

---

## 10. vRLM：可编程推理

**文件**：`conceptvit/core/vrlm.py`

### 设计动机

对于复杂场景（如"图中有几辆停着的红色轿车？"），单次前向传播无法给出精确答案。vRLM 允许模型生成一段 Python 程序，以组合方式调用视觉子模块来推理。

### 执行流程

```python
# Step 1: 根据图像元信息生成推理程序
program = vrlm.generate_program(image_metadata)
# 程序示例：
# result = route(engram_query(sub_vit(roi=[0.2, 0.3, 0.8, 0.9])))

# Step 2: 在沙箱中执行
result = vrlm.execute(program, env={
    "sub_vit": ...,       # 局部区域重新推理
    "engram_query": ...,  # 查询视觉记忆
    "route": ...,         # 概念路由
    "qttt_adapt": ...,    # 动态自适应
})
```

### 安全沙箱

| 限制 | 说明 |
|------|------|
| **白名单函数** | 只允许 `sub_vit`, `engram_query`, `route`, `qttt_adapt` |
| **递归深度** | `max_depth=3`（防止无限递归） |
| **超时** | 每步 5 秒（防止死循环） |

---

## 11. StreamingMuon：新一代优化器

**文件**：`conceptvit/optim/streaming_muon.py`

### 为什么不用 AdamW？

Muon 优化器基于矩阵奇异值分解，更新方向使用 **正交更新矩阵 U_t V_tᵀ**，这在理论上更贴近自然梯度，对矩阵参数（Linear、Attention 权重）效果更好。

### 算法流程

```
每步更新：
1. MV = GᵀG · V_{t-1}           （矩阵乘法，利用缓存的右奇异向量）
2. V_t = QR(MV)                  （QR 分解得到正交基，Cholesky 加速）
3. U_t = ColNorm(G · V_t)        （列归一化）
4. 更新方向 = U_t · V_tᵀ        （正交方向）
```

**Cholesky 加速**：当 condition number < 1000 时，使用 Cholesky QR（比 full QR 快约 3x）。

**1D 参数回退**：bias、LayerNorm 参数无法做 QR，自动回退到内置的 AdamW 参数组。

**MuonClip 变体**：对 QK logits 做梯度裁剪，防止注意力分布退化。

---

## 12. 配置系统

**文件**：`conceptvit/conf/schema.py`，`configs/` 目录

### 结构化配置

ConceptViT 使用 OmegaConf 的结构化数据类，在 Python 层面强制类型验证：

```python
@dataclass
class ModelConfig:
    img_size: int = 224
    patch_size: int = 16
    embed_dim: int = 768
    depth: int = 12
    num_heads: int = 12
    num_concepts: int = 128
    top_k: int = 2
    # ... 更多字段见 conf/schema.py

@dataclass
class ConceptViTConfig:
    model: ModelConfig = ModelConfig()
    train: TrainConfig = TrainConfig()
    data: DataConfig = DataConfig()
    deploy: DeployConfig = DeployConfig()
```

### 配置优先级

```
CLI 参数 > 环境变量 > YAML 文件 > 结构化默认值
```

### 关键配置文件

| 文件 | 用途 |
|------|------|
| `configs/model/lastvit_base.yaml` | 基础模型架构超参 |
| `configs/model/kimi_linear.yaml` | Kimi Linear 注意力配置 |
| `configs/train/pretrain.yaml` | 预训练循环配置 |
| `configs/train/finetune.yaml` | 微调配置 |
| `configs/deploy/edge.yaml` | 推理服务部署配置 |

### 禁止硬编码

所有超参数、路径、数值必须通过 OmegaConf 读取。这是质量门之一，由 mypy 和 ruff 检查强制执行。

---

## 延伸阅读

- [API 参考](api-reference.md) — 所有公开类和方法的详细参数说明
- [训练指南](guides/training.md) — 四阶段训练的实际操作
- [部署指南](guides/deployment.md) — 生产环境配置调优
