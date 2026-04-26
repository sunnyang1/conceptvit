# ConceptViT API 参考

本文档覆盖 ConceptViT 所有公开 Python 类和方法。格式遵循 NumPy 文档风格。

> **注意**：带下划线前缀（`_`）的方法/类是内部实现，不保证跨版本稳定，请不要在外部代码中依赖它们。

---

## 目录

- [conceptvit.models](#conceptvitmodels)
  - [BaseModule](#basemodule)
  - [LaStViT](#lastvit)
  - [KimiLinearAttention](#kimilinearattention)
  - [ConceptRouter](#conceptrouter)
  - [ExpertPool](#expertpool)
  - [VisualEngram](#visualengram)
  - [FullAttentionResidual](#fullattentionresidual)
- [conceptvit.core](#conceptvitcore)
  - [QTTTAdapter](#qtttadapter)
  - [RaBitQQuantizer](#rabitqquantizer)
  - [VisualRLM](#visualrlm)
  - [asec_cluster](#asec_cluster)
  - [hierarchical_online_cluster](#hierarchical_online_cluster)
  - [soft_slice_assignment](#soft_slice_assignment)
  - [channel_lowpass_filter](#channel_lowpass_filter)
  - [compute_stability_score](#compute_stability_score)
- [conceptvit.optim](#conceptvitoptim)
  - [StreamingMuon](#streamingmuon)
- [conceptvit.serve](#conceptvitserve)
  - [ConceptViTServer](#conceptvitserver)
- [conceptvit.utils](#conceptvitutils)
  - [save_checkpoint](#save_checkpoint)
  - [load_checkpoint](#load_checkpoint)
- [conceptvit.conf](#conceptvitconf)
  - [配置 Dataclass 总览](#配置-dataclass-总览)

---

## conceptvit.models

### BaseModule

```python
class conceptvit.models.base.BaseModule(nn.Module, ABC)
```

所有 ConceptViT 模块的抽象基类。提供 FLOP 计数、参数计数和参数重置的统一接口。

**所有 ConceptViT 模型组件必须继承 `BaseModule`。**

#### 方法

---

##### `forward(x)`

```python
@abstractmethod
def forward(x: torch.Tensor) -> torch.Tensor
```

抽象前向传播，子类必须实现。

**参数**

| 参数 | 类型 | 说明 |
|------|------|------|
| `x` | `torch.Tensor` | 输入张量 |

**返回值**：`torch.Tensor` — 输出张量

---

##### `get_flops(input_shape)`

```python
def get_flops(input_shape: tuple[int, ...]) -> int
```

估算给定输入形状的浮点运算次数。默认返回 `0`；关心 FLOP 计数的子类应覆盖此方法。

**参数**

| 参数 | 类型 | 说明 |
|------|------|------|
| `input_shape` | `tuple[int, ...]` | 输入维度元组 |

**返回值**：`int` — 估算的 FLOP 数

---

##### `get_params()`

```python
def get_params() -> int
```

返回模块中可训练参数的总数量。

**返回值**：`int` — 可训练参数数量

---

##### `reset_parameters()`

```python
def reset_parameters() -> None
```

自定义参数初始化。默认对所有 `nn.Linear` 权重使用 `trunc_normal_(std=0.02)`，偏置初始化为零。子类可覆盖以实现特殊初始化方案。

---

### LaStViT

```python
class conceptvit.models.lastvit.LaStViT(BaseModule)
```

带稳定性评分的 LaSt-ViT 骨干网络。计算每个 patch 的稳定性分数，并通过选择性聚合生成高质量 CLS token。

**构造参数**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `img_size` | `int` | `224` | 输入图像尺寸（正方形） |
| `patch_size` | `int` | `16` | Patch 尺寸（像素） |
| `in_chans` | `int` | `3` | 输入通道数 |
| `embed_dim` | `int` | `768` | 特征嵌入维度 D |
| `depth` | `int` | `12` | ViT Block 数量 |
| `num_heads` | `int` | `12` | 多头注意力头数 |
| `mlp_ratio` | `float` | `4.0` | MLP 隐藏维度与 embed_dim 的比率 |
| `drop_rate` | `float` | `0.1` | Dropout 概率 |

#### 方法

---

##### `forward(x)`

```python
def forward(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]
```

**参数**

| 参数 | 类型 | 说明 |
|------|------|------|
| `x` | `torch.Tensor` 形状 `[B, 3, H, W]` | 输入图像批次 |

**返回值**：`tuple[torch.Tensor, torch.Tensor]`
- `features`: `[B, N, D]` — patch 特征序列
- `stability`: `[B, N]` — 每个 patch 的稳定性分数，值域 `(0, 1]`

---

##### `compute_stability(features)`

```python
def compute_stability(features: torch.Tensor) -> torch.Tensor
```

计算 patch 特征的稳定性分数。

算法：通道低通滤波（avg_pool, kernel=3） → L2 偏差 → `exp(-deviation / τ)`，其中 `τ` 是可学习标量。

**参数**

| 参数 | 类型 | 说明 |
|------|------|------|
| `features` | `torch.Tensor` 形状 `[B, N, D]` | Patch 特征 |

**返回值**：`torch.Tensor` 形状 `[B, N]`，值域 `(0, 1]`

---

##### `selective_aggregate(features, stability, k_ratio)`

```python
def selective_aggregate(
    features: torch.Tensor,
    stability: torch.Tensor,
    k_ratio: float = 0.15
) -> torch.Tensor
```

按稳定性分数选取 top-k% 的 patch，加权聚合为单个向量（CLS token 的替代）。

**参数**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `features` | `torch.Tensor` 形状 `[B, N, D]` | — | Patch 特征 |
| `stability` | `torch.Tensor` 形状 `[B, N]` | — | 稳定性分数 |
| `k_ratio` | `float` | `0.15` | 保留的 patch 比例（0, 1] |

**返回值**：`torch.Tensor` 形状 `[B, D]` — 聚合后的 CLS 特征

---

### KimiLinearAttention

```python
class conceptvit.models.kimi_linear.KimiLinearAttention(BaseModule)
```

混合线性注意力模块，每 4 层中前 3 层使用 KDA（线性复杂度），第 4 层使用完整 MLA（二次复杂度）。

**构造参数**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `dim` | `int` | — | 特征维度 D |
| `depth` | `int` | — | 总层数 |
| `num_heads` | `int` | — | 注意力头数 |
| `mlp_ratio` | `float` | `4.0` | MLP 比率 |
| `drop_rate` | `float` | `0.0` | Dropout 概率 |
| `use_kda` | `bool` | `True` | 是否启用 KDA 层 |

#### 方法

---

##### `forward(x, state_S)`

```python
def forward(
    x: torch.Tensor,
    state_S: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor | None]
```

**参数**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `x` | `torch.Tensor` 形状 `[B, N, D]` | — | 输入 patch 序列 |
| `state_S` | `torch.Tensor \| None` | `None` | KDA 循环状态，形状 `[B, D, D]`；`None` 时初始化为零 |

**返回值**：`tuple[torch.Tensor, torch.Tensor | None]`
- `output`: `[B, N, D]` — 精炼后的 patch 序列
- `new_state_S`: `[B, D, D] | None` — 更新后的 KDA 状态（推理时自回归传递）

---

##### `get_flops(input_shape)`

```python
def get_flops(input_shape: tuple[int, ...]) -> int
```

KDA 层 FLOPs 与序列长度 N 线性相关，Full MLA 层与 N² 相关。

**参数**：`input_shape: (B, N, D)`

**返回值**：`int` — 总估算 FLOP 数

---

### ConceptRouter

```python
class conceptvit.models.router.ConceptRouter(BaseModule)
```

动态概念路由器。计算 CLS token 与概念中心的余弦相似度，选取 top-k 最相关概念。训练时用 Gumbel-Softmax 保持可微性，推理时用确定性 Top-K。

**构造参数**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `dim` | `int` | — | 特征维度 D |
| `num_concepts` | `int` | `128` | 概念中心数量 C |
| `top_k` | `int` | `2` | 每个样本激活的概念数 K |
| `temperature` | `float` | `0.1` | 相似度缩放温度（越小路由越集中） |
| `load_balance_coeff` | `float` | `0.0` | 负载均衡损失系数（`0.0` = 禁用） |

#### 方法

---

##### `compute_similarity(cls, concept_centers)`

```python
def compute_similarity(
    cls: torch.Tensor,
    concept_centers: torch.Tensor
) -> torch.Tensor
```

计算温度缩放后的余弦相似度。

**参数**

| 参数 | 类型 | 说明 |
|------|------|------|
| `cls` | `torch.Tensor` 形状 `[B, D]` | CLS token 或池化特征 |
| `concept_centers` | `torch.Tensor` 形状 `[C, D]` | 概念中心矩阵 |

**返回值**：`torch.Tensor` 形状 `[B, C]` — 相似度分数

---

##### `route(cls, concept_centers, k, capacity_factor)`

```python
def route(
    cls: torch.Tensor,
    concept_centers: torch.Tensor,
    k: int | None = None,
    capacity_factor: float = 1.25
) -> dict[str, torch.Tensor]
```

将每个样本路由到其 top-k 概念。

**参数**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `cls` | `torch.Tensor` 形状 `[B, D]` | — | 输入特征 |
| `concept_centers` | `torch.Tensor` 形状 `[C, D]` | — | 概念中心 |
| `k` | `int \| None` | `None`（使用 `self.top_k`） | 激活专家数 |
| `capacity_factor` | `float` | `1.25` | 每专家容量系数 |

**返回值**：`dict[str, torch.Tensor]`

| 键 | 形状 | 说明 |
|----|------|------|
| `"weights"` | `[B, K]` | Softmax 归一化路由权重 |
| `"expert_indices"` | `[B, K]` | 选中专家的整数索引 |
| `"overflow_mask"` | `[B, K]` | 布尔掩码，`True` 表示超出专家容量 |

---

##### `load_balance_loss(router_probs, expert_usage)`

```python
def load_balance_loss(
    router_probs: torch.Tensor,
    expert_usage: torch.Tensor
) -> torch.Tensor
```

计算 GShard 风格的负载均衡辅助损失，鼓励均匀专家利用率。`load_balance_coeff == 0` 时返回零张量。

**参数**

| 参数 | 类型 | 说明 |
|------|------|------|
| `router_probs` | `torch.Tensor` 形状 `[B, C]` | 路由概率分布 |
| `expert_usage` | `torch.Tensor` 形状 `[C]` | 每个专家被选中的次数 |

**返回值**：`torch.Tensor` — 标量损失

---

### ExpertPool

```python
class conceptvit.models.experts.ExpertPool(nn.ModuleDict)
```

概念专家池。支持动态创建/销毁专家，并行计算 top-k 专家输出后加权聚合。

**构造参数**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `dim` | `int` | — | 特征维度 |
| `num_experts` | `int` | `8` | 初始专家数量 |

#### 方法

---

##### `forward(x, expert_indices, weights)`

```python
def forward(
    x: torch.Tensor,
    expert_indices: torch.Tensor,
    weights: torch.Tensor
) -> torch.Tensor
```

**参数**

| 参数 | 类型 | 说明 |
|------|------|------|
| `x` | `torch.Tensor` 形状 `[B, D]` | 输入特征 |
| `expert_indices` | `torch.Tensor` 形状 `[B, K]` | 每个样本激活的专家索引 |
| `weights` | `torch.Tensor` 形状 `[B, K]` | 对应的路由权重 |

**返回值**：`torch.Tensor` 形状 `[B, D]` — 加权聚合后的专家输出

---

### VisualEngram

```python
class conceptvit.models.engram.VisualEngram(BaseModule)
```

外部视觉记忆，支持推理时动态写入/查询，LRU 淘汰策略，RaBitQ INT8 量化。

**构造参数**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `dim` | `int` | — | 特征维度 |
| `vocab_size` | `int` | `100_000` | 哈希表大小 |
| `max_entries` | `int` | `100_000` | 最大记忆条目数（LRU 容量）|

#### 方法

---

##### `write(patch_codes, concept_ids)`

```python
def write(
    patch_codes: torch.Tensor,
    concept_ids: torch.Tensor
) -> None
```

将 patch 特征写入记忆。使用 N-gram 哈希：`hash((patch_code, spatial_pos)) % vocab_size`。

**参数**

| 参数 | 类型 | 说明 |
|------|------|------|
| `patch_codes` | `torch.Tensor` 形状 `[N, D]` | Patch 编码 |
| `concept_ids` | `torch.Tensor` 形状 `[N]` | 对应概念 ID（整数） |

---

##### `query(patch_features, top_k)`

```python
def query(
    patch_features: torch.Tensor,
    top_k: int = 5
) -> list[dict[str, Any]]
```

查询最相似的记忆条目。

**参数**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `patch_features` | `torch.Tensor` 形状 `[B, D]` | — | 查询特征 |
| `top_k` | `int` | `5` | 返回的最相似条目数 |

**返回值**：`list[dict[str, Any]]`，每个 dict 包含：

| 键 | 类型 | 说明 |
|----|------|------|
| `"concept_id"` | `int` | 匹配的概念 ID |
| `"similarity"` | `float` | 余弦相似度 |
| `"spatial_pos"` | `tuple` | 原始空间位置 |

---

##### `compact_quantize()`

```python
def compact_quantize() -> None
```

调用 RaBitQ 将嵌入表从 float32 量化为 INT8，节省约 4x 内存。量化后查询精度误差 < 1%（由测试保证）。

---

##### `gc(min_access_count)`

```python
def gc(min_access_count: int = 3) -> None
```

垃圾回收：删除访问次数低于阈值的低价值记忆。

**参数**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `min_access_count` | `int` | `3` | 最低访问次数阈值 |

---

### FullAttentionResidual

```python
class conceptvit.models.attnres.FullAttentionResidual(BaseModule)
```

跨层完整注意力残差模块，通过可学习的 PseudoQuery 矩阵 P_l 从所有历史层聚合补充信息。

**构造参数**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `dim` | `int` | — | 特征维度 |
| `num_blocks` | `int` | `4` | 分块数（块内深度聚合，块间摘要传递）|
| `num_layers` | `int` | — | 总层数 |
| `dropout` | `float` | `0.1` | Dropout 概率 |

##### `forward(layers_output_list)`

```python
def forward(layers_output_list: list[torch.Tensor]) -> torch.Tensor
```

**参数**

| 参数 | 类型 | 说明 |
|------|------|------|
| `layers_output_list` | `list[torch.Tensor]`，每个形状 `[B, N, D]` | 各 ViT Block 的输出特征列表 |

**返回值**：`torch.Tensor` 形状 `[B, N, D]` — 深度聚合后的特征

---

## conceptvit.core

### QTTTAdapter

```python
class conceptvit.core.qttt.QTTTAdapter
```

测试时自适应器。固定 W_k、W_v，仅对 W_q 做少量梯度更新，最大化查询向量在目标概念方向的注意力质量。

**构造参数**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `w_q` | `nn.Linear` | — | 查询投影层（将在原地更新） |
| `num_steps` | `int` | `3` | 内循环梯度步数 |
| `lr` | `float` | `1e-4` | 内循环学习率 |

#### 方法

---

##### `adapt(query_input, target_keys)`

```python
def adapt(
    query_input: torch.Tensor,
    target_keys: torch.Tensor
) -> torch.Tensor
```

对查询输入进行 qTTT 自适应。

**参数**

| 参数 | 类型 | 说明 |
|------|------|------|
| `query_input` | `torch.Tensor` 形状 `[B, D]` | 查询特征（CLS token） |
| `target_keys` | `torch.Tensor` 形状 `[K, D]` | 目标键（概念中心） |

**返回值**：`torch.Tensor` 形状 `[B, D]` — 自适应后的特征

---

##### `adapt_kda(query_input, target_concept_dim, kda_state_S)`

```python
def adapt_kda(
    query_input: torch.Tensor,
    target_concept_dim: int,
    kda_state_S: torch.Tensor
) -> torch.Tensor
```

针对 KDA 状态的 qTTT 变体。最大化查询在 KDA 状态 S 的特定概念维度上的投影质量。

---

### RaBitQQuantizer

```python
class conceptvit.core.rebitq.RaBitQQuantizer
```

RaBitQ 向量量化器，将浮点向量压缩为 1-bit 二进制码并支持高效距离估算。

#### 方法

---

##### `quantize_vectors(vectors)`

```python
def quantize_vectors(vectors: torch.Tensor) -> dict[str, Any]
```

将浮点向量批量量化为二进制码。

**参数**

| 参数 | 类型 | 说明 |
|------|------|------|
| `vectors` | `torch.Tensor` 形状 `[N, D]` | 待量化向量 |

**返回值**：`dict` 包含：

| 键 | 类型 | 说明 |
|----|------|------|
| `"codes"` | `uint8/uint32 array` | 二进制编码 |
| `"rotation"` | `[D, D]` | 随机旋转矩阵 |
| `"centroid"` | `[D]` | 向量中心 |
| `"norms"` | `[N]` | 原始向量模长 |
| `"aux"` | `[N]` | 距离估算辅助参数 |

---

##### `estimate_distance(q_binary, quantized_db)`

```python
def estimate_distance(
    q_binary: Any,
    quantized_db: dict[str, Any]
) -> torch.Tensor
```

使用 popcount 估算查询向量与数据库中所有向量的无偏距离。

**返回值**：`torch.Tensor` 形状 `[N]` — 估算距离

---

### VisualRLM

```python
class conceptvit.core.vrlm.VisualRLM
```

视觉推理语言模型，生成组合推理程序并在沙箱中执行。

#### 方法

---

##### `generate_program(image_metadata)`

```python
def generate_program(image_metadata: dict[str, Any]) -> str
```

根据图像元信息生成 Python 推理程序字符串。

**参数**

| 参数 | 类型 | 说明 |
|------|------|------|
| `image_metadata` | `dict` | 包含 `detected_concepts`、`routing_weights`、`features` |

**返回值**：`str` — 可执行的 Python 程序字符串

---

##### `execute(program, env, max_depth)`

```python
def execute(
    program: str,
    env: dict[str, Any],
    max_depth: int = 3
) -> dict[str, Any]
```

在沙箱环境中执行程序。只允许 `env` 中的白名单函数，超出 `max_depth` 递归深度或 5 秒超时则中止。

**参数**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `program` | `str` | — | Python 程序字符串 |
| `env` | `dict` | — | 白名单函数环境（允许的函数：`sub_vit`, `engram_query`, `route`, `qttt_adapt`）|
| `max_depth` | `int` | `3` | 最大递归深度 |

**返回值**：`dict[str, Any]` — 沙箱执行的最终输出

---

### asec_cluster

```python
conceptvit.core.concepts.asec_cluster(
    features: torch.Tensor,
    num_clusters: int = 128,
    max_iters: int = 10
) -> tuple[torch.Tensor, torch.Tensor]
```

两阶段 ASEC 快速平衡聚类（SECViT 粗聚类 + k-means 精化）。

**参数**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `features` | `torch.Tensor` 形状 `[N, D]` | — | 输入特征 |
| `num_clusters` | `int` | `128` | 目标簇数 C |
| `max_iters` | `int` | `10` | k-means 最大迭代次数 |

**返回值**：`tuple[torch.Tensor, torch.Tensor]`
- `centers`: `[C, D]` — 簇中心（概念中心）
- `assignments`: `[N]` — 每个特征的簇分配索引

---

### hierarchical_online_cluster

```python
conceptvit.core.concepts.hierarchical_online_cluster(
    features: torch.Tensor,
    prev_tree: Any | None = None,
    thresholds: tuple[float, float] = (0.5, 0.3)
) -> Any
```

增量在线聚类，支持对已有概念树的合并/分裂更新。

**参数**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `features` | `torch.Tensor` | — | 新特征批次 |
| `prev_tree` | `ConceptTree \| None` | `None` | 已有概念树；`None` 则从头构建 |
| `thresholds` | `tuple[float, float]` | `(0.5, 0.3)` | 分裂/合并相似度阈值 |

**返回值**：`ConceptTree` — 更新后的概念树

---

### soft_slice_assignment

```python
conceptvit.core.slicer.soft_slice_assignment(
    image_features: torch.Tensor,
    concept_centers: torch.Tensor,
    gamma: float = 2.0
) -> torch.Tensor
```

计算图像 patch 到各概念的软分配权重。

公式：`w_c = s_c^γ / Σ_d s_d^γ`，其中 `s_c` 是与概念 c 的相似度。

**参数**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `image_features` | `torch.Tensor` 形状 `[N, D]` | — | Patch 特征 |
| `concept_centers` | `torch.Tensor` 形状 `[C, D]` | — | 概念中心 |
| `gamma` | `float` | `2.0` | 锐化指数（越大分配越集中）|

**返回值**：`torch.Tensor` 形状 `[N, C]` — 软分配权重矩阵

---

### channel_lowpass_filter

```python
conceptvit.core.stability.channel_lowpass_filter(
    x: torch.Tensor,
    kernel_size: int = 3
) -> torch.Tensor
```

对 patch 特征序列做通道级低通滤波（1D avg pool）。

**参数**：`x` 形状 `[B, N, D]`，`kernel_size` 默认 `3`

**返回值**：`torch.Tensor` 形状 `[B, N, D]` — 平滑后的特征

---

### compute_stability_score

```python
conceptvit.core.stability.compute_stability_score(
    raw: torch.Tensor,
    smoothed: torch.Tensor,
    tau: float
) -> torch.Tensor
```

由原始特征和平滑特征计算稳定性分数。

**参数**

| 参数 | 类型 | 说明 |
|------|------|------|
| `raw` | `torch.Tensor` 形状 `[B, N, D]` | 原始特征 |
| `smoothed` | `torch.Tensor` 形状 `[B, N, D]` | 低通滤波后特征 |
| `tau` | `float` | 温度参数（可学习时传入当前值）|

**返回值**：`torch.Tensor` 形状 `[B, N]`，值域 `(0, 1]`

---

## conceptvit.optim

### StreamingMuon

```python
class conceptvit.optim.streaming_muon.StreamingMuon(torch.optim.Optimizer)
```

基于 QR 分解的 Streaming Muon 优化器，适用于矩阵参数（Linear、Attention 权重）。1D 参数（bias、LayerNorm）自动回退到内置 AdamW 参数组。

**构造参数**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `params` | `Iterable` | — | 待优化参数 |
| `lr` | `float` | `1e-3` | 学习率 |
| `momentum` | `float` | `0.95` | Nesterov 动量 |
| `adamw_lr` | `float` | `3e-4` | 1D 参数的 AdamW 学习率 |
| `adamw_wd` | `float` | `0.0` | AdamW 权重衰减 |

> **注意**：`StreamingMuon` 使用标准 PyTorch Optimizer API，通过 `optimizer.step()` 调用。

---

## conceptvit.serve

### ConceptViTServer

```python
class conceptvit.serve.server.ConceptViTServer
```

推理服务器。加载配置、构建模型图（根据部署模式）、恢复 checkpoint，并暴露 `predict` / `batch_predict` 接口。

**构造参数**

| 参数 | 类型 | 说明 |
|------|------|------|
| `config_path` | `str` | OmegaConf YAML 文件路径 |

**抛出**

- `FileNotFoundError`：config 文件不存在时

#### 方法

---

##### `predict(image_base64, mode)`

```python
@torch.no_grad()
def predict(
    image_base64: str,
    mode: str
) -> dict[str, Any]
```

单张图片推理。

**参数**

| 参数 | 类型 | 说明 |
|------|------|------|
| `image_base64` | `str` | Base64 编码的 PNG 或 JPEG 图像 |
| `mode` | `str` | 部署模式：`"fast"`、`"balanced"` 或 `"deep"` |

**返回值**：`dict[str, Any]`

| 键 | 类型 | 说明 |
|----|------|------|
| `"concepts"` | `list[dict]` | 检测到的概念，每个含 `id`（int）和 `weight`（float）|
| `"routing_weights"` | `list[float]` | Softmax 归一化路由权重 |
| `"latency_ms"` | `float` | 端到端服务器延迟（毫秒）|
| `"mode"` | `str` | 实际使用的部署模式 |

**抛出**

- `fastapi.HTTPException(400)`：图像无效时
- `fastapi.HTTPException(500)`：内部推理错误时

---

##### `batch_predict(images_base64, mode)`

```python
def batch_predict(
    images_base64: list[str],
    mode: str
) -> list[dict[str, Any]]
```

批量图片推理，内部启用 Engram 预取和专家并行计算。

**参数**

| 参数 | 类型 | 说明 |
|------|------|------|
| `images_base64` | `list[str]` | Base64 图像列表 |
| `mode` | `str` | 部署模式 |

**返回值**：`list[dict[str, Any]]` — 每张图片对应一个结果字典（格式同 `predict`）

---

## conceptvit.utils

### save_checkpoint

```python
conceptvit.utils.checkpoint.save_checkpoint(
    checkpoint: dict[str, Any],
    path: str
) -> None
```

原子写入 checkpoint 文件。先写入临时文件 `.tmp.{pid}`，成功后用 `os.replace` 原子替换，防止部分写入损坏。

**参数**

| 参数 | 类型 | 说明 |
|------|------|------|
| `checkpoint` | `dict` | 包含 `epoch`、`model_state_dict`、`optimizer_state_dict` 等 |
| `path` | `str` | 目标文件路径（`.pth` 或 `.pt`）|

**Checkpoint 格式**

```python
{
    "epoch": int,
    "model_state_dict": dict,
    "optimizer_state_dict": dict,
    "scheduler_state_dict": dict | None,
    "extras": dict  # 可选：concept_centers, best_acc 等
}
```

---

### load_checkpoint

```python
conceptvit.utils.checkpoint.load_checkpoint(
    path: str,
    map_location: str | torch.device = "cpu"
) -> dict[str, Any]
```

加载 checkpoint 文件，支持 `map_location` 跨设备迁移。

**参数**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `path` | `str` | — | Checkpoint 文件路径 |
| `map_location` | `str \| torch.device` | `"cpu"` | 目标设备 |

**返回值**：`dict[str, Any]` — checkpoint 字典

---

## conceptvit.conf

### 配置 Dataclass 总览

**文件**：`conceptvit/conf/schema.py`

所有配置通过 OmegaConf 结构化数据类管理，支持类型验证和 Hydra 组合。

```python
@dataclass
class ModelConfig:
    img_size: int = 224           # 输入图像尺寸
    patch_size: int = 16          # Patch 尺寸
    embed_dim: int = 768          # 特征维度
    depth: int = 12               # ViT Block 数
    num_heads: int = 12           # 注意力头数
    mlp_ratio: float = 4.0        # MLP 扩展比
    drop_rate: float = 0.1        # Dropout
    num_concepts: int = 128       # 概念数量
    top_k: int = 2                # 每样本激活专家数
    num_experts: int = 8          # 专家总数
    engram_capacity: int = 100_000 # Engram 最大容量
    expert_capacity_factor: float = 1.25

@dataclass
class TrainConfig:
    epochs: int = 100
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    amp: bool = True              # 混合精度训练
    distributed: bool = False

@dataclass
class DataConfig:
    train_root: str = ""
    val_root: str = ""
    num_workers: int = 8
    pin_memory: bool = True

@dataclass
class DeployConfig:
    mode: str = "balanced"        # "fast" | "balanced" | "deep"
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1
    qttt_steps: int = 1
    enable_engram: bool = True
    enable_vrlm: bool = False
    max_batch_size: int = 32
    timeout: float = 30.0
    model_checkpoint: str | None = None

@dataclass
class ConceptViTConfig:
    model: ModelConfig = ModelConfig()
    train: TrainConfig = TrainConfig()
    data: DataConfig = DataConfig()
    deploy: DeployConfig = DeployConfig()
```

---

## 错误处理速查

| 错误类型 | 常见原因 | 解决方法 |
|----------|----------|----------|
| `FileNotFoundError` | Config 文件路径错误 | 确认路径存在，使用绝对路径或 `--config` 传入 |
| `HTTPException(400)` | Base64 图像无效 | 检查 base64 编码是否正确，图像格式是否为 PNG/JPEG |
| `HTTPException(503)` | 服务器未初始化 | 服务器 startup 未完成，等待后重试 |
| `KeyError` in checkpoint | State dict 键名不匹配 | 使用 `strict=False` 加载，或检查模型版本 |
| `RuntimeError: CUDA out of memory` | batch_size 过大 | 减小 `max_batch_size`，或切换到 `fast` 模式 |
