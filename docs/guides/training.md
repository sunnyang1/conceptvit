# 训练指南：四阶段完整训练流程

本指南说明如何从头开始使用 ConceptViT 的四阶段训练流水线，在你自己的数据集上训练一个完整的概念感知路由视觉模型。

**先决条件**：

- [ ] ConceptViT 已安装（参见 [快速上手](../tutorials/quickstart.md)）
- [ ] ImageNet 或其他大规模图像分类数据集
- [ ] NVIDIA GPU（建议 A100 / V100 / RTX 3090+，CUDA 12.1）
- [ ] 充足的磁盘空间（数据集 + checkpoints，约 200GB+）

---

## 训练流水线概览

ConceptViT 的训练分为四个独立阶段，每个阶段有明确的目标和输入输出：

```
[数据集]
   │
   ▼ Stage 1: Pretrain（2–5 天）
   │  目标：学习通用视觉表征
   │  输出：checkpoints/pretrain/best.pth
   │
   ▼ Stage 2: Discover（4–12 小时）
   │  目标：发现视觉概念的聚类中心
   │  输出：concepts/asec_128.pkl
   │
   ▼ Stage 3: Specialize（1–2 天）
   │  目标：为每个概念训练专属专家网络
   │  输出：checkpoints/specialize/best.pth
   │
   ▼ Stage 4: Finetune（0.5–1 天，可选）
   │  目标：在下游任务上端到端精调
   │  输出：checkpoints/finetune/best.pth
   │
   ▼ [部署就绪的模型]
```

> **时间估算**基于 ImageNet（120万张图）+ 8× A100。你的实际时间取决于数据集大小和硬件。

---

## 数据集准备

### ImageNet 格式（推荐）

ConceptViT 的数据加载器期望 ImageNet 标准目录结构：

```
/datasets/imagenet/
├── train/
│   ├── n01440764/      # 每个类别一个目录，目录名 = WordNet ID
│   │   ├── n01440764_10026.JPEG
│   │   └── ...
│   └── n01514668/
│       └── ...
└── val/
    ├── n01440764/
    └── ...
```

### 自定义数据集

如果使用自定义数据集，需要与 `DataConfig` 中指定的格式匹配。只要是 `ImageFolder` 兼容的结构（每个类别一个子目录）即可直接使用。

---

## Stage 1：预训练（Pretrain）

### 目标

训练 LaSt-ViT + Kimi Linear Attention 骨干网络，学习通用的视觉特征表示。这是整个系统的基础，质量直接影响后续阶段。

### 配置文件

查看和修改训练配置：

```bash
cat configs/train/pretrain.yaml
```

**关键配置项**：

```yaml
# configs/train/pretrain.yaml
epochs: 100
batch_size: 256          # 单 GPU batch size；多 GPU 时总 batch = batch_size × num_gpus
lr: 1e-3
weight_decay: 0.05
grad_clip: 1.0
amp: true                # 混合精度（强烈推荐，节省显存约 40%）
distributed: false       # 单机多卡时设为 true
warmup_epochs: 5
```

### 单 GPU 训练

```bash
conceptvit train pretrain \
    --config configs/train/pretrain.yaml \
    --data /datasets/imagenet \
    --output checkpoints/pretrain
```

### 多 GPU 训练（DDP）

首先修改配置：
```yaml
# configs/train/pretrain.yaml
distributed: true
```

然后使用 `torchrun`：

```bash
torchrun --nproc_per_node=8 \
    -m conceptvit.train.pretrain \
    --config configs/train/pretrain.yaml \
    --data /datasets/imagenet \
    --output checkpoints/pretrain
```

### 从检查点恢复

如果训练中断：

```bash
conceptvit train pretrain \
    --config configs/train/pretrain.yaml \
    --data /datasets/imagenet \
    --output checkpoints/pretrain \
    --resume checkpoints/pretrain/   # 自动找最新 epoch 的检查点
```

> **提示**：训练引擎会自动查找 `output` 目录中最新的 epoch 检查点，格式为 `epoch_{N}.pth`。

### 检查点格式

预训练完成后，`checkpoints/pretrain/` 目录包含：

```
checkpoints/pretrain/
├── epoch_001.pth
├── epoch_002.pth
├── ...
├── epoch_100.pth
└── best.pth        ← 验证集最高精度的检查点（下一阶段使用这个）
```

每个检查点包含：
```python
{
    "epoch": int,
    "model_state_dict": {...},
    "optimizer_state_dict": {...},
    "scheduler_state_dict": {...},
    "extras": {"best_acc": float}
}
```

### 预期结果

在 ImageNet-1K 上，预训练 100 epoch 后 Top-1 验证精度通常在 **78–82%** 之间（取决于 GPU 数量和批大小）。

---

## Stage 2：概念发现（Discover）

### 目标

使用预训练好的骨干网络提取图像特征，然后运行 ASEC 两阶段聚类，建立概念中心数据库。

这个阶段**不涉及梯度更新**，只是特征提取 + 聚类。

### 运行发现

```bash
conceptvit train discover \
    --checkpoint checkpoints/pretrain/best.pth \
    --data /datasets/imagenet \
    --num-concepts 128 \
    --output concepts/asec_128.pkl
```

**参数说明**：

| 参数 | 说明 | 建议值 |
|------|------|--------|
| `--num-concepts` | 要发现的概念数 C | 64–256（越多越细粒度，训练越慢）|
| `--checkpoint` | Stage 1 的输出 | `checkpoints/pretrain/best.pth` |

### 选择合适的概念数量

| 数据集规模 | 推荐 `--num-concepts` |
|-----------|----------------------|
| 小型（<100 类）| 32–64 |
| 中型（100–1000 类）| 64–128 |
| 大型（ImageNet-1K）| 128–256 |

> 概念数太少：专家无法覆盖足够多的视觉模式；太多：训练时间剧增，且专家可能退化。

### 输出格式

```python
# concepts/asec_128.pkl 的内容（通过 pickle 序列化）
{
    "centers": torch.Tensor  # shape [C, D]，概念中心矩阵
    "assignments": torch.Tensor  # shape [N_total]，每张训练图片的概念分配
    "concept_stats": dict  # 每个概念的统计信息（大小、密度等）
}
```

---

## Stage 3：专家专化（Specialize）

### 目标

初始化 ExpertPool 和 ConceptRouter，基于 Stage 2 的软切片分配，为每个概念分别训练专属专家网络。

每个专家只在被路由到它的 patch 子集上训练，实现"分而治之"的专业化。

### 运行专化

```bash
conceptvit train specialize \
    --concept-db concepts/asec_128.pkl \
    --config configs/train/specialize.yaml \
    --data /datasets/imagenet \
    --output checkpoints/specialize
```

### 专化配置

```yaml
# configs/train/specialize.yaml
epochs: 50
batch_size: 128
lr: 5e-4                  # 比预训练低，专家更快收敛
weight_decay: 0.01
freeze_backbone: true     # 专化阶段通常冻结骨干，只训练 router + experts
load_balance_coeff: 0.01  # 开启负载均衡损失，防止专家崩塌
```

### 负载均衡监控

专化阶段的关键指标是**专家利用率均匀性**。如果某个专家承担了 80% 的路由，说明 `load_balance_coeff` 需要增大：

```bash
# 训练日志中查找类似内容：
# epoch 10: lb_loss=0.023, expert_util=[0.081, 0.079, 0.082, ...]
# 理想：每个专家约 1/C ≈ 0.0078（128 个概念时）
```

### 从检查点恢复

```bash
conceptvit train specialize \
    --concept-db concepts/asec_128.pkl \
    --config configs/train/specialize.yaml \
    --data /datasets/imagenet \
    --output checkpoints/specialize \
    --resume checkpoints/specialize/
```

---

## Stage 4：任务微调（Finetune）

### 目标

在特定下游任务（如 ImageNet 分类、目标检测等）上端到端精调整个系统（骨干 + 路由器 + 专家）。

> **Stage 4 是可选的**。如果你的目标是在 ImageNet 上的通用分类，Stage 3 的输出已经足够。Stage 4 适合：
> - 迁移到新的目标域（如医学影像、卫星图像）
> - 在小数据集上快速适配
> - 特定下游任务的精度最大化

### 运行微调

```bash
conceptvit train finetune \
    --config configs/train/finetune.yaml \
    --data /datasets/imagenet \
    --resume checkpoints/specialize/ \
    --output checkpoints/finetune
```

### 微调配置

```yaml
# configs/train/finetune.yaml
epochs: 30               # 微调轮数通常较少
batch_size: 128
lr: 1e-4                 # 比专化更低，防止过拟合
weight_decay: 0.05
freeze_backbone: false   # 端到端解冻所有参数
```

### 迁移到新数据集

如果目标数据集与 ImageNet 差异较大（如医学影像）：

1. 修改 `configs/train/finetune.yaml` 中的 `data.train_root` 和 `data.val_root`
2. 降低学习率到 `5e-5` 或更小
3. 增加 `epochs` 到 50–100
4. 考虑冻结 `kimi` 和 `attnres`，只微调 `router` 和 `experts`

---

## 监控训练过程

### 使用 WandB（推荐）

```bash
# 先安装 wandb（make install 已包含）
wandb login
```

然后在配置中启用：

```yaml
# configs/train/pretrain.yaml
wandb:
  enabled: true
  project: "conceptvit-pretrain"
  entity: "your-wandb-username"
```

### 查看训练日志

```bash
# 实时查看最新日志
tail -f checkpoints/pretrain/train.log

# 关键指标：
# [epoch 10/100] train_loss=2.341 val_acc=52.3% lr=9.8e-4 throughput=1248 imgs/s
```

### 关键指标参考

| 阶段 | 关键指标 | 健康范围 |
|------|----------|----------|
| Pretrain | `val_acc`（Top-1）| 逐步上升，100 epoch ≥ 78% |
| Discover | 聚类惯性（inertia）| 随迭代降低，趋于收敛 |
| Specialize | `lb_loss`（负载均衡）| < 0.05 |
| Finetune | `val_acc` | 高于 Specialize 基线 |

---

## 检查点管理

### 清理旧检查点

```bash
# 保留每 10 epoch 一个检查点，删除其余的
ls checkpoints/pretrain/epoch_*.pth | \
    awk 'NR % 10 != 0' | xargs rm

# 始终保留 best.pth！
```

### 手动保存最佳检查点

```python
from conceptvit.utils.checkpoint import save_checkpoint

save_checkpoint({
    "epoch": current_epoch,
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "scheduler_state_dict": scheduler.state_dict(),
    "extras": {"best_acc": best_acc}
}, path="checkpoints/my_best.pth")
```

---

## 常见训练问题

### CUDA Out of Memory

```bash
# 减小 batch_size，或启用梯度检查点
# configs/train/pretrain.yaml
batch_size: 128   # 从 256 减到 128
```

### 训练 loss 不下降

检查：
1. 学习率是否合理（太大导致发散，太小导致收敛慢）
2. 是否使用混合精度（`amp: true`）
3. 梯度裁剪是否有效（log 中查看 `grad_norm`）

### 专家崩塌（所有路由到同一专家）

在 `specialize.yaml` 中增大负载均衡系数：

```yaml
load_balance_coeff: 0.05   # 从 0.01 增大
```

### 多 GPU 同步问题

确认使用 `torchrun` 而不是手动设置 `MASTER_ADDR`：
```bash
# 正确
torchrun --nproc_per_node=8 -m conceptvit.train.pretrain ...

# 不推荐（容易出问题）
MASTER_ADDR=localhost MASTER_PORT=12345 python -m torch.distributed.launch ...
```

---

## 完整训练脚本示例

将以上四阶段串联成一个 shell 脚本（适合长时间无人值守训练）：

```bash
#!/bin/bash
# full_train.sh
set -e  # 任何步骤失败立即停止

DATA=/datasets/imagenet
CONCEPTS=128

echo "=== Stage 1: Pretrain ==="
conceptvit train pretrain \
    --config configs/train/pretrain.yaml \
    --data $DATA \
    --output checkpoints/pretrain

echo "=== Stage 2: Discover ==="
conceptvit train discover \
    --checkpoint checkpoints/pretrain/best.pth \
    --data $DATA \
    --num-concepts $CONCEPTS \
    --output concepts/asec_${CONCEPTS}.pkl

echo "=== Stage 3: Specialize ==="
conceptvit train specialize \
    --concept-db concepts/asec_${CONCEPTS}.pkl \
    --config configs/train/specialize.yaml \
    --data $DATA \
    --output checkpoints/specialize

echo "=== Stage 4: Finetune ==="
conceptvit train finetune \
    --config configs/train/finetune.yaml \
    --data $DATA \
    --resume checkpoints/specialize/ \
    --output checkpoints/finetune

echo "=== 训练完成！最终模型：checkpoints/finetune/best.pth ==="
```

运行：
```bash
chmod +x full_train.sh
nohup ./full_train.sh > train_full.log 2>&1 &
```

---

## 下一步

训练完成后：

- **[部署指南](deployment.md)** — 将训练好的模型部署到生产环境
- **[ONNX 导出](../api-reference.md)** — 导出为 ONNX 格式用于跨框架推理
- **[性能基准](../api-reference.md)** — 运行延迟基准测试
