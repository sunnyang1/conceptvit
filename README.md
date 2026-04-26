# ConceptViT

> **概念感知动态路由视觉系统** — 结合稳定性评分、线性注意力与混合专家网络的工业级视觉 Transformer，支持边缘到云端三档部署。

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.1](https://img.shields.io/badge/pytorch-2.1.2-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-passing-brightgreen.svg)](tests/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

---

## 这是什么？为什么值得关注？

ConceptViT 解决了一个核心问题：**标准 ViT 处理所有 patch 一视同仁，既浪费算力，又无法建立高层语义概念**。

本系统通过三项创新组合解决这个问题：

1. **稳定性感知路由** — LaSt-ViT 为每个 patch 打稳定性分，只聚合信息丰富的 patch。
2. **亚二次方注意力** — Kimi Linear Attention 混合 KDA（线性）与完整 MLA，大幅降低长序列开销。
3. **概念专家网络** — 动态路由将 CLS token 匹配到最相关的概念专家，实现细粒度语义理解。

结果：在三档部署模式（`fast` / `balanced` / `deep`）下，你可以在树莓派到数据中心的任意硬件上运行同一套模型。

---

## 5 秒速览

```bash
pip install -e ".[wandb]"
python -c "import conceptvit; print(conceptvit.__version__)"  # → 0.1.0

# 启动推理服务
conceptvit serve start --config configs/deploy/edge.yaml
# → POST http://localhost:8000/predict
```

---

## 安装

### 先决条件

| 依赖 | 版本要求 |
|------|----------|
| Python | >= 3.9, < 3.12 |
| PyTorch | 2.1.2（CUDA 12.1 推荐） |
| CUDA | >= 12.1（GPU 推理必需） |

### 从源码安装（推荐开发者使用）

```bash
git clone https://github.com/conceptvit/conceptvit.git
cd conceptvit
make install          # 等价于 pip install -e ".[wandb]"
```

### Docker（生产环境推荐）

```bash
docker-compose up --build
# 服务暴露在 http://localhost:8000
```

基础镜像：`nvidia/cuda:12.1.0-devel-ubuntu22.04`

---

## 快速开始

### 验证安装

```bash
python -c "import conceptvit; print(conceptvit.__version__)"
# → 0.1.0
```

### 推理：单张图片（Python）

```python
import base64, requests

# 将图片编码为 base64
with open("my_image.jpg", "rb") as f:
    image_b64 = base64.b64encode(f.read()).decode()

# 调用推理服务
response = requests.post("http://localhost:8000/predict", json={
    "image": image_b64,
    "mode": "balanced"   # "fast" | "balanced" | "deep"
})

result = response.json()
print(result["concepts"])        # [{"id": 42, "weight": 0.731}, ...]
print(result["routing_weights"]) # [0.731, 0.269]
print(result["latency_ms"])      # 12.4
```

### 推理：批量图片

```python
images_b64 = [base64.b64encode(open(p, "rb").read()).decode() for p in image_paths]

response = requests.post("http://localhost:8000/batch", json={
    "images": images_b64,
    "mode": "fast"
})
# 返回每张图片对应的 PredictResponse 列表
```

### 四阶段训练（完整流程）

```bash
# Stage 1 — 预训练骨干网络
conceptvit train pretrain \
    --config configs/train/pretrain.yaml \
    --data /datasets/imagenet \
    --output checkpoints/pretrain

# Stage 2 — 概念发现（ASEC 聚类）
conceptvit train discover \
    --checkpoint checkpoints/pretrain/best.pth \
    --data /datasets/imagenet \
    --num-concepts 128 \
    --output concepts/asec_128.pkl

# Stage 3 — 专家专化
conceptvit train specialize \
    --concept-db concepts/asec_128.pkl \
    --config configs/train/specialize.yaml \
    --data /datasets/imagenet \
    --output checkpoints/specialize

# Stage 4 — 任务微调
conceptvit train finetune \
    --config configs/train/finetune.yaml \
    --data /datasets/imagenet \
    --resume checkpoints/specialize/ \
    --output checkpoints/finetune
```

---

## 架构概览

```
输入图像 [B, 3, 224, 224]
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│  LaSt-ViT 骨干                                               │
│  patch_embed → 12× ViT Block → stability_score [B, N]      │
│  selective_aggregate → CLS token [B, D]                     │
└────────────────────────┬────────────────────────────────────┘
                         │
    ┌────────────────────▼────────────────────┐
    │  Kimi Linear Attention                   │
    │  3× KDA Block (线性, O(N)) +             │
    │  1× Full MLA Block (完整, O(N²))        │
    └────────────────────┬────────────────────┘
                         │
    ┌────────────────────▼────────────────────┐
    │  ConceptRouter                           │
    │  cosine_similarity(CLS, concept_centers) │
    │  → Top-K experts {weights, indices}      │
    └──────┬────────────────────┬─────────────┘
           │                    │
    ┌──────▼──────┐    ┌────────▼────────┐
    │ ExpertPool  │    │  VisualEngram   │
    │ ExpertMLP / │    │  外部记忆查询   │
    │ ExpertTrans │    │  RaBitQ 量化    │
    └──────┬──────┘    └────────┬────────┘
           │                    │
    ┌──────▼────────────────────▼─────────┐
    │  qTTT Adapter（测试时自适应）        │
    │  + vRLM（deep 模式）                │
    └──────────────────┬──────────────────┘
                       ▼
              推理结果 JSON
```

### 部署模式对比

| 模式 | 启用组件 | 适用场景 | 延迟参考 |
|------|----------|----------|----------|
| `fast` | LaSt-ViT + KDA + Router | 边缘设备 / 实时流 | ~5ms |
| `balanced` | 全组件，qTTT steps=1，Engram 开 | 通用服务器 | ~20ms |
| `deep` | 全组件 + vRLM + 完整 qTTT | 高精度离线分析 | ~80ms |

---

## 项目结构

```
conceptvit/
├── cli.py                  # Click CLI 入口（train / serve 命令组）
├── version.py              # 版本号（单一来源）
├── conf/schema.py          # OmegaConf 结构化配置（ModelConfig 等）
├── models/
│   ├── base.py             # BaseModule 抽象接口
│   ├── lastvit.py          # LaSt-ViT + 稳定性评分
│   ├── kimi_linear.py      # 混合线性注意力（KDA + Full MLA）
│   ├── attnres.py          # 完整注意力残差（PseudoQuery）
│   ├── router.py           # ConceptRouter（Top-K + 负载均衡）
│   ├── experts.py          # ExpertPool（ExpertMLP + ExpertTransformer）
│   └── engram.py           # VisualEngram 外部记忆
├── core/
│   ├── stability.py        # 低通滤波 + 稳定性分数工具函数
│   ├── concepts.py         # ASEC 聚类 + 层次在线聚类
│   ├── slicer.py           # 软切片分配 + SliceSampler
│   ├── qttt.py             # QTTTAdapter 测试时训练
│   ├── rebitq.py           # RaBitQQuantizer INT8 量化
│   └── vrlm.py             # VisualRLM 沙箱程序生成执行
├── optim/
│   └── streaming_muon.py   # StreamingMuon 优化器（QR + Cholesky）
├── train/
│   ├── engine.py           # 混合精度训练引擎（AMP + DDP）
│   ├── pretrain.py         # Stage 1
│   ├── discover.py         # Stage 2
│   ├── specialize.py       # Stage 3
│   └── finetune.py         # Stage 4
├── serve/
│   ├── server.py           # FastAPI 服务器 + ConceptViTServer
│   └── batch.py            # 批量处理器（Engram 预取）
└── utils/
    ├── logging.py          # Rich 彩色日志
    └── checkpoint.py       # 原子 checkpoint 读写
```

---

## Makefile 速查

| 命令 | 作用 |
|------|------|
| `make install` | 安装开发依赖（editable + wandb） |
| `make test` | 运行所有测试 |
| `make serve` | 启动推理服务 |
| `make lint` | ruff + mypy 静态检查 |
| `make format` | black + ruff 格式化 |
| `make clean` | 清理构建/缓存文件 |

---

## 文档

| 文档 | 内容 |
|------|------|
| [架构深度解析](docs/architecture.md) | 各模块设计原理与数学公式 |
| [API 参考](docs/api-reference.md) | 完整 Python 类与方法说明 |
| [15 分钟快速上手教程](docs/tutorials/quickstart.md) | 从安装到第一次推理 |
| [训练指南](docs/guides/training.md) | 四阶段训练完整操作手册 |
| [部署指南](docs/guides/deployment.md) | 生产部署配置与调优 |
| [贡献指南](CONTRIBUTING.md) | 代码规范、文档标准、PR 流程 |

---

## 测试

```bash
make test
# 或
python -m pytest tests/ -v
```

| 测试文件 | 验证内容 |
|----------|----------|
| `test_install.py` | 包导入 + 版本号 |
| `test_lastvit_forward.py` | 输出形状、稳定性分数范围 `(0,1]` |
| `test_kimi_linear.py` | KDA FLOPs 随序列长度线性增长（误差 <5%） |
| `test_router.py` | Top-K 无重复、负载均衡方差 <0.3 |
| `test_engram_io.py` | 写入→查询往返一致，量化误差 <1% |

---

## ONNX 导出与基准测试

```bash
# 导出 ONNX（支持动态 batch）
python scripts/export_onnx.py --checkpoint checkpoints/finetune/best.pth --img-size 224

# 延迟基准测试（输出 P50/P95/P99 + 吞吐量 markdown 表格）
python scripts/benchmark_latency.py --config configs/deploy/edge.yaml --num-runs 100
```

---

## 贡献

欢迎 PR！请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md)。

核心原则：
- 代码随文档一起提交 — 没有文档的 PR 不完整
- 每个破坏性变更必须附迁移说明
- 所有公开函数必须有类型注解和 NumPy 风格 docstring

---

## 许可证

MIT © ConceptViT Contributors
