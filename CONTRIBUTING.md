# 贡献指南

感谢你考虑为 ConceptViT 做出贡献！本指南说明我们对代码质量、文档标准和 PR 流程的期望。

---

## 目录

1. [准备开发环境](#1-准备开发环境)
2. [代码规范](#2-代码规范)
3. [文档规范](#3-文档规范)
4. [测试要求](#4-测试要求)
5. [PR 流程](#5-pr-流程)
6. [质量门（Quality Gates）](#6-质量门quality-gates)
7. [文档贡献](#7-文档贡献)
8. [常见问题](#8-常见问题)

---

## 1. 准备开发环境

```bash
git clone https://github.com/conceptvit/conceptvit.git
cd conceptvit

# 创建虚拟环境
python -m venv .venv
source .venv/bin/activate

# 安装含开发工具的完整依赖
make install
pip install black ruff mypy pytest-cov
```

验证工具链：

```bash
black --version   # ≥ 23.0
ruff --version    # ≥ 0.1.0
mypy --version    # ≥ 1.0.0
pytest --version  # ≥ 7.0
```

---

## 2. 代码规范

### 必须遵守的规则

#### 文件头部

每个 Python 文件必须以以下语句开头：

```python
from __future__ import annotations
```

这确保字符串形式的类型注解在 Python 3.9 上也能正常工作。

#### 类型注解

**所有公开函数必须有完整的类型注解**，这是强制要求（mypy 会检查）。

```python
# ✅ 正确
def compute_stability(
    features: torch.Tensor,
    tau: float = 1.0
) -> torch.Tensor:
    ...

# ❌ 错误——缺少类型注解
def compute_stability(features, tau=1.0):
    ...
```

使用 PEP 585 / PEP 604 风格（Python 3.9+ 原生类型）：

```python
# ✅ 正确
def foo(x: list[int], y: dict[str, float]) -> tuple[int, str]: ...
def bar(x: str | None) -> str | None: ...

# ❌ 错误——过时的 typing 模块写法
from typing import List, Dict, Tuple, Optional
def foo(x: List[int], y: Dict[str, float]) -> Tuple[int, str]: ...
def bar(x: Optional[str]) -> Optional[str]: ...
```

#### Docstrings

使用 **NumPy 风格** docstring，并明确列出 `Parameters` 和 `Returns`：

```python
def route(
    cls: torch.Tensor,
    concept_centers: torch.Tensor,
    k: int | None = None,
    capacity_factor: float = 1.25,
) -> dict[str, torch.Tensor]:
    """Route each sample to its top-k concepts.

    In training mode a Gumbel-Softmax sample is drawn for
    differentiability. In eval mode a deterministic Top-K is used.

    Parameters
    ----------
    cls:
        Input feature of shape ``[B, D]``.
    concept_centers:
        Concept centroids of shape ``[C, D]``.
    k:
        Number of experts to select. Defaults to ``self.top_k``.
    capacity_factor:
        Multiplier for per-expert capacity computation.

    Returns
    -------
    dict[str, torch.Tensor]
        Dictionary with keys ``"weights"``, ``"expert_indices"``,
        ``"overflow_mask"``.
    """
```

注意：
- 内联代码使用双反引号：`` ``torch.Tensor`` ``
- 张量形状写在 docstring 中：`` ``[B, N, D]`` ``
- 注意事项用 `Notes` 或 `Raises` 小节说明

#### 禁止的写法

```python
# ❌ 禁止：代码中的 TODO/FIXME/pass 占位符
def specialize(self) -> None:
    pass  # TODO: implement

# ❌ 禁止：硬编码路径和超参数
EMBED_DIM = 768            # 必须从 OmegaConf 配置读取
PATH = "/datasets/imagenet"

# ❌ 禁止：在 nn.Module 中用 list/dict 存 Tensor
class MyModule(nn.Module):
    def __init__(self):
        self.tensors = [torch.zeros(10)]       # 错误
        self.params = {"weight": torch.ones(10)}  # 错误
        # 正确写法：
        self.tensors = nn.ParameterList([nn.Parameter(torch.zeros(10))])
        self.register_buffer("weight", torch.ones(10))
```

### 格式化

提交前运行：

```bash
make format
# 等价于：
# black conceptvit/ tests/ （line-length=100）
# ruff format conceptvit/ tests/
```

### Linting

```bash
make lint
# 等价于：
# ruff check conceptvit/ tests/
# mypy conceptvit/
```

**所有 lint 错误必须在 PR 中修复**，不允许使用 `# noqa` 绕过（除非有充分理由并在注释中说明）。

---

## 3. 文档规范

### 核心原则

1. **代码和文档在同一 PR 中提交** — 没有文档的功能是不完整的功能
2. **代码示例必须能运行** — 提交前在干净环境中测试每个代码片段
3. **每个文档独立存在** — 不依赖读者知道其他文档的内容（或显式链接先决条件）
4. **使用第二人称** — "你安装包" 而非 "包由用户安装"
5. **结果优先** — 每个文档开头说明读者完成后将得到什么

### 文档类型与放置位置

| 文档类型 | 目录 | 用途 |
|----------|------|------|
| 教程（Tutorial）| `docs/tutorials/` | 学习导向，引导读者完成特定目标 |
| 操作指南（How-to）| `docs/guides/` | 任务导向，解决具体问题 |
| 概念解析（Explanation）| `docs/architecture.md` | 理解导向，解释为什么 |
| API 参考（Reference）| `docs/api-reference.md` | 信息导向，查阅具体 API |

**这四种类型不要混合在一个文档中**。如果你发现一个文档既在教学又在列举参数，应当拆分。

### 添加新文档

1. 根据文档类型选择正确目录
2. 文件命名：小写、连字符分隔，如 `custom-dataset.md`
3. 在 `docs/` 目录根部（或 `README.md` 的文档表格中）添加链接
4. 遵循现有文档的结构模板

### 更新现有文档

- 修改功能时，**必须**同步更新对应文档
- 废弃 API 时，在文档中标注废弃信息，不要删除
- 重大破坏性变更：在文档中添加迁移说明

---

## 4. 测试要求

### 测试覆盖率期望

- 新功能：**必须**附带测试
- Bug 修复：**必须**附带复现 bug 的测试（确保 bug 不再复现）
- 代码重构：**不得**降低现有测试覆盖率

### 编写测试

测试放在 `tests/` 目录，文件名 `test_*.py`：

```python
# tests/test_your_feature.py
from __future__ import annotations

import torch
import pytest

from conceptvit.models.router import ConceptRouter


@pytest.fixture
def router() -> ConceptRouter:
    """Create a router for testing."""
    return ConceptRouter(dim=64, num_concepts=16, top_k=2)


def test_route_output_keys(router: ConceptRouter) -> None:
    """route() should return dict with correct keys."""
    cls = torch.randn(4, 64)
    centers = torch.randn(16, 64)

    result = router.route(cls, centers)

    assert set(result.keys()) == {"weights", "expert_indices", "overflow_mask"}


def test_route_expert_indices_unique(router: ConceptRouter) -> None:
    """Each sample should have unique expert indices."""
    cls = torch.randn(4, 64)
    centers = torch.randn(16, 64)

    result = router.route(cls, centers)
    indices = result["expert_indices"]  # [B, K]

    for b in range(indices.size(0)):
        assert len(set(indices[b].tolist())) == router.top_k, \
            f"Sample {b} has duplicate expert indices"
```

运行测试：

```bash
make test
# 或指定测试文件：
python -m pytest tests/test_your_feature.py -v
```

### 使用现有 fixtures

`tests/conftest.py` 提供了以下 fixture（`session` 级别，不重复初始化）：

| Fixture | 返回值 | 说明 |
|---------|--------|------|
| `device` | `torch.device` | CUDA（如果可用）或 CPU |
| `dummy_image` | `torch.Tensor` 形状 `[2, 3, 224, 224]` | 随机测试图像 |
| `model_config` | `OmegaConf DictConfig` | 加载自 `configs/model/lastvit_base.yaml` |

---

## 5. PR 流程

### 提交前检查清单

```bash
# 1. 格式化代码
make format

# 2. 运行 lint
make lint

# 3. 运行测试
make test

# 4. 确认没有 TODO/FIXME/pass 占位符
grep -r "TODO\|FIXME" conceptvit/ && echo "发现未完成项目！" || echo "OK"
```

### 提交信息格式

使用约定式提交（Conventional Commits）：

```
<type>(<scope>): <subject>

[body]

[footer]
```

**类型**：

| 类型 | 用途 |
|------|------|
| `feat` | 新功能 |
| `fix` | Bug 修复 |
| `docs` | 文档变更（仅文档）|
| `refactor` | 重构（不影响功能）|
| `test` | 添加/修改测试 |
| `perf` | 性能优化 |
| `chore` | 构建/工具变更 |

**示例**：

```
feat(router): add temperature annealing for training stability

The routing temperature now decays linearly from 0.5 to 0.1 over
the first 10 epochs, improving early training stability.

Closes #42
```

```
docs(api): add RaBitQQuantizer parameter table

Added missing parameter descriptions and return value format
for quantize_vectors() and estimate_distance().
```

### PR 描述模板

```markdown
## 变更内容

简要描述做了什么以及为什么这样做。

## 变更类型

- [ ] Bug 修复
- [ ] 新功能
- [ ] 破坏性变更（需要迁移说明）
- [ ] 文档更新

## 测试

描述如何验证这个变更，或者新增了哪些测试。

## 文档更新

- [ ] 已更新相关 docstring
- [ ] 已更新 docs/ 中对应文档
- [ ] 如果是破坏性变更，已添加迁移说明

## 检查清单

- [ ] `make format` 通过
- [ ] `make lint` 通过（零错误）
- [ ] `make test` 通过
- [ ] 代码中无 TODO/FIXME/pass 占位符
- [ ] 所有新的公开函数有类型注解和 docstring
```

### 代码审查要点

审查者会检查：

1. **正确性**：逻辑是否正确，边界情况是否处理
2. **类型安全**：mypy 是否通过，类型注解是否准确
3. **文档质量**：docstring 是否完整，文档是否同步更新
4. **测试覆盖**：新功能是否有足够的测试
5. **代码风格**：是否符合项目约定
6. **配置原则**：是否有硬编码值

---

## 6. 质量门（Quality Gates）

以下条件**任意一条不满足，PR 不予合并**：

| 门禁 | 说明 |
|------|------|
| 无 TODO/FIXME/pass | 代码中不能有未完成的占位符 |
| 类型注解完整 | 所有公开函数有完整类型注解，mypy 无错误 |
| 无硬编码 | 所有路径和超参数通过 OmegaConf 读取 |
| 无裸 Tensor 存储 | nn.Module 中不使用 list/dict 存放 Tensor |
| 测试通过 | `make test` 全部通过 |
| 文档同步 | 功能变更同步更新 API 参考和相关指南 |

---

## 7. 文档贡献

如果你只想修复文档错误或改进说明（不涉及代码变更），流程更简单：

1. Fork 仓库
2. 修改对应的 `.md` 文件
3. 确认代码示例能运行（如有）
4. 提交 PR，类型标记为 `docs`

文档 PR 的审查周期目标：**≤ 2 个工作日**。

### 文档审查标准

- 代码示例是否可执行？
- 技术内容是否准确？
- 语言是否清晰（无歧义，无假设读者已知的隐含上下文）？
- 是否与现有文档风格一致？

---

## 8. 常见问题

### `mypy` 报错 `Cannot find implementation or library stub for module named 'conceptvit'`

确认以开发模式安装：

```bash
pip install -e ".[wandb]"
```

### `ruff check` 报 `E501 Line too long`

Black 配置的行长是 100，确认 `pyproject.toml` 中配置正确：

```toml
[tool.black]
line-length = 100
```

### 测试失败：`CUDA unavailable`

大多数测试设计为在 CPU 上也能通过。使用 `conftest.py` 提供的 `device` fixture，它会自动选择 CPU：

```python
def test_my_feature(device: torch.device) -> None:
    model = MyModel().to(device)
    ...
```

### 我想添加新的核心算法，应该放在哪？

- **新的模型组件**（如新的注意力机制）：`conceptvit/models/`，继承 `BaseModule`
- **纯函数工具**（如新的聚类算法）：`conceptvit/core/`
- **训练策略**（如新的损失函数）：`conceptvit/train/`
- **优化器**：`conceptvit/optim/`

---

感谢你的贡献！如有疑问，请在 GitHub Issues 中提问，或在 PR 中 @mention 维护者。
