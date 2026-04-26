# 快速上手教程：从零到第一次推理

**完成本教程后，你将拥有**：一个本地运行的 ConceptViT 推理服务，能对真实图像返回概念检测结果。

**预计时间**：15 分钟

**你将学到**：
- 安装 ConceptViT 开发环境
- 理解三种部署模式的区别
- 发送推理请求并解读响应
- 常见问题排查

**先决条件**：

- [ ] Python 3.9–3.11 已安装（`python --version`）
- [ ] Git 已安装
- [ ] （可选）NVIDIA GPU + CUDA 12.1（无 GPU 也可运行，速度较慢）

---

## 步骤 1：克隆并安装

首先克隆仓库并以开发模式安装。开发模式（`-e`）意味着你对代码的修改会立即生效，无需重新安装。

```bash
git clone https://github.com/conceptvit/conceptvit.git
cd conceptvit
```

安装依赖（建议在虚拟环境中操作）：

```bash
# 创建并激活虚拟环境（推荐）
python -m venv .venv
source .venv/bin/activate      # Linux/macOS
# .venv\Scripts\activate       # Windows

# 安装
make install
# 等价于：pip install -e ".[wandb]"
```

**验证安装**：

```bash
python -c "import conceptvit; print(conceptvit.__version__)"
```

你应该看到：
```
0.1.0
```

如果看到 `ModuleNotFoundError`，确认你在正确的虚拟环境中，并且 `make install` 没有报错。

---

## 步骤 2：了解配置文件

启动服务前，先看一下默认的部署配置：

```bash
cat configs/deploy/edge.yaml
```

你会看到类似这样的内容：

```yaml
mode: balanced          # 部署模式：fast | balanced | deep
host: 0.0.0.0
port: 8000
workers: 1
qttt_steps: 1           # 测试时自适应步数
enable_engram: true     # 是否启用外部视觉记忆
enable_vrlm: false      # 是否启用可编程推理（deep 模式）
max_batch_size: 32
timeout: 30.0
model_checkpoint: null  # 检查点路径，null 表示随机初始化（演示用）
```

**三种模式的取舍**：

| 模式 | 速度 | 精度 | 适合场景 |
|------|------|------|----------|
| `fast` | 最快（~5ms） | 基础 | 边缘设备、实时流 |
| `balanced` | 中等（~20ms） | 均衡 | 通用服务器 |
| `deep` | 最慢（~80ms） | 最高 | 离线高精度分析 |

> **此教程使用 `balanced` 模式**（配置默认值）。

---

## 步骤 3：启动推理服务

```bash
conceptvit serve start --config configs/deploy/edge.yaml
```

你应该看到类似这样的启动日志：

```
INFO:     Started server process [12345]
INFO:     Waiting for application startup.
WARNING   No checkpoint loaded (path=None). Model runs with random init.
INFO:     ConceptViT server ready (mode=balanced)
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

> **注意**：`WARNING: No checkpoint loaded` 是正常的——我们没有提供训练好的权重，模型使用随机初始化，因此输出的概念 ID 没有语义含义，但服务功能完整，适合验证流程。

现在服务运行在 http://localhost:8000，**保持这个终端窗口开着**。

---

## 步骤 4：发送第一次推理请求

**打开新的终端窗口**，然后创建一个简单的测试脚本：

```python
# test_predict.py
import base64
import requests
from pathlib import Path

# ——— 方法 A：使用本地图片 ———
# 把这里换成你电脑上任意一张图片的路径
image_path = "/path/to/your/image.jpg"

with open(image_path, "rb") as f:
    image_b64 = base64.b64encode(f.read()).decode("utf-8")

# ——— 方法 B：如果没有图片，生成一张占位图 ———
# 取消注释以下代码来使用随机测试图：
# from PIL import Image
# import io, numpy as np
# arr = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
# img = Image.fromarray(arr)
# buf = io.BytesIO()
# img.save(buf, format="JPEG")
# image_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

# 发送推理请求
response = requests.post(
    "http://localhost:8000/predict",
    json={
        "image": image_b64,
        "mode": "balanced"  # 或 "fast" / "deep"
    }
)

# 检查响应
if response.status_code == 200:
    result = response.json()
    print("✅ 推理成功！")
    print(f"检测到的概念: {result['concepts']}")
    print(f"路由权重: {result['routing_weights']}")
    print(f"服务延迟: {result['latency_ms']} ms")
    print(f"使用模式: {result['mode']}")
else:
    print(f"❌ 错误 {response.status_code}: {response.json()}")
```

运行：

```bash
pip install requests pillow  # 如果没安装
python test_predict.py
```

**期望输出**：

```
✅ 推理成功！
检测到的概念: [{"id": 42, "weight": 0.731}, {"id": 17, "weight": 0.269}]
路由权重: [0.731, 0.269]
服务延迟: 18.4 ms
使用模式: balanced
```

> 由于使用随机初始化，`id` 是随机的，没有具体含义。使用训练好的权重后，每个 `id` 对应一个真实学到的视觉概念（如"毛发纹理"、"圆形轮廓"等）。

---

## 步骤 5：解读响应格式

```json
{
    "concepts": [
        {"id": 42, "weight": 0.731},
        {"id": 17, "weight": 0.269}
    ],
    "routing_weights": [0.731, 0.269],
    "latency_ms": 18.4,
    "mode": "balanced"
}
```

| 字段 | 含义 |
|------|------|
| `concepts` | 激活的概念列表（默认 top-2）；`id` 是概念索引，`weight` 是路由权重（两者之和为 1）|
| `routing_weights` | 同上，原始浮点列表格式 |
| `latency_ms` | 服务器端端到端延迟，不含网络传输时间 |
| `mode` | 实际使用的部署模式 |

在 `balanced` 和 `deep` 模式下，响应还可能包含：

| 字段 | 出现条件 | 含义 |
|------|----------|------|
| `engram_matches` | `enable_engram: true` | Engram 查询命中的记忆条目 |
| `vrlm` | `enable_vrlm: true`（deep 模式）| vRLM 沙箱程序的执行结果 |

---

## 步骤 6：批量推理

对多张图片推理，使用 `/batch` 端点效率更高（Engram 预取 + 专家并行）：

```python
# 准备多张图片
image_paths = ["img1.jpg", "img2.jpg", "img3.jpg"]
images_b64 = []
for path in image_paths:
    with open(path, "rb") as f:
        images_b64.append(base64.b64encode(f.read()).decode())

# 批量推理
response = requests.post(
    "http://localhost:8000/batch",
    json={
        "images": images_b64,
        "mode": "fast"   # 批量推理常用 fast 模式
    }
)

results = response.json()
for i, r in enumerate(results):
    print(f"图片 {i+1}: 概念={r['concepts']}, 延迟={r['latency_ms']}ms")
```

> 批量接口返回的 `latency_ms` 是总延迟均摊到每张图片的值，实际单张处理时间更短。

---

## 步骤 7：查看 API 交互文档

FastAPI 自动生成交互式 API 文档。服务运行时在浏览器打开：

```
http://localhost:8000/docs
```

你可以在这里直接测试 `/predict` 和 `/batch` 端点，无需写代码。

---

## 常见问题

### `Connection refused` 或服务没有响应

确认服务已启动并在监听：
```bash
curl http://localhost:8000/docs
# 应该返回 HTML
```

如果端口被占用：
```bash
# 查找占用 8000 端口的进程
lsof -i :8000
# 或者改用其他端口
conceptvit serve start --config configs/deploy/edge.yaml --port 8080
```

### `Invalid base64 string` 错误

base64 字符串必须是标准编码，不能包含换行符：
```python
# 确保使用 .decode("utf-8") 而不是 .decode()
image_b64 = base64.b64encode(f.read()).decode("utf-8")
```

### 启动时 `ModuleNotFoundError: No module named 'conceptvit'`

检查虚拟环境是否正确激活，以及 `pip install -e .` 是否成功：
```bash
pip show conceptvit
# 应该显示包信息
```

### 延迟非常高（>500ms）

没有 GPU 时，模型在 CPU 上运行，延迟会显著增加。切换到 `fast` 模式：
```bash
# 修改 configs/deploy/edge.yaml 中的 mode: fast
# 或在请求中指定：
requests.post("...", json={"image": ..., "mode": "fast"})
```

---

## 下一步

恭喜！你已经完成了 ConceptViT 的第一次推理。

接下来可以：

- **[四阶段训练指南](../guides/training.md)** — 用自己的数据集从头训练模型
- **[部署配置指南](../guides/deployment.md)** — 生产环境调优（Docker、HTTPS、负载均衡）
- **[架构解析](../architecture.md)** — 理解每个组件的设计原理
- **[API 参考](../api-reference.md)** — 直接调用 Python 接口而不通过 HTTP

如果需要使用训练好的权重，在配置文件中设置：
```yaml
model_checkpoint: /path/to/your/checkpoint.pth
```
