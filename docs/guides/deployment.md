# 部署指南：生产环境配置与调优

本指南涵盖将 ConceptViT 从开发环境部署到生产环境的所有关键决策和配置。

**先决条件**：

- [ ] 训练好的检查点（参见 [训练指南](training.md)）
- [ ] Docker 和 docker-compose（生产部署推荐）
- [ ] 目标硬件的 CUDA 版本信息（GPU 部署）

---

## 部署模式选择

在部署之前，选择正确的模式是最重要的决策：

| 模式 | 启用组件 | 延迟参考 | 内存占用 | 推荐场景 |
|------|----------|----------|----------|----------|
| `fast` | LaSt-ViT + KDA + Router | ~5ms | ~2GB | 实时流、边缘设备、IoT |
| `balanced` | 全组件（AttnRes + Expert + Engram）+ qTTT×1 | ~20ms | ~6GB | 通用在线服务 |
| `deep` | 全组件 + vRLM + qTTT×3 | ~80ms | ~8GB | 离线精度优先分析 |

> **不确定选哪个？选 `balanced`。** 它在精度和性能之间取得最好的平衡，是大多数场景的合理默认值。

---

## 配置文件详解

### edge.yaml 完整参数

```yaml
# configs/deploy/edge.yaml

# --- 推理模式 ---
mode: balanced         # "fast" | "balanced" | "deep"

# --- 服务器设置 ---
host: 0.0.0.0          # 监听地址（生产环境通常 0.0.0.0）
port: 8000
workers: 1             # Uvicorn worker 数量（CPU 密集时 = CPU 核数，GPU 服务通常 = 1）

# --- 组件开关 ---
qttt_steps: 1          # qTTT 步数（fast: 0, balanced: 1, deep: 3）
enable_engram: true    # 外部视觉记忆（显著提升精度，代价是额外内存）
enable_vrlm: false     # 可编程推理（仅 deep 模式有效）

# --- 批处理 ---
max_batch_size: 32     # /batch 端点的最大图片数
timeout: 30.0          # 请求超时（秒）

# --- 模型 ---
model_checkpoint: /checkpoints/finetune/best.pth   # 必须是绝对路径
```

### 为不同场景创建配置变体

```bash
# 复制并修改
cp configs/deploy/edge.yaml configs/deploy/production.yaml
cp configs/deploy/edge.yaml configs/deploy/fast_edge.yaml
```

```yaml
# configs/deploy/fast_edge.yaml（边缘设备）
mode: fast
enable_engram: false   # 关闭 Engram 节省内存
qttt_steps: 0
workers: 1
max_batch_size: 8
```

```yaml
# configs/deploy/production.yaml（生产服务器）
mode: balanced
enable_engram: true
qttt_steps: 1
workers: 4             # 4 核 CPU 时
max_batch_size: 64
timeout: 60.0
model_checkpoint: /app/checkpoints/best.pth
```

---

## 方式一：直接启动（开发 / 测试环境）

```bash
conceptvit serve start --config configs/deploy/edge.yaml

# 覆盖配置中的 host 和 port：
conceptvit serve start --config configs/deploy/edge.yaml \
    --host 127.0.0.1 --port 9000
```

环境变量方式（适合 CI/CD 环境）：

```bash
export CONCEPTVIT_CONFIG=/path/to/configs/deploy/production.yaml
uvicorn conceptvit.serve.server:app --host 0.0.0.0 --port 8000
```

---

## 方式二：Docker（生产推荐）

### 构建镜像

```bash
docker-compose build
```

默认 `Dockerfile` 基于 `nvidia/cuda:12.1.0-devel-ubuntu22.04`，已包含所有依赖。

### 自定义 docker-compose.yml

```yaml
# docker-compose.yml
version: "3.8"

services:
  conceptvit-server:
    build: .
    ports:
      - "8000:8000"
    environment:
      - CONCEPTVIT_CONFIG=/app/configs/deploy/production.yaml
      # NVIDIA GPU
      - NVIDIA_VISIBLE_DEVICES=0  # 使用 GPU 0，或 "all"
    volumes:
      - ./configs:/app/configs:ro          # 配置文件（只读）
      - ./checkpoints:/app/checkpoints:ro  # 检查点（只读）
      # 可选：持久化 Engram 记忆
      - engram_data:/app/data/engram
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/docs"]
      interval: 30s
      timeout: 10s
      retries: 3

volumes:
  engram_data:
```

### 启动服务

```bash
# 前台启动（查看日志）
docker-compose up

# 后台启动
docker-compose up -d

# 查看日志
docker-compose logs -f conceptvit-server

# 停止
docker-compose down
```

### 验证服务正常

```bash
curl http://localhost:8000/docs
# 应该返回 200 状态码和 HTML
```

---

## 方式三：ONNX 导出（跨平台/边缘部署）

当需要在非 PyTorch 环境（移动端、TensorRT、ONNX Runtime）运行时，导出 ONNX：

```bash
python scripts/export_onnx.py \
    --checkpoint checkpoints/finetune/best.pth \
    --img-size 224 \
    --output-path model.onnx
```

导出后验证：

```bash
python -c "
import onnxruntime as ort
import numpy as np

session = ort.InferenceSession('model.onnx')
dummy = np.random.randn(1, 3, 224, 224).astype(np.float32)
result = session.run(None, {'x': dummy})
print('ONNX inference OK, output shapes:', [r.shape for r in result])
"
```

### TensorRT 加速（NVIDIA GPU）

```bash
# 从 ONNX 转换为 TensorRT engine（需要 TensorRT 8+）
trtexec \
    --onnx=model.onnx \
    --saveEngine=model_trt.engine \
    --fp16 \
    --workspace=4096
```

---

## 性能调优

### 基准测试

在调优前先建立性能基线：

```bash
python scripts/benchmark_latency.py \
    --config configs/deploy/edge.yaml \
    --num-runs 100
```

输出示例：

```markdown
| Mode     | P50 (ms) | P95 (ms) | P99 (ms) | Throughput (imgs/s) |
|----------|----------|----------|----------|---------------------|
| fast     | 4.8      | 6.2      | 7.1      | 195.3               |
| balanced | 19.4     | 24.7     | 28.1     | 48.2                |
| deep     | 78.6     | 95.3     | 112.4    | 11.8                |
```

### GPU 利用率优化

```bash
# 实时监控 GPU 利用率
watch -n 1 nvidia-smi

# 理想：GPU 利用率 > 80%
# 如果利用率低，增大 max_batch_size
```

```yaml
# configs/deploy/production.yaml
max_batch_size: 64   # 增大批大小提高 GPU 利用率
```

### 混合精度推理

推理时使用 FP16 可以减少约 40% 内存占用，并在现代 GPU 上提速 1.5–2x：

在 `_InferenceModel` 初始化后调用：

```python
model = model.half()  # 转换为 FP16
# 或使用 torch.compile（PyTorch 2.0+）
model = torch.compile(model)
```

> **注意**：FP16 推理需要在实际场景中验证精度是否符合要求。

### Engram 量化

在高频推理后，对 Engram 进行 INT8 量化以节省内存：

```python
# 在服务启动后或定期调用
server.model.engram.compact_quantize()
# 内存减少约 75%，查询精度误差 < 1%
```

---

## 安全配置

### 不要将服务直接暴露到公网

使用反向代理（Nginx / Caddy）：

```nginx
# /etc/nginx/conf.d/conceptvit.conf
upstream conceptvit {
    server 127.0.0.1:8000;
}

server {
    listen 443 ssl;
    server_name api.yourdomain.com;

    ssl_certificate /etc/ssl/certs/your_cert.pem;
    ssl_certificate_key /etc/ssl/private/your_key.pem;

    # 限制请求体大小（防止超大 base64 图像）
    client_max_body_size 10m;

    # 限速（每 IP 每秒 10 请求）
    limit_req_zone $binary_remote_addr zone=conceptvit:10m rate=10r/s;
    limit_req zone=conceptvit burst=20 nodelay;

    location / {
        proxy_pass http://conceptvit;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_read_timeout 60s;
    }
}
```

### vRLM 安全注意事项

`VisualRLM` 在沙箱中执行生成的 Python 代码，安全约束已内置：

- **白名单函数**：只有 `sub_vit`, `engram_query`, `route`, `qttt_adapt` 可被调用
- **递归深度限制**：`max_depth=3`
- **执行超时**：每步 5 秒

在生产环境中，如果不需要 vRLM 功能，在配置中明确禁用：

```yaml
enable_vrlm: false
```

---

## 健康检查与监控

### FastAPI 健康端点

FastAPI 的 `/docs` 端点可用于健康检查。你也可以在 `server.py` 中添加专用的 `/health` 端点：

```python
@app.get("/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "mode": _server.cfg.deploy.mode if _server else "uninitialized",
        "device": str(_server.device) if _server else "unknown"
    }
```

### Prometheus 指标（可选）

安装 `prometheus-fastapi-instrumentator`：

```bash
pip install prometheus-fastapi-instrumentator
```

```python
# 在 server.py 的 FastAPI app 初始化后添加
from prometheus_fastapi_instrumentator import Instrumentator
Instrumentator().instrument(app).expose(app)
```

指标暴露在 `http://localhost:8000/metrics`。

---

## 常见部署问题

### 服务启动后立即退出

检查配置文件路径是否正确：

```bash
# 用绝对路径确认
conceptvit serve start --config $(pwd)/configs/deploy/edge.yaml
```

### GPU 内存不足（OOM）

减小批大小或切换到 `fast` 模式：

```yaml
mode: fast
max_batch_size: 8
enable_engram: false
```

### Docker 内找不到 GPU

确认安装了 `nvidia-container-toolkit`：

```bash
# Ubuntu
sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker

# 测试
docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi
```

### 推理延迟不稳定（高方差）

原因通常是 Engram 的 LRU 淘汰触发了大量内存分配。解决方案：

1. 增大 `max_entries`（如果内存充足）
2. 在低峰期定期调用 `engram.gc()` 和 `engram.compact_quantize()`

---

## 下一步

- **[API 参考](../api-reference.md)** — 详细的 Python 接口文档
- **[架构解析](../architecture.md)** — 深入理解各组件设计原理
- **[贡献指南](../../CONTRIBUTING.md)** — 参与 ConceptViT 开发
