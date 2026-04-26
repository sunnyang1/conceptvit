# ConceptViT Technical Specification

## 1. Overview
落地"概念感知动态路由视觉系统"为可安装、可训练、可推理、可部署的工业级 Python 产品。

## 2. Dependencies
- Python >= 3.9, < 3.12
- PyTorch == 2.1.2 (cuda 12.1)
- click>=8.0, rich>=13.0, omegaconf>=2.3, hydra-core>=1.3, einops>=0.7, timm>=0.9, pytest>=7.0, fastapi>=0.104, uvicorn>=0.24, onnx>=1.15, onnxruntime>=1.16, pyyaml, numpy, pillow, tqdm, wandb (optional)
- Package name: `conceptvit`, CLI entry: `conceptvit`

## 3. Directory Structure

```
/mnt/agents/output/product/conceptvit/
├── pyproject.toml
├── setup.cfg
├── README.md
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── configs/
│   ├── model/lastvit_base.yaml
│   ├── model/kimi_linear.yaml
│   ├── train/pretrain.yaml
│   ├── train/finetune.yaml
│   └── deploy/edge.yaml
├── conceptvit/
│   ├── __init__.py
│   ├── version.py
│   ├── cli.py
│   ├── conf/
│   │   ├── __init__.py
│   │   └── schema.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── lastvit.py
│   │   ├── kimi_linear.py
│   │   ├── attnres.py
│   │   ├── router.py
│   │   ├── experts.py
│   │   └── engram.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── stability.py
│   │   ├── concepts.py
│   │   ├── slicer.py
│   │   ├── qttt.py
│   │   ├── rebitq.py
│   │   └── vrlm.py
│   ├── optim/
│   │   ├── __init__.py
│   │   └── streaming_muon.py
│   ├── train/
│   │   ├── __init__.py
│   │   ├── engine.py
│   │   ├── pretrain.py
│   │   ├── discover.py
│   │   ├── specialize.py
│   │   └── finetune.py
│   ├── serve/
│   │   ├── __init__.py
│   │   ├── server.py
│   │   └── batch.py
│   └── utils/
│       ├── __init__.py
│       ├── logging.py
│       └── checkpoint.py
├── tests/
│   ├── conftest.py
│   ├── test_install.py
│   ├── test_lastvit_forward.py
│   ├── test_kimi_linear.py
│   ├── test_router.py
│   └── test_engram_io.py
└── scripts/
    ├── export_onnx.py
    └── benchmark_latency.py
```

## 4. Core Interfaces

### 4.1 BaseModule (models/base.py)
```python
class BaseModule(nn.Module, ABC):
    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...

    def get_flops(self, input_shape: tuple[int, ...]) -> int:
        """Compute FLOPs for given input shape, return int"""
        ...

    def get_params(self) -> int:
        """Return trainable parameter count"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def reset_parameters(self) -> None:
        """Custom initialization"""
        ...
```

### 4.2 LaSt-ViT (models/lastvit.py)
- Class: `LaStViT(BaseModule)`
- Input: `x: Tensor[B, 3, H, W]`
- Output: `tuple[Tensor[B, N, D], Tensor[B, N]]` — (patch features, stability scores)
- Methods:
  - `compute_stability(features: Tensor[B, N, D]) -> Tensor[B, N]`: channel-wise low-pass filter (avg pool kernel=3) → L2 deviation from original → `exp(-deviation / tau)`, tau is learnable scalar (nn.Parameter init=1.0)
  - `selective_aggregate(features, stability, k_ratio=0.15) -> Tensor[B, D]`: top-k patches by stability, weighted aggregation to CLS token
- Config: patch_size=16, embed_dim=768, depth=12, num_heads=12
- Init: timm `trunc_normal_` for weights; tau=1.0

### 4.3 Kimi Linear Attention (models/kimi_linear.py)
- Class: `KimiLinearAttention(BaseModule)`
- Submodules:
  - `KDA(nn.Module)`: `forward(q, k, v, state_S=None) -> (output: [B, N, D], new_state_S: [B, D, D])`
    - Formula: `S_t = (I - beta_t k_t k_t^T) * Diag(alpha_t) * S_{t-1} + beta_t k_t v_t^T`
    - `alpha_t = sigma(W_alpha x_t)`, `beta_t = sigma(W_beta x_t)`, channel-level
  - `FullMLA(nn.Module)`: Standard Multi-Head Latent Attention, NoPE support
  - `HybridBlock(nn.Module)`: `layer_idx % 4 < 3` decides KDA vs Full MLA
- `get_flops`: KDA layers ∝ N, Full MLA layers ∝ N²
- State management: KDA S state supports in/out during inference

### 4.4 Full AttnRes (models/attnres.py)
- Class: `FullAttentionResidual(BaseModule)`
- `PseudoQuery(nn.Module)`: Learnable square matrix P_l ∈ R^{D×D}, init=0.01 * identity
- `forward(layers_output_list: list[Tensor]) -> Tensor`:
  - `h_l = h_{l-1} + f(h_{l-1}) + sum_{i=1}^{l-1} softmax(h_{l-1} * P_i) * V_i`
- Block mode: num_blocks=4, local deep aggregation within block, cross-block summary

### 4.5 Dynamic Router (models/router.py)
- Class: `ConceptRouter(BaseModule)`
- Input: `features: [B, N, D]` or `cls: [B, D]`
- Output: `tuple[Tensor[B, K], Tensor[K, D]]` — (routing weights, activated expert indices)
- Methods:
  - `compute_similarity(cls, concept_centers: [C, D]) -> [B, C]`: cosine similarity + temperature scaling
  - `route(cls, concept_centers, k=2, capacity_factor=1.25) -> dict`: returns `{"weights": [B, K], "expert_indices": [B, K], "overflow_mask": [B, K]}`
  - `load_balance_loss(router_probs, expert_usage) -> Tensor`: GShard-style auxiliary loss (optional, default off)
- Supports soft routing (training: Gumbel-Softmax) and hard routing (inference: Top-K)

### 4.6 Expert Networks (models/experts.py)
- Class: `ExpertPool(nn.ModuleDict)`
- `ExpertMLP(BaseModule)`: narrow-deep MLP, depth={2,3,4}, width={128,256}
- `ExpertTransformer(BaseModule)`: lightweight Transformer, 2-4 layers, 2-4 heads
- `ExpertPool`: dynamically create/destroy experts by concept index
- `forward(x, expert_indices, weights)`: parallel compute Top-K expert outputs, weighted aggregation

### 4.7 External Memory (models/engram.py)
- Class: `VisualEngram(BaseModule)`
- `write(patch_codes: Tensor[N], concept_ids: Tensor[N]) -> None`: N-gram hash into embedding table using `hash((patch_code, spatial_pos)) % vocab_size`
- `query(patch_features: [B, D], top_k=5) -> list[dict]`: returns matching memory items with `concept_id`, `similarity`, `spatial_pos`
- `compact_quantize()`: call rebitQ to quantize embedding table to INT8
- `gc(min_access_count=3)`: clean items below access threshold
- Capacity: default 100,000, LRU eviction when exceeded

## 5. Core Tools

### 5.1 stability.py
Pure functions:
- `channel_lowpass_filter(x: Tensor[B, N, D], kernel_size=3) -> Tensor[B, N, D]`
- `compute_stability_score(raw: Tensor, smoothed: Tensor, tau: float) -> Tensor`
- `stability_to_mask(stability: Tensor, topk_ratio=0.15) -> Tensor[N] bool`

### 5.2 concepts.py
- `asec_cluster(features: Tensor[N, D], num_clusters=128, max_iters=10) -> tuple[Tensor[C, D], Tensor[N]]`: two-stage SECViT fast balanced coarse clustering + k-means refinement
- `hierarchical_online_cluster(features, prev_tree=None, thresholds=(0.5, 0.3)) -> ConceptTree`: incremental update, split, merge

### 5.3 slicer.py
- `soft_slice_assignment(image_features, concept_centers, gamma=2.0) -> Tensor[N, C]`: soft assignment weights `w_c = s_c^gamma / sum s_d^gamma`
- `SliceSampler(Dataset)`: custom PyTorch Sampler, sample by slice weights

### 5.4 qttt.py
- Class `QTTTAdapter`:
  - `__init__(self, w_q: nn.Linear, num_steps=3, lr=1e-4)`
  - `adapt(query_input: Tensor[B, D], target_keys: Tensor[K, D]) -> Tensor[B, D]`: fix W_k, W_v, optimize W_q to maximize attention mass on target keys
  - `adapt_kda(query_input, target_concept_dim, kda_state_S) -> Tensor`: qTTT for KDA (maximize Q @ S specific concept dimension)

### 5.5 rebitq.py
- Class `RaBitQQuantizer`:
  - `quantize_vectors(vectors: Tensor[N, D]) -> dict`: returns `{"codes": uint8/uint32 array, "rotation": [D, D], "centroid": [D], "norms": [N], "aux": [N]}`
  - `estimate_distance(q_binary, quantized_db) -> [N]`: unbiased distance estimation using popcount + precomputed params
  - `batch_popcount(a: Tensor, b: Tensor) -> Tensor`: efficient bitwise (torch.bitwise_xor + count_nonzero)

### 5.6 vrlm.py
- Class `VisualRLM`:
  - `generate_program(image_metadata: dict) -> str`: return Python code string (or AST) for REPL execution
  - `execute(program: str, env: dict, max_depth=3) -> dict`:
    - Sandbox execution (whitelist-only functions)
    - Whitelist: `sub_vit`, `engram_query`, `route`, `qttt_adapt`
    - Recursion depth limit, timeout limit (default 5s per step)
    - Collect all sub-call results, aggregate final output

## 6. Optimizer

### streaming_muon.py
- Class `StreamingMuon(Optimizer)`:
  - Cache V_{t-1} (right singular vectors, init identity)
  - Per step: MV = G^T G V_{t-1} → QR decomposition → V_t = QR(MV) → U_t = ColNorm(G V_t)
  - Update direction: U_t V_t^T
  - Cholesky QR acceleration (when cond < 1000)
  - `MuonClip` variant (clip QK logits)
  - 1D params auto fallback to AdamW (internal second param group)

## 7. Training System

### 7.1 Engine (train/engine.py)
- Mixed precision via `torch.cuda.amp.autocast`
- Gradient clipping
- Checkpoint save/load
- Distributed training via `torch.distributed`

### 7.2 Stage Scripts
- `pretrain.py`: stage one — general pretraining
- `discover.py`: stage two — concept discovery (ASEC clustering)
- `specialize.py`: stage three — expert specialization
- `finetune.py`: stage four — task-specific finetuning

### 7.3 CLI Commands
```bash
conceptvit train pretrain --config configs/train/pretrain.yaml --data /path/to/imagenet
conceptvit train discover --checkpoint checkpoints/pretrain.pth --num-concepts 128
conceptvit train specialize --concept-db concepts/asec_128.pkl --config configs/train/specialize.yaml
conceptvit train finetune --config configs/train/finetune.yaml --resume checkpoints/specialize/
```

## 8. Inference Service

### 8.1 Server (serve/server.py)
- FastAPI with `/predict` and `/batch` endpoints
- `/predict`: receive `{"image": base64, "mode": "fast|balanced|deep"}`, return JSON with concept list, routing weights, latency
- `/batch`: multiple images, internal Engram prefetch + parallel expert compute

### 8.2 Deploy Modes (configs/deploy/edge.yaml)
- `fast`: disable qTTT, Engram, vRLM; only LaSt-ViT + Kimi Linear(KDA) + router
- `balanced`: all components, qTTT steps=1
- `deep`: enable vRLM + full qTTT

## 9. Scripts

### 9.1 export_onnx.py
- Input: checkpoint path
- Output: ONNX model (dynamic batch)
- Handle custom ops (stability score Top-K via `torch.onnx.export` with `operator_export_type=ONNX_ATEN_FALLBACK` or rewrite as `torch.topk`)

### 9.2 benchmark_latency.py
- Test latency (P50, P95, P99) and throughput (imgs/sec) for three deploy modes
- Output markdown table to stdout

## 10. Docker
- Dockerfile: based on `nvidia/cuda:12.1.0-devel-ubuntu22.04`, Python 3.10, PyTorch 2.1.2, expose 8000
- docker-compose.yml: service `conceptvit-server`, mount `./configs` and `./checkpoints`

## 11. Tests
- `test_install.py`: verify `import conceptvit` and `__version__`
- `test_lastvit_forward.py`: input `torch.randn(2, 3, 224, 224)`, output features `[2, 196, 768]`, stability `[2, 196]`, range `(0, 1]`, selective_aggregate `[2, 768]`
- `test_kimi_linear.py`: KDA layer FLOPs linear growth for N=196 vs N=784 (error < 5%)
- `test_router.py`: Top-K expert indices non-duplicate per sample, load balance coefficient < 0.3
- `test_engram_io.py`: write→query returns written concept_id, compact前后查询一致 (error < 1%)

## 12. Quality Gates
- NO TODO/FIXME/pass placeholders
- ALL public functions MUST have type annotations
- NO hardcoded paths or hyperparameters (must read from OmegaConf)
- NO Python list/dict storing Tensors in nn.Module (use nn.ParameterList or buffer)
