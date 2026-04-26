# ConceptViT — Agent Guide

This document contains project-specific context intended for AI coding agents. The codebase is written in **English**; all comments, docstrings, and documentation are in English.

---

## Project Overview

**ConceptViT** (Concept-Aware Dynamic Routing Vision System) is an industrial-grade PyTorch implementation of a concept-perception dynamic routing vision transformer. It combines:

- **LaSt-ViT**: Learnable stability scoring with selective patch aggregation.
- **Kimi Linear Attention**: Hybrid KDA + Full MLA attention with sub-quadratic complexity.
- **Dynamic Router**: Concept-aware top-k expert routing with load balancing.
- **Expert Networks**: Narrow-deep MLPs and lightweight Transformers per concept.
- **Visual Engram**: External memory with RaBitQ quantization and LRU eviction.
- **qTTT Adaptation**: Query-targeted test-time training for attention alignment.
- **vRLM**: Visual reasoning language model for programmable inference.

The system supports three inference deploy modes — `fast`, `balanced`, and `deep` — for edge-to-cloud deployment.

- **Package name**: `conceptvit`
- **CLI entry**: `conceptvit`
- **Version**: `0.1.0` (defined in `conceptvit/version.py`)
- **License**: MIT

---

## Technology Stack

| Layer | Technology |
|-------|------------|
| Language | Python >= 3.9, < 3.12 |
| Deep Learning | PyTorch >= 2.2.0 (Docker image pins 2.1.2 + CUDA 12.1) |
| CLI | Click >= 8.0 |
| Configuration | OmegaConf >= 2.3, Hydra-core >= 1.3 |
| Serving | FastAPI >= 0.104, Uvicorn >= 0.24 |
| Logging | Rich >= 13.0 |
| Utilities | einops, timm, Pillow, NumPy, tqdm |
| Export | ONNX >= 1.15, onnxruntime >= 1.16 |
| Testing | pytest >= 7.0 |
| Optional | wandb |
| Dev tools | black, ruff, mypy, pytest-cov |

---

## Directory Structure

```
conceptvit/
├── cli.py                 # Click CLI entry point (train + serve groups)
├── version.py             # Single-source version string
├── conf/
│   └── schema.py          # OmegaConf structured dataclasses (ModelConfig, TrainConfig, etc.)
├── models/
│   ├── base.py            # BaseModule abstract interface (forward, get_flops, get_params, reset_parameters)
│   ├── lastvit.py         # LaSt-ViT backbone + stability scoring
│   ├── kimi_linear.py     # Hybrid linear attention (KDA + Full MLA)
│   ├── attnres.py         # Full attention residual with PseudoQuery
│   ├── router.py          # ConceptRouter (top-k, Gumbel-Softmax, load-balance loss)
│   ├── experts.py         # ExpertPool (ExpertMLP + ExpertTransformer)
│   └── engram.py          # VisualEngram external memory (LRU, RaBitQ, GC)
├── core/
│   ├── stability.py       # Low-pass filter + stability score utilities
│   ├── concepts.py        # ASEC clustering + hierarchical online clustering
│   ├── slicer.py          # Soft slice assignment + SliceSampler
│   ├── qttt.py            # QTTTAdapter (test-time training for W_q)
│   ├── rebitq.py          # RaBitQQuantizer (INT8 quantization + popcount distance)
│   └── vrlm.py            # VisualRLM (sandboxed program generation & execution)
├── optim/
│   └── streaming_muon.py  # StreamingMuon optimizer (QR-based, Cholesky accel, AdamW fallback for 1D)
├── train/
│   ├── engine.py          # Mixed-precision training engine (AMP, DDP, grad clip, checkpointing)
│   ├── pretrain.py        # Stage 1: general backbone pretraining
│   ├── discover.py        # Stage 2: ASEC concept discovery
│   ├── specialize.py      # Stage 3: expert specialization
│   └── finetune.py        # Stage 4: task-specific finetuning
├── serve/
│   ├── server.py          # FastAPI app + ConceptViTServer (predict / batch)
│   └── batch.py           # BatchProcessor (Engram prefetch + parallel expert compute)
└── utils/
    ├── logging.py         # RichHandler wrapper with per-level colour formatting
    └── checkpoint.py      # Atomic checkpoint save/load/resume utilities

configs/
├── model/                 # Model architecture YAMLs (lastvit_base.yaml, kimi_linear.yaml)
├── train/                 # Training loop YAMLs (pretrain.yaml, finetune.yaml, specialize.yaml)
└── deploy/                # Inference server YAMLs (edge.yaml)

tests/
├── conftest.py            # Pytest fixtures (device, dummy_image, model_config)
├── test_install.py        # Import + version sanity
├── test_lastvit_forward.py # Shape, range, and aggregation tests
├── test_kimi_linear.py    # FLOPs linear-growth verification
├── test_router.py         # Top-k uniqueness, load-balance, output keys
└── test_engram_io.py      # Write/query round-trip + quantization consistency

scripts/
├── export_onnx.py         # Checkpoint -> ONNX export with dynamic batch
└── benchmark_latency.py   # P50/P95/P99 + throughput benchmark for all deploy modes

paper/                     # Manuscript drafts (markdown + LaTeX)
```

---

## Build and Installation

### Local Development

```bash
# Editable install with wandb extras
make install
# Equivalent to:
pip install -e ".[wandb]"
```

### Docker

```bash
docker-compose up --build
```

- **Base image**: `nvidia/cuda:12.1.0-devel-ubuntu22.04`
- **Exposed port**: `8000`
- **Default command**: `conceptvit serve start --config configs/deploy/edge.yaml`
- **Volumes**: `./configs` and `./checkpoints` are mounted into the container.

### Makefile Targets

| Target | Command |
|--------|---------|
| `make install` | `pip install -e ".[wandb]"` |
| `make test` | `python -m pytest tests/ -v` |
| `make serve` | `conceptvit serve start --config configs/deploy/edge.yaml` |
| `make lint` | `ruff check conceptvit/ tests/` + `mypy conceptvit/` |
| `make format` | `black conceptvit/ tests/` + `ruff format conceptvit/ tests/` |
| `make clean` | Remove `__pycache__`, `.pyc`, build artifacts, cache dirs |

---

## Development Conventions & Code Style

### Mandatory File Header
Every Python file must begin with:

```python
from __future__ import annotations
```

### Type Annotations
- **All public functions must have type annotations.** This is enforced as a quality gate.
- Use `tuple[...]`, `dict[...]`, `list[...]` (PEP 585) rather than `typing.Tuple`, etc.
- Use `str | None` rather than `Optional[str]` (PEP 604).

### Docstrings
- Use **NumPy-style** docstrings with explicit `Parameters` and `Returns` sections.
- Use double backticks for inline code (e.g., `` torch.Tensor ``).
- Tensor shapes are documented in the docstrings (e.g., ``[B, N, D]``).

### Formatting & Linting
- **Black**: line length `100`, target Python `3.9`, `3.10`, `3.11`.
- **Ruff**: used for both linting and formatting.
- **mypy**: `python_version = 3.10`, `disallow_untyped_defs = true`, `warn_return_any = true`.

### Configuration Discipline
- **No hardcoded paths or hyperparameters.** All values must be read from OmegaConf/YAML configs.
- Use `conceptvit.conf.schema` dataclasses for structured validation when appropriate.

### PyTorch Module Discipline
- **Do not store Tensors in plain Python `list` or `dict` inside `nn.Module`.** Use `nn.ParameterList`, `nn.ParameterDict`, or registered buffers (`self.register_buffer`).
- All model components should inherit from `BaseModule` (defined in `models/base.py`), which itself inherits from `nn.Module` and `ABC`.

### Quality Gates (from `SPEC.md`)
- No `TODO` / `FIXME` / `pass` placeholders in committed code.
- All public functions must have type annotations.
- No hardcoded paths or hyperparameters (must read from OmegaConf).
- No Python `list`/`dict` storing Tensors in `nn.Module`.

---

## Testing

- **Framework**: pytest
- **Config**: defined in `pyproject.toml` under `[tool.pytest.ini_options]`
  - Test paths: `tests/`
  - Pattern: `test_*.py`
  - Default flags: `-v --tb=short`
- **Run**: `make test` or `python -m pytest tests/ -v`
- **Fixtures** (in `tests/conftest.py`):
  - `device`: CUDA if available, else CPU (session scope).
  - `dummy_image`: `torch.randn(2, 3, 224, 224)` (session scope).
  - `model_config`: OmegaConf dict loaded from `configs/model/lastvit_base.yaml`.

### Existing Test Coverage
| Test File | What It Verifies |
|-----------|------------------|
| `test_install.py` | Package imports and `__version__ == "0.1.0"` |
| `test_lastvit_forward.py` | Forward shapes `(2,196,768)` + stability `(2,196)` in `(0,1]`, selective aggregate shape `(2,768)` |
| `test_kimi_linear.py` | KDA FLOPs grow linearly with sequence length (error < 5%) |
| `test_router.py` | Top-K indices are unique per sample, load-balance variance < 0.3, output dict keys/shapes |
| `test_engram_io.py` | Write->query round-trip preserves concept_id; compaction error < 1% |

---

## Training Pipeline

The system uses a **four-stage** training pipeline:

### Stage 1 — Pretrain
General supervised (or self-supervised) pretraining of the LaSt-ViT + Kimi Linear backbone.

```bash
conceptvit train pretrain \
    --config configs/train/pretrain.yaml \
    --data /datasets/imagenet \
    --output checkpoints/pretrain
```

### Stage 2 — Discover
Extract features and run ASEC clustering to build the concept center database.

```bash
conceptvit train discover \
    --checkpoint checkpoints/pretrain/best.pth \
    --data /datasets/imagenet \
    --num-concepts 128 \
    --output concepts/asec_128.pkl
```

### Stage 3 — Specialize
Initialize the expert pool and router, then train each expert on patches assigned via soft slice assignment.

```bash
conceptvit train specialize \
    --concept-db concepts/asec_128.pkl \
    --config configs/train/specialize.yaml \
    --data /datasets/imagenet \
    --output checkpoints/specialize
```

### Stage 4 — Finetune
Fine-tune the entire system (backbone + router + experts) on a downstream task.

```bash
conceptvit train finetune \
    --config configs/train/finetune.yaml \
    --data /datasets/imagenet \
    --resume checkpoints/specialize/ \
    --output checkpoints/finetune
```

### Training Engine Features
- Mixed precision via `torch.cuda.amp.autocast` + `GradScaler`.
- Gradient clipping (max norm configurable).
- Distributed training via `torch.distributed` + `DistributedDataParallel`.
- Atomic checkpoint I/O (`save_checkpoint` writes to `.tmp.{pid}` then `os.replace`).
- Resume from latest epoch-named checkpoint automatically.

---

## Inference & Deployment

### FastAPI Server

```bash
conceptvit serve start --config configs/deploy/edge.yaml
```

- **Endpoints**:
  - `POST /predict` — single image inference (base64 PNG/JPEG).
  - `POST /batch` — batch inference with Engram prefetch and parallel expert compute.
- **Config path**: read from `CONCEPTVIT_CONFIG` env var; falls back to `configs/deploy/edge.yaml`.

### Deploy Modes

| Mode | Description |
|------|-------------|
| `fast` | LaSt-ViT + Kimi Linear (KDA only) + Router. No qTTT, Engram, vRLM, AttnRes, or ExpertPool. |
| `balanced` | All components. qTTT steps = 1. Engram enabled. vRLM disabled. |
| `deep` | Full components + vRLM + full qTTT (more steps). |

### ONNX Export

```bash
python scripts/export_onnx.py --checkpoint checkpoints/finetune/best.pth --img-size 224
```

- Exports with dynamic batch axis.
- Uses `ONNX_ATEN_FALLBACK` for custom ops (e.g., `topk`).
- Validates with `onnx.checker` and a quick `onnxruntime` inference sanity check.

### Latency Benchmark

```bash
python scripts/benchmark_latency.py --config configs/deploy/edge.yaml --num-runs 100
```

Outputs a markdown table with P50, P95, P99 latency (ms) and throughput (imgs/sec) for all three modes.

---

## Security Considerations

- **vRLM Sandbox**: `VisualRLM.execute` runs generated Python code in a restricted environment. Only whitelisted functions are exposed (`sub_vit`, `engram_query`, `route`, `qttt_adapt`). Recursion is limited (`max_depth=3`) and execution has a timeout (default 5 s per step).
- **Checkpoint I/O**: `utils/checkpoint.py` uses atomic writes (`temp file + os.replace`) to prevent partial file corruption on unexpected termination.
- **Image Decoding**: The FastAPI server decodes base64 images via `PIL.Image.open`. Invalid inputs raise `HTTPException(400)`.
- **No secrets or credentials** are stored in the repository. The project does not use `.env` files or API keys.

---

## Key Architectural Interfaces

### BaseModule (`models/base.py`)
All model components inherit from `BaseModule`:

```python
class BaseModule(nn.Module, ABC):
    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...
    def get_flops(self, input_shape: tuple[int, ...]) -> int: ...
    def get_params(self) -> int: ...
    def reset_parameters(self) -> None: ...
```

### Configuration Schema (`conf/schema.py`)
Structured OmegaConf dataclasses define valid keys:
- `ModelConfig` — architecture hyperparameters.
- `TrainConfig` — loop hyperparameters.
- `DataConfig` — dataset/dataloader settings.
- `DeployConfig` — server deployment settings.
- `ConceptViTConfig` — top-level container.

### Checkpoint Format
Checkpoints are dictionaries containing:
- `epoch`: int
- `model_state_dict`: dict
- `optimizer_state_dict`: dict
- `scheduler_state_dict`: dict | None
- Optional `extras`: dict (e.g., concept centers, Engram buffers, best accuracy)

---

## Quick Reference

| Task | Command |
|------|---------|
| Install dev env | `make install` |
| Run tests | `make test` |
| Format code | `make format` |
| Lint code | `make lint` |
| Start server | `make serve` |
| Pretrain | `conceptvit train pretrain --config configs/train/pretrain.yaml --data <path>` |
| Export ONNX | `python scripts/export_onnx.py --checkpoint <path>` |
| Benchmark | `python scripts/benchmark_latency.py --config configs/deploy/edge.yaml` |
