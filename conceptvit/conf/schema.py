"""OmegaConf structured configuration schema for ConceptViT.

Defines strongly-typed dataclasses that OmegaConf can validate against,
ensuring no silent misconfiguration at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from omegaconf import MISSING


@dataclass
class ModelConfig:
    """Vision transformer architecture hyperparameters."""

    name: str = "lastvit_base"
    patch_size: int = 16
    embed_dim: int = 768
    depth: int = 12
    num_heads: int = 12
    mlp_ratio: float = 4.0
    drop_rate: float = 0.1
    attn_drop_rate: float = 0.0
    drop_path_rate: float = 0.1
    num_classes: int = 1000
    img_size: int = 224
    # Kimi Linear specific
    hybrid_pattern: str = "kda_kda_kda_mla"
    kda_dim: int = 64
    full_mla_dim: int = 128
    num_layers: int = 12
    # Router / Experts
    num_concepts: int = 128
    num_experts: int = 8
    top_k: int = 2
    expert_capacity_factor: float = 1.25
    # Engram
    engram_capacity: int = 100_000
    engram_quantize: bool = True


@dataclass
class TrainConfig:
    """Training loop hyperparameters."""

    epochs: int = 100
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 0.05
    warmup_epochs: int = 5
    warmup_steps: int = 0
    mixed_precision: bool = True
    grad_clip: float = 1.0
    save_interval: int = 10
    resume: bool = False
    log_interval: int = 100
    eval_interval: int = 1
    num_workers: int = 8
    pin_memory: bool = True
    optimizer: str = "adamw"
    scheduler: str = "cosine"
    label_smoothing: float = 0.1
    seed: int = 42


@dataclass
class DataConfig:
    """Dataset and dataloader configuration."""

    root: str = "/datasets/imagenet"
    num_workers: int = 8
    pin_memory: bool = True
    train_split: str = "train"
    val_split: str = "val"
    mean: List[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])
    std: List[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])


@dataclass
class DeployConfig:
    """Inference server deployment configuration."""

    host: str = "0.0.0.0"
    port: int = 8000
    mode: str = "balanced"  # fast | balanced | deep
    workers: int = 1
    qttt_steps: int = 1
    enable_engram: bool = True
    enable_vrlm: bool = False
    max_batch_size: int = 32
    timeout: float = 30.0
    model_checkpoint: str = "checkpoints/finetune/best.pth"


@dataclass
class ConceptViTConfig:
    """Top-level structured configuration for ConceptViT.

    Groups all sub-configurations under a single namespace so that
    OmegaConf can validate the entire tree in one pass.
    """

    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)
    deploy: DeployConfig = field(default_factory=DeployConfig)
    experiment_name: str = "conceptvit_run"
    output_dir: str = "./outputs"
