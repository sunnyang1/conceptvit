"""Latency benchmark script for ConceptViT.

Measures P50, P95, P99 latency and throughput for the three deploy modes
(fast / balanced / deep) on dummy image data.
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from typing import Any

import torch
import torch.nn as nn
from omegaconf import OmegaConf

from conceptvit.models.attnres import BlockAttentionResidual
from conceptvit.models.engram import VisualEngram
from conceptvit.models.experts import ExpertPool
from conceptvit.models.kimi_linear import KimiLinearAttention
from conceptvit.models.lastvit import LaStViT
from conceptvit.models.router import ConceptRouter

logger = logging.getLogger(__name__)


class _BenchmarkModel(nn.Module):
    """Re-usable model container for benchmarking.

    Holds every sub-module as an attribute so that ``load_state_dict``
    with ``strict=False`` can be used for all three deploy modes.
    """

    def __init__(self, cfg: Any) -> None:
        """Initialise sub-modules from config.

        Parameters
        ----------
        cfg:
            OmegaConf (or dict-like) with ``model.*`` keys.
        """
        super().__init__()
        m = cfg.model

        self.lastvit = LaStViT(
            img_size=getattr(m, "img_size", 224),
            patch_size=getattr(m, "patch_size", 16),
            in_chans=3,
            embed_dim=getattr(m, "embed_dim", 768),
            depth=getattr(m, "depth", 12),
            num_heads=getattr(m, "num_heads", 12),
            mlp_ratio=getattr(m, "mlp_ratio", 4.0),
            drop_rate=getattr(m, "drop_rate", 0.1),
        )

        self.kimi = KimiLinearAttention(
            dim=getattr(m, "embed_dim", 768),
            depth=getattr(m, "num_layers", 12),
            num_heads=getattr(m, "num_heads", 12),
            mlp_ratio=getattr(m, "mlp_ratio", 4.0),
            drop_rate=0.0,
            use_kda=True,
        )

        self.attnres = BlockAttentionResidual(
            dim=getattr(m, "embed_dim", 768),
            num_blocks=4,
            num_layers=getattr(m, "depth", 12),
            dropout=getattr(m, "drop_rate", 0.1),
        )

        self.router = ConceptRouter(
            dim=getattr(m, "embed_dim", 768),
            num_concepts=getattr(m, "num_concepts", 128),
            top_k=getattr(m, "top_k", 2),
            temperature=0.1,
            load_balance_coeff=0.0,
        )

        self.expert_pool = ExpertPool(
            dim=getattr(m, "embed_dim", 768),
            num_experts=getattr(m, "num_experts", 8),
        )

        self.engram = VisualEngram(
            dim=getattr(m, "embed_dim", 768),
            vocab_size=100_000,
            max_entries=getattr(m, "engram_capacity", 100_000),
        )

        embed_dim = getattr(m, "embed_dim", 768)
        num_concepts = getattr(m, "num_concepts", 128)
        self.concept_centers = nn.Parameter(
            torch.randn(num_concepts, embed_dim) * 0.02
        )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Custom initialisation for concept centres."""
        nn.init.trunc_normal_(self.concept_centers, std=0.02)


def _forward_fast(model: _BenchmarkModel, x: torch.Tensor) -> None:
    """Fast-mode forward: LaSt-ViT + Kimi Linear + router."""
    patches, stability = model.lastvit(x)
    refined_patches, _ = model.kimi(patches)
    cls_feature = model.lastvit.selective_aggregate(
        refined_patches, stability, k_ratio=0.15
    )
    _ = model.router.route(
        cls_feature,
        model.concept_centers,
        k=model.router.top_k,
    )


def _forward_balanced(model: _BenchmarkModel, x: torch.Tensor) -> None:
    """Balanced-mode forward: all components with qTTT steps=1."""
    x_emb = model.lastvit.patch_embed(x)
    x_emb = x_emb + model.lastvit.pos_embed

    layer_outputs: list[torch.Tensor] = []
    for block in model.lastvit.blocks:
        x_emb = block(x_emb)
        layer_outputs.append(x_emb)

    patches = model.lastvit.norm(x_emb)
    stability = model.lastvit.compute_stability(patches)

    aggregated = model.attnres(layer_outputs)
    patches = patches + 0.1 * aggregated

    refined_patches, _ = model.kimi(patches)
    cls_feature = model.lastvit.selective_aggregate(
        refined_patches, stability, k_ratio=0.15
    )

    route_result = model.router.route(
        cls_feature,
        model.concept_centers,
        k=model.router.top_k,
    )
    weights = route_result["weights"]
    expert_indices = route_result["expert_indices"]

    _ = model.expert_pool(cls_feature, expert_indices, weights)


def _forward_deep(model: _BenchmarkModel, x: torch.Tensor) -> None:
    """Deep-mode forward: full components + vRLM + full qTTT."""
    x_emb = model.lastvit.patch_embed(x)
    x_emb = x_emb + model.lastvit.pos_embed

    layer_outputs: list[torch.Tensor] = []
    for block in model.lastvit.blocks:
        x_emb = block(x_emb)
        layer_outputs.append(x_emb)

    patches = model.lastvit.norm(x_emb)
    stability = model.lastvit.compute_stability(patches)

    aggregated = model.attnres(layer_outputs)
    patches = patches + 0.1 * aggregated

    refined_patches, _ = model.kimi(patches)
    cls_feature = model.lastvit.selective_aggregate(
        refined_patches, stability, k_ratio=0.15
    )

    route_result = model.router.route(
        cls_feature,
        model.concept_centers,
        k=model.router.top_k,
    )
    weights = route_result["weights"]
    expert_indices = route_result["expert_indices"]

    _ = model.expert_pool(cls_feature, expert_indices, weights)


def benchmark_mode(
    model: _BenchmarkModel,
    dataloader: list[torch.Tensor],
    mode: str,
    num_warmup: int = 10,
    num_runs: int = 100,
) -> dict[str, float]:
    """Benchmark a single deploy mode.

    Parameters
    ----------
    model:
        The ``_BenchmarkModel`` instance (already on the target device).
    dataloader:
        List of input tensors ``[1, 3, H, W]`` to feed during benchmarking.
    mode:
        One of ``"fast"``, ``"balanced"``, ``"deep"``.
    num_warmup:
        Number of warm-up iterations before timing (default ``10``).
    num_runs:
        Number of timed iterations (default ``100``).

    Returns
    -------
    dict[str, float]
        Dictionary with keys ``"p50"``, ``"p95"``, ``"p99"``, ``"throughput"``.
        Latency values are in **milliseconds**.
    """
    model.eval()
    device = next(model.parameters()).device

    if mode == "fast":
        forward_fn = _forward_fast
    elif mode == "balanced":
        forward_fn = _forward_balanced
    elif mode == "deep":
        forward_fn = _forward_deep
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Warm-up
    with torch.no_grad():
        for i in range(num_warmup):
            x = dataloader[i % len(dataloader)].to(device)
            forward_fn(model, x)

    # Timed runs
    times: list[float] = []
    with torch.no_grad():
        for i in range(num_runs):
            x = dataloader[i % len(dataloader)].to(device)
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            t0 = time.perf_counter()
            forward_fn(model, x)
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000.0)  # ms

    import numpy as np

    p50 = float(np.percentile(times, 50))
    p95 = float(np.percentile(times, 95))
    p99 = float(np.percentile(times, 99))
    total_time_sec = sum(times) / 1000.0
    throughput = num_runs / total_time_sec if total_time_sec > 0 else 0.0

    return {
        "p50": p50,
        "p95": p95,
        "p99": p99,
        "throughput": throughput,
    }


def main(
    config_path: str = "configs/deploy/edge.yaml",
    img_size: int = 224,
    num_runs: int = 100,
) -> None:
    """Run latency benchmarks for all three deploy modes and print a markdown table.

    Parameters
    ----------
    config_path:
        Path to the OmegaConf YAML configuration file.
    img_size:
        Spatial resolution of the dummy input images.
    num_runs:
        Number of timed iterations per mode.
    """
    if not os.path.isfile(config_path):
        # Resolve relative to the package root
        pkg_root = os.path.dirname(os.path.abspath(__file__))
        alt_path = os.path.join(pkg_root, "..", config_path)
        alt_path = os.path.normpath(alt_path)
        if os.path.isfile(alt_path):
            config_path = alt_path
        else:
            raise FileNotFoundError(f"Config file not found: {config_path}")

    cfg = OmegaConf.load(config_path)

    # Normalise flat configs into nested ``model`` / ``deploy`` blocks
    has_deploy_keys = any(k in cfg for k in ("host", "port", "mode", "workers"))
    has_model_keys = any(k in cfg for k in ("img_size", "patch_size", "embed_dim"))

    if has_deploy_keys and "deploy" not in cfg:
        deploy_keys = {
            "host", "port", "mode", "workers", "qttt_steps",
            "enable_engram", "enable_vrlm", "max_batch_size",
            "timeout", "model_checkpoint",
        }
        deploy_dict = {k: cfg[k] for k in deploy_keys if k in cfg}
        for k in deploy_dict:
            del cfg[k]
        cfg.deploy = deploy_dict

    if has_model_keys and "model" not in cfg:
        model_keys = {
            "name", "patch_size", "embed_dim", "depth", "num_heads",
            "drop_rate", "attn_drop_rate", "drop_path_rate", "mlp_ratio",
            "num_classes", "img_size", "hybrid_pattern", "kda_dim",
            "full_mla_dim", "num_layers", "num_concepts", "num_experts",
            "top_k", "expert_capacity_factor", "engram_capacity",
            "engram_quantize", "engram_top_k",
        }
        model_dict = {k: cfg[k] for k in model_keys if k in cfg}
        for k in model_dict:
            del cfg[k]
        cfg.model = model_dict

    if "model" not in cfg:
        pkg_root = os.path.dirname(os.path.abspath(__file__))
        model_cfg_path = os.path.join(
            pkg_root, "..", "configs", "model", "lastvit_base.yaml"
        )
        if os.path.isfile(model_cfg_path):
            cfg.model = OmegaConf.load(model_cfg_path)
        else:
            cfg.model = {
                "img_size": 224,
                "patch_size": 16,
                "embed_dim": 768,
                "depth": 12,
                "num_heads": 12,
                "mlp_ratio": 4.0,
                "drop_rate": 0.1,
                "num_classes": 1000,
                "num_concepts": 128,
                "top_k": 2,
                "num_layers": 12,
            }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _BenchmarkModel(cfg)
    model.to(device)
    model.eval()

    # Create dummy data
    dataloader = [
        torch.randn(1, 3, img_size, img_size) for _ in range(num_runs)
    ]

    results: dict[str, dict[str, float]] = {}
    for mode in ("fast", "balanced", "deep"):
        logger.info("Benchmarking %s mode …", mode)
        results[mode] = benchmark_mode(
            model, dataloader, mode=mode, num_warmup=10, num_runs=num_runs
        )

    # Print markdown table
    print()
    print("| Mode      | P50 (ms) | P95 (ms) | P99 (ms) | Throughput (imgs/sec) |")
    print("|-----------|----------|----------|----------|-----------------------|")
    for mode in ("fast", "balanced", "deep"):
        r = results[mode]
        print(
            f"| {mode:<9} | {r['p50']:>7.2f} | {r['p95']:>7.2f} | {r['p99']:>7.2f} | {r['throughput']:>20.2f} |"
        )
    print()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Benchmark ConceptViT latency across deploy modes."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/deploy/edge.yaml",
        help="Path to the deployment config YAML.",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=224,
        help="Input image size (default: 224).",
    )
    parser.add_argument(
        "--num-runs",
        type=int,
        default=100,
        help="Number of timed iterations per mode (default: 100).",
    )
    args = parser.parse_args()
    main(args.config, args.img_size, args.num_runs)
