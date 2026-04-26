"""Forward-pass shape and range tests for LaSt-ViT."""

from __future__ import annotations

import torch

from conceptvit.models.lastvit import LaStViT


def test_lastvit_forward_shape() -> None:
    """LaSt-ViT forward must yield [B, N, D] features and [B, N] stability."""
    model = LaStViT(
        img_size=224, patch_size=16, embed_dim=768, depth=12, num_heads=12
    )
    x = torch.randn(2, 3, 224, 224)
    features, stability = model(x)
    assert features.shape == (2, 196, 768), (
        f"Expected (2, 196, 768), got {features.shape}"
    )
    assert stability.shape == (2, 196), (
        f"Expected (2, 196), got {stability.shape}"
    )


def test_stability_range() -> None:
    """Stability scores must lie strictly in (0, 1]."""
    model = LaStViT(
        img_size=224, patch_size=16, embed_dim=768, depth=12, num_heads=12
    )
    x = torch.randn(2, 3, 224, 224)
    _, stability = model(x)
    assert (stability > 0).all(), "Stability must be > 0"
    assert (stability <= 1).all(), "Stability must be <= 1"


def test_selective_aggregate_shape() -> None:
    """`selective_aggregate` must reduce [B, N, D] → [B, D]."""
    model = LaStViT(
        img_size=224, patch_size=16, embed_dim=768, depth=12, num_heads=12
    )
    x = torch.randn(2, 3, 224, 224)
    features, stability = model(x)
    cls = model.selective_aggregate(features, stability, k_ratio=0.15)
    assert cls.shape == (2, 768), f"Expected (2, 768), got {cls.shape}"
