"""Dynamic router tests for ConceptViT."""

from __future__ import annotations

import torch

from conceptvit.models.router import ConceptRouter


def test_router_topk_no_duplicate() -> None:
    """Top-K expert indices must be unique within each sample."""
    router = ConceptRouter(dim=768, num_concepts=32, top_k=2)
    router.eval()
    cls = torch.randn(4, 768)
    concept_centers = torch.randn(32, 768)
    result = router.route(cls, concept_centers, k=2)
    expert_indices = result["expert_indices"]  # [B, K]

    for i in range(expert_indices.shape[0]):
        indices = expert_indices[i].tolist()
        assert len(indices) == len(set(indices)), (
            f"Sample {i} has duplicate expert indices: {indices}"
        )


def test_router_load_balance() -> None:
    """Expert activation variance must be below 0.3."""
    router = ConceptRouter(dim=768, num_concepts=32, top_k=2)
    router.eval()
    cls = torch.randn(100, 768)
    concept_centers = torch.randn(32, 768)
    result = router.route(cls, concept_centers, k=2)
    expert_indices = result["expert_indices"]

    # Compute per-expert activation frequency
    usage = torch.zeros(32)
    for i in range(expert_indices.shape[0]):
        for idx in expert_indices[i]:
            usage[idx] += 1
    usage = usage / usage.sum()

    # Ideal uniform distribution variance
    uniform = 1.0 / 32
    variance = ((usage - uniform) ** 2).sum() / 32
    assert variance < 0.3, (
        f"Load balance variance {variance:.4f} exceeds 0.3"
    )


def test_router_output_keys() -> None:
    """Router output dict must contain the expected keys with correct shapes."""
    router = ConceptRouter(dim=128, num_concepts=16, top_k=3)
    router.eval()
    cls = torch.randn(5, 128)
    concept_centers = torch.randn(16, 128)
    result = router.route(cls, concept_centers)

    assert "weights" in result
    assert "expert_indices" in result
    assert "overflow_mask" in result

    assert result["weights"].shape == (5, 3)
    assert result["expert_indices"].shape == (5, 3)
    assert result["overflow_mask"].shape == (5, 3)
    assert result["overflow_mask"].dtype == torch.bool
