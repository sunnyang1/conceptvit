"""External memory (VisualEngram) read/write and compaction tests."""

from __future__ import annotations

import torch

from conceptvit.models.engram import VisualEngram


def test_engram_write_query() -> None:
    """Write then query must return the previously written concept_id."""
    torch.manual_seed(42)
    engram = VisualEngram(dim=128, vocab_size=1000, max_entries=500)
    patch_codes = torch.randn(10, 128)
    concept_ids = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    spatial_pos = torch.randint(0, 14, (10, 2))
    engram.write(patch_codes, concept_ids, spatial_pos)

    query_features = patch_codes[:1]  # [1, 128]
    results = engram.query(query_features, top_k=5)
    assert len(results) == 1
    returned_concepts = [r["concept_id"] for r in results[0]]
    assert 1 in returned_concepts, (
        f"Written concept_id 1 not found in query results: {returned_concepts}"
    )


def test_engram_compact_consistency() -> None:
    """Query results before and after compact_quantize must agree (< 1% error)."""
    engram = VisualEngram(dim=128, vocab_size=1000, max_entries=500)
    patch_codes = torch.randn(20, 128)
    concept_ids = torch.arange(20)
    spatial_pos = torch.randint(0, 14, (20, 2))
    engram.write(patch_codes, concept_ids, spatial_pos)

    query_features = patch_codes[:5]  # [5, 128]
    results_before = engram.query(query_features, top_k=5)

    engram.compact_quantize()
    results_after = engram.query(query_features, top_k=5)

    # Compare top-1 concept_id per query
    mismatches = 0
    for i in range(len(results_before)):
        before_top1 = (
            results_before[i][0]["concept_id"]
            if results_before[i] else -1
        )
        after_top1 = (
            results_after[i][0]["concept_id"]
            if results_after[i] else -1
        )
        if before_top1 != after_top1:
            mismatches += 1

    error_rate = mismatches / len(results_before)
    assert error_rate < 0.01, (
        f"Compact consistency error {error_rate:.2%} exceeds 1%"
    )


def test_engram_gc() -> None:
    """Garbage collection must remove low-access entries."""
    engram = VisualEngram(dim=64, vocab_size=500, max_entries=200)
    patch_codes = torch.randn(10, 64)
    concept_ids = torch.arange(10)
    spatial_pos = torch.randint(0, 7, (10, 2))
    engram.write(patch_codes, concept_ids, spatial_pos)

    # Before GC all 10 entries are valid
    assert engram._num_valid == 10

    # GC with high threshold should remove everything
    engram.gc(min_access_count=5)
    assert engram._num_valid == 0
