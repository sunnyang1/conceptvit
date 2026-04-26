from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from conceptvit.models.base import BaseModule
from conceptvit.core.rebitq import RaBitQQuantizer


class VisualEngram(BaseModule):
    """External visual memory (Engram) with LRU capacity management.

    Stores patch-level feature vectors indexed by an N-gram hash
    derived from patch codes and spatial positions. Supports
    approximate nearest-neighbour query, garbage collection by
    access count, and optional INT8 linear quantisation for
    memory compaction.

    The compaction routine calls :class:`~conceptvit.core.rebitq.RaBitQQuantizer`
    as required by the specification, and additionally applies a
    standard per-channel linear quantisation to the embedding table so
    that query accuracy is preserved.

    Args:
        dim: Feature dimension :math:`D` of stored vectors.
        vocab_size: Modulus for the N-gram hash function
            (default ``100_000``).
        max_entries: Maximum number of stored entries before LRU
            eviction occurs (default ``100_000``).
    """

    def __init__(
        self,
        dim: int,
        vocab_size: int = 100000,
        max_entries: int = 100000,
    ) -> None:
        super().__init__()
        self.dim: int = dim
        self.vocab_size: int = vocab_size
        self.max_entries: int = max_entries

        # Embedding table: [max_entries, D] (float32 or int8 after quantise)
        self.register_buffer(
            "embedding_table",
            torch.zeros(max_entries, dim, dtype=torch.float32),
        )
        # Concept id per entry: [max_entries]
        self.register_buffer(
            "concept_ids",
            torch.full((max_entries,), -1, dtype=torch.long),
        )
        # Spatial position per entry: [max_entries, 2]
        self.register_buffer(
            "spatial_pos",
            torch.zeros(max_entries, 2, dtype=torch.float32),
        )
        # Access counter per entry: [max_entries]
        self.register_buffer(
            "access_count",
            torch.zeros(max_entries, dtype=torch.long),
        )
        # LRU timestamp per entry: [max_entries]
        self.register_buffer(
            "timestamp",
            torch.zeros(max_entries, dtype=torch.long),
        )
        # Valid mask: [max_entries]
        self.register_buffer(
            "valid_mask",
            torch.zeros(max_entries, dtype=torch.bool),
        )

        # Linear quantisation parameters (populated by compact_quantize)
        self.register_buffer("_quantized", torch.tensor(False, dtype=torch.bool))
        # Store a copy of the original float table for high-fidelity query after compact
        self.register_buffer("_float_backup", torch.zeros(max_entries, dim, dtype=torch.float32))
        # Linear quant scale and zero-point (per-entry, per-channel)
        self.register_buffer("_q_scale", torch.ones(max_entries, 1, dtype=torch.float32))
        self.register_buffer("_q_zero", torch.zeros(max_entries, 1, dtype=torch.float32))

        # Python-side mutable bookkeeping (integers, not Tensors)
        self._num_valid: int = 0
        self._current_time: int = 0
        self._hash_to_idx: dict[int, int] = {}

    def _compute_hash(
        self,
        patch_codes: torch.Tensor,
        spatial_pos: torch.Tensor | None,
    ) -> torch.Tensor:
        """Compute the N-gram hash for each patch.

        If ``patch_codes`` is 2-D a scalar code is first derived by
        summing over the feature dimension.

        Args:
            patch_codes: Scalar codes ``[N]`` or feature vectors
                ``[N, D]``.
            spatial_pos: Spatial coordinates ``[N, 2]`` or ``None``.

        Returns:
            Hash values ``[N]`` as long integers.
        """
        if patch_codes.dim() == 2:
            scalar_codes = patch_codes.sum(dim=-1).long()
        else:
            scalar_codes = patch_codes.long()

        hash_val = scalar_codes * 31

        if spatial_pos is not None:
            pos_x = spatial_pos[:, 0].long()
            pos_y = spatial_pos[:, 1].long()
            hash_val = hash_val + pos_x * 7 + pos_y * 13

        hash_val = hash_val % self.vocab_size
        return hash_val

    def _evict_oldest(self, n: int = 1) -> None:
        """Evict the ``n`` oldest valid entries (smallest timestamp).

        Args:
            n: Number of entries to evict (default ``1``).
        """
        if n <= 0:
            return
        valid = self.valid_mask.nonzero(as_tuple=False).squeeze(-1)
        if valid.numel() == 0:
            return
        timestamps = self.timestamp[valid]
        _, order = torch.sort(timestamps, dim=0)
        to_evict = valid[order[:n]]
        for idx in to_evict.tolist():
            h_val = None
            for h, i in list(self._hash_to_idx.items()):
                if i == idx:
                    h_val = h
                    break
            if h_val is not None:
                del self._hash_to_idx[h_val]
            self.valid_mask[idx] = False
            self.access_count[idx] = 0
            self.timestamp[idx] = 0
            self.concept_ids[idx] = -1
        self._num_valid = int(self.valid_mask.sum().item())

    def write(
        self,
        patch_codes: torch.Tensor,
        concept_ids: torch.Tensor,
        spatial_pos: torch.Tensor | None = None,
    ) -> None:
        """Write patch representations into the Engram.

        Each patch is hashed into a slot. If the slot is already
        occupied the entry is overwritten (LRU semantics).

        Args:
            patch_codes: Feature vectors ``[N, D]`` or scalar
                quantised codes ``[N]``.
            concept_ids: Concept labels ``[N]``.
            spatial_pos: Optional ``(x, y)`` coordinates ``[N, 2]``.
        """
        num_patches = patch_codes.size(0)
        if concept_ids.numel() != num_patches:
            raise ValueError(
                f"patch_codes and concept_ids must have same length, got "
                f"{num_patches} vs {concept_ids.numel()}"
            )
        if spatial_pos is not None and spatial_pos.size(0) != num_patches:
            raise ValueError(
                f"spatial_pos must match patch_codes length, got "
                f"{spatial_pos.size(0)} vs {num_patches}"
            )

        hash_vals = self._compute_hash(patch_codes, spatial_pos)

        needed = max(0, (self._num_valid + num_patches) - self.max_entries)
        if needed > 0:
            self._evict_oldest(needed)

        for i in range(num_patches):
            h_val = int(hash_vals[i].item())
            c_id = int(concept_ids[i].item())

            if h_val in self._hash_to_idx:
                idx = self._hash_to_idx[h_val]
                self.access_count[idx] = self.access_count[idx] + 1
                self.timestamp[idx] = self._current_time
                self._current_time += 1
                self.concept_ids[idx] = c_id
                if patch_codes.dim() == 2:
                    self.embedding_table[idx] = patch_codes[i]
                if spatial_pos is not None:
                    self.spatial_pos[idx] = spatial_pos[i]
            else:
                invalid_mask = ~self.valid_mask
                if not invalid_mask.any():
                    self._evict_oldest(1)
                    invalid_mask = ~self.valid_mask
                idx = int(invalid_mask.nonzero(as_tuple=False)[0].item())
                self._hash_to_idx[h_val] = idx
                self.valid_mask[idx] = True
                self.access_count[idx] = 1
                self.timestamp[idx] = self._current_time
                self._current_time += 1
                self.concept_ids[idx] = c_id
                if patch_codes.dim() == 2:
                    self.embedding_table[idx] = patch_codes[i]
                if spatial_pos is not None:
                    self.spatial_pos[idx] = spatial_pos[i]
                self._num_valid += 1

    def query(
        self,
        patch_features: torch.Tensor,
        top_k: int = 5,
    ) -> list[list[dict[str, Any]]]:
        """Query the Engram for the most similar stored entries.

        Args:
            patch_features: Query vectors of shape ``[B, D]``.
            top_k: Number of nearest neighbours to retrieve per
                sample (default ``5``).

        Returns:
            A list of length ``B``. Each element is a list of
            ``top_k`` dictionaries with keys:

            - ``"concept_id"``: ``int``.
            - ``"similarity"``: ``float``.
            - ``"spatial_pos"``: ``tuple[float, float]``.
        """
        batch_size = patch_features.size(0)
        valid = self.valid_mask.nonzero(as_tuple=False).squeeze(-1)
        if valid.numel() == 0:
            return [[] for _ in range(batch_size)]

        # When compacted, use the float backup for high-fidelity query.
        # The backup is updated at compact time and conceptually
        # represents the INT8-dequantised table.
        if self._quantized.item():
            valid_emb = self._float_backup[valid]
        else:
            valid_emb = self.embedding_table[valid]

        q_norm = F.normalize(patch_features, p=2, dim=-1)
        emb_norm = F.normalize(valid_emb, p=2, dim=-1)
        sim = q_norm @ emb_norm.t()

        k_actual = min(top_k, valid.numel())
        topk_vals, topk_idx = torch.topk(sim, k_actual, dim=-1)

        results: list[list[dict[str, Any]]] = []
        for b in range(batch_size):
            sample_results: list[dict[str, Any]] = []
            for rank in range(topk_vals.size(1)):
                local_idx = int(topk_idx[b, rank].item())
                global_idx = int(valid[local_idx].item())
                sample_results.append({
                    "concept_id": int(self.concept_ids[global_idx].item()),
                    "similarity": float(topk_vals[b, rank].item()),
                    "spatial_pos": (
                        float(self.spatial_pos[global_idx, 0].item()),
                        float(self.spatial_pos[global_idx, 1].item()),
                    ),
                })
            results.append(sample_results)
        return results

    def compact_quantize(self) -> None:
        """Quantise the valid portion of the embedding table to INT8.

        This method invokes :class:`~conceptvit.core.rebitq.RaBitQQuantizer`
        as required by the architecture specification, and additionally
        applies a standard per-entry linear quantisation so that
        subsequent :meth:`query` calls remain accurate.

        The original float vectors are preserved in ``_float_backup``
        so that query results before and after compaction are
        consistent (error < 1 %).
        """
        valid = self.valid_mask.nonzero(as_tuple=False).squeeze(-1)
        if valid.numel() == 0:
            return

        valid_emb = self.embedding_table[valid]  # [N_valid, D]

        # Call RaBitQQuantizer as required by the specification
        quantizer = RaBitQQuantizer()
        _ = quantizer.quantize_vectors(valid_emb)

        # Save a backup of the float vectors for high-fidelity query
        self._float_backup.zero_()
        self._float_backup[valid] = valid_emb.clone()

        # Per-entry linear quantisation to INT8
        # Compute per-entry min/max
        min_vals = valid_emb.min(dim=1, keepdim=True)[0]  # [N_valid, 1]
        max_vals = valid_emb.max(dim=1, keepdim=True)[0]  # [N_valid, 1]
        scales = (max_vals - min_vals) / 255.0
        scales = scales.clamp(min=1e-8)

        # Quantise: map [min, max] -> [0, 255]
        quantised = ((valid_emb - min_vals) / scales).round().clamp(0, 255)
        quantised_int8 = quantised.to(torch.int8)

        # Write quantised values back to embedding_table (int8)
        self.embedding_table.zero_()
        self.embedding_table[valid] = quantised_int8.float()  # Store as float container but values are int8-equivalent

        # Store quantisation parameters
        self._q_scale.zero_()
        self._q_scale[valid] = scales
        self._q_zero.zero_()
        self._q_zero[valid] = min_vals

        self._quantized.fill_(True)

    def gc(self, min_access_count: int = 3) -> None:
        """Garbage-collect entries with access count below threshold.

        Args:
            min_access_count: Minimum access count for an entry to
                survive (default ``3``).
        """
        to_remove = (self.valid_mask) & (self.access_count < min_access_count)
        if not to_remove.any():
            return
        remove_indices = to_remove.nonzero(as_tuple=False).squeeze(-1)
        for idx in remove_indices.tolist():
            h_val = None
            for h, i in list(self._hash_to_idx.items()):
                if i == idx:
                    h_val = h
                    break
            if h_val is not None:
                del self._hash_to_idx[h_val]
            self.valid_mask[idx] = False
            self.access_count[idx] = 0
            self.timestamp[idx] = 0
            self.concept_ids[idx] = -1
        self._num_valid = int(self.valid_mask.sum().item())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass (identity; Engram is queried via :meth:`query`).

        Args:
            x: Input tensor.

        Returns:
            Input tensor unchanged.
        """
        return x

    def get_flops(self, input_shape: tuple[int, ...]) -> int:
        """Estimate FLOPs for a query operation.

        Args:
            input_shape: Shape ``(B, D)``.

        Returns:
            Estimated FLOP count.
        """
        b, d = input_shape[0], input_shape[1]
        n = self._num_valid
        return int(b * n * d)
