"""Soft slicing and dataset sampling for concept-aware routing.

Provides a differentiable soft-assignment function and a weighted PyTorch Sampler
that draws indices according to per-slice importance weights.
"""
from __future__ import annotations

import torch
from torch.utils.data import Sampler


def soft_slice_assignment(
    image_features: torch.Tensor,
    concept_centers: torch.Tensor,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Compute soft assignment weights of image tokens to concept centres.

    Given similarity ``s_c = x · c_c`` the weight is
    ``w_c = s_c^gamma / sum_d s_d^gamma``.
    If similarities are negative we shift by the per-token minimum so that the
    power operation is well-defined, then re-normalise.

    Parameters
    ----------
    image_features:
        Patch (or token) features ``[N, D]``.
    concept_centers:
        Concept centre vectors ``[C, D]``.
    gamma:
        Sharpness exponent (must be positive).

    Returns
    -------
    torch.Tensor
        Normalised soft-assignment weights ``[N, C]``.
    """
    if gamma <= 0.0:
        raise ValueError(f"gamma must be positive, got {gamma}")

    # Raw dot-product similarities [N, C].
    similarity = image_features @ concept_centers.t()

    # Shift per-token minimum to non-negative so that powering is stable.
    min_sim = similarity.min(dim=-1, keepdim=True).values
    shifted = similarity - min_sim

    # Power transform.
    powered = shifted.pow(gamma)

    # Normalise across concept dimension.
    weights = powered / powered.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    return weights


class SliceSampler(Sampler):
    """Weighted random sampler driven by per-slice (concept) importance.

    The dataset is first partitioned into ``num_slices`` contiguous slices.
    Each slice is sampled with probability proportional to
    ``slice_weights``.  Indices inside a chosen slice are drawn uniformly.
    This yields a balanced mix of concept-driven and uniform sampling.

    Parameters
    ----------
    dataset_size:
        Total number of samples in the dataset.
    slice_weights:
        Non-negative importance weight for each slice ``[num_slices]``.
    num_samples:
        Number of indices to yield per epoch.
    """

    def __init__(
        self,
        dataset_size: int,
        slice_weights: torch.Tensor,
        num_samples: int,
    ) -> None:
        super().__init__(None)
        if dataset_size <= 0:
            raise ValueError(f"dataset_size must be positive, got {dataset_size}")
        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}")
        if (slice_weights < 0).any():
            raise ValueError("slice_weights must be non-negative")

        self.dataset_size = dataset_size
        self.slice_weights = slice_weights.float()
        self.num_samples = num_samples
        self.num_slices = slice_weights.numel()

        # Compute contiguous slice boundaries.
        base = dataset_size // self.num_slices
        rem = dataset_size % self.num_slices
        self.slice_sizes: list[int] = []
        self.slice_starts: list[int] = []
        start = 0
        for i in range(self.num_slices):
            size = base + (1 if i < rem else 0)
            self.slice_starts.append(start)
            self.slice_sizes.append(size)
            start += size

        # Normalised sampling probabilities.
        total_weight = self.slice_weights.sum().item()
        if total_weight == 0.0:
            # Fallback to uniform over slices.
            self.slice_probs = torch.ones(self.num_slices) / self.num_slices
        else:
            self.slice_probs = self.slice_weights / total_weight

    def __iter__(self):
        """Yield ``num_samples`` indices according to the slice distribution."""
        # Sample which slice each index belongs to.
        sampled_slices = torch.multinomial(
            self.slice_probs,
            num_samples=self.num_samples,
            replacement=True,
        )
        for s in sampled_slices:
            idx = int(s.item())
            start = self.slice_starts[idx]
            size = self.slice_sizes[idx]
            # Uniformly pick one element inside the slice.
            offset = int(torch.randint(0, size, (1,)).item())
            yield start + offset

    def __len__(self) -> int:
        return self.num_samples
