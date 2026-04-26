"""Core stability computation utilities for ConceptViT.

Provides pure functions for channel-wise low-pass filtering, stability score
computation, and top-k masking — all tensorised with no Python loops.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def channel_lowpass_filter(x: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    """Apply a 1-D average pooling filter along the feature dimension.

    Parameters
    ----------
    x:
        Input tensor of shape ``[B, N, D]``.
    kernel_size:
        Size of the averaging window. Must be odd for symmetric padding.

    Returns
    -------
    torch.Tensor
        Smoothed tensor of shape ``[B, N, D]`` with same length as input.
    """
    if kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be odd, got {kernel_size}")

    b, n, d = x.shape
    # Reshape to [B*N, 1, D] so that Conv1d operates along the last dimension.
    x_reshaped = x.reshape(b * n, 1, d)

    # Build a uniform kernel and normalise.
    weight = torch.ones(1, 1, kernel_size, device=x.device, dtype=x.dtype)
    weight = weight / kernel_size

    # Replicate padding keeps boundary values stable.
    pad = kernel_size // 2
    x_padded = F.pad(x_reshaped, (pad, pad), mode="replicate")

    smoothed = F.conv1d(x_padded, weight)
    return smoothed.reshape(b, n, d)


def compute_stability_score(
    raw: torch.Tensor, smoothed: torch.Tensor, tau: float
) -> torch.Tensor:
    """Compute exponential stability score from L2 deviation.

    The deviation is measured per-token as the L2 norm between the raw and
    smoothed representations.  The score is ``exp(-deviation / tau)``, yielding
    values in ``(0, 1]`` where higher means more stable.

    Parameters
    ----------
    raw:
        Original tensor, shape ``[..., D]``.
    smoothed:
        Low-pass filtered tensor, same shape as ``raw``.
    tau:
        Temperature scalar.  Must be positive.

    Returns
    -------
    torch.Tensor
        Stability scores with shape ``[...]`` (last dimension reduced).
    """
    if tau <= 0.0:
        raise ValueError(f"tau must be positive, got {tau}")
    deviation = torch.norm(raw - smoothed, dim=-1)
    return torch.exp(-deviation / tau)


def stability_to_mask(
    stability: torch.Tensor, topk_ratio: float = 0.15
) -> torch.Tensor:
    """Return a boolean mask marking the top-``k`` stable positions.

    Parameters
    ----------
    stability:
        Stability scores, shape ``[..., N]``.
    topk_ratio:
        Fraction of positions to keep.  Must be in ``(0, 1]``.

    Returns
    -------
    torch.Tensor
        Bool mask of the same shape as ``stability``.
    """
    if not 0.0 < topk_ratio <= 1.0:
        raise ValueError(f"topk_ratio must be in (0, 1], got {topk_ratio}")

    num_tokens = stability.size(-1)
    k = max(1, int(num_tokens * topk_ratio))

    # torch.topk along the last dimension.
    topk_values, topk_indices = torch.topk(stability, k, dim=-1)
    # Silence unused-variable lint by referencing topk_values explicitly.
    _ = topk_values

    mask = torch.zeros_like(stability, dtype=torch.bool)
    mask.scatter_(-1, topk_indices, True)
    return mask
