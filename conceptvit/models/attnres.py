from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from conceptvit.models.base import BaseModule


class PseudoQuery(nn.Module):
    r"""Learnable pseudo-query matrix for cross-layer attention.

    Maintains a square matrix :math:`P_l \in \mathbb{R}^{D \times D}`
    that transforms a hidden state into a pseudo-query for attending
    across earlier layer outputs.

    Args:
        dim: Feature dimension :math:`D`.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim: int = dim
        # P_l initialised as 0.01 * identity per SPEC §4.4
        self.P_l: nn.Parameter = nn.Parameter(torch.eye(dim) * 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the pseudo-query transformation.

        Args:
            x: Tensor of shape ``[..., D]``.

        Returns:
            Transformed tensor of shape ``[..., D]``.
        """
        return x @ self.P_l


class _MLP(nn.Module):
    """Lightweight MLP used inside :class:`FullAttentionResidual`.

    Applies a single hidden-layer feed-forward network with GELU
    activation and dropout for the residual branch ``f``.

    Args:
        dim: Input / output dimension.
        hidden_dim: Hidden layer width (default ``dim * 4``).
        dropout: Dropout probability (default ``0.1``).
    """

    def __init__(self, dim: int, hidden_dim: int | None = None, dropout: float = 0.1) -> None:
        super().__init__()
        if hidden_dim is None:
            hidden_dim = dim * 4
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Tensor of shape ``[..., D]``.

        Returns:
            Tensor of shape ``[..., D]``.
        """
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        return x


class FullAttentionResidual(BaseModule):
    r"""Full Attention Residual (AttnRes) module.

    Implements deep aggregation across all ViT layer outputs using
    learnable pseudo-query matrices. In **block mode** the layers are
    partitioned into ``num_blocks`` groups; aggregation is local within
    each block and a summary (the raw last-layer output of the block)
    is propagated to the next block.

    The progressive update rule is:

    .. math::

        h_0 &= V_0 \\
        h_l &= h_{l-1} + f(V_l) + \sum_{i=0}^{l-1}
               \text{softmax}(h_{l-1} P_i \, V_i^{\top}) \, V_i

    where :math:`V_i` is the raw output of layer :math:`i` and
    :math:`P_i` is the :math:`i`-th :class:`PseudoQuery` matrix.

    In block mode the summation index :math:`i` is restricted to the
    same block.

    Args:
        dim: Feature dimension :math:`D`.
        num_blocks: Number of aggregation blocks (default ``4``).
        num_layers: Total number of transformer layers to aggregate
            (default ``12``).
        dropout: Dropout for the internal MLP branch (default ``0.1``).
    """

    def __init__(
        self,
        dim: int,
        num_blocks: int = 4,
        num_layers: int = 12,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.dim: int = dim
        self.num_blocks: int = num_blocks
        self.num_layers: int = num_layers
        self.layers_per_block: int = num_layers // num_blocks

        # One pseudo-query matrix per layer
        self.pseudo_queries: nn.ModuleList = nn.ModuleList(
            [PseudoQuery(dim) for _ in range(num_layers)]
        )

        # Shared MLP for the residual branch f(V_l)
        self.mlp: _MLP = _MLP(dim, hidden_dim=dim * 4, dropout=dropout)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialise module parameters."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _cross_attention(
        self,
        h_prev: torch.Tensor,
        V_i: torch.Tensor,
        pseudo_query: PseudoQuery,
    ) -> torch.Tensor:
        """Compute cross-attention from ``h_prev`` onto ``V_i``.

        Args:
            h_prev: Current aggregated state ``[B, N, D]``.
            V_i: Raw layer output ``[B, N, D]``.
            pseudo_query: :class:`PseudoQuery` instance for this layer.

        Returns:
            Cross-attended output ``[B, N, D]``.
        """
        # h_prev @ P_i  →  [B, N, D]
        q = pseudo_query(h_prev)
        # attention scores: q @ V_i^T  →  [B, N, N]
        scores = q @ V_i.transpose(-2, -1)
        # Scale by sqrt(D) for numerical stability
        scores = scores / math.sqrt(self.dim)
        attn = F.softmax(scores, dim=-1)  # [B, N, N]
        out = attn @ V_i  # [B, N, D]
        return out

    def _aggregate_block(
        self,
        layers_output_list: list[torch.Tensor],
        block_idx: int,
        h_start: torch.Tensor,
    ) -> torch.Tensor:
        """Aggregate layers inside a single block.

        Args:
            layers_output_list: List of raw layer outputs ``[B, N, D]``,
                length = ``num_layers``.
            block_idx: Zero-based block index.
            h_start: Starting hidden state for this block ``[B, N, D]``.

        Returns:
            Aggregated state at the end of the block ``[B, N, D]``.
        """
        block_start = block_idx * self.layers_per_block
        block_end = min((block_idx + 1) * self.layers_per_block, self.num_layers)

        h = h_start
        for l in range(block_start + 1, block_end):
            # Residual branch f(V_l)
            f_branch = self.mlp(layers_output_list[l])

            # Cross-attention over all earlier layers in the same block
            cross_attn = torch.zeros_like(h)
            for i in range(block_start, l):
                cross_attn = cross_attn + self._cross_attention(
                    h,
                    layers_output_list[i],
                    self.pseudo_queries[i],
                )

            h = h + f_branch + cross_attn

        return h

    def forward(self, layers_output_list: list[torch.Tensor]) -> torch.Tensor:
        """Deep-aggregate a stack of layer outputs.

        Args:
            layers_output_list: List of ``num_layers`` tensors, each
                of shape ``[B, N, D]``.

        Returns:
            Aggregated feature tensor of shape ``[B, N, D]``.
        """
        if len(layers_output_list) != self.num_layers:
            raise ValueError(
                f"Expected {self.num_layers} layer outputs, got {len(layers_output_list)}"
            )

        # Global deep aggregation (non-block mode fallback logic is
        # folded into a single-block path when num_blocks == 1)
        h: torch.Tensor = layers_output_list[0]

        for b in range(self.num_blocks):
            if b == 0:
                h_start = h
            else:
                # Cross-block summary: last raw layer of previous block
                summary_idx = b * self.layers_per_block - 1
                h_start = layers_output_list[summary_idx]

            h = self._aggregate_block(layers_output_list, b, h_start)

        return h

    def get_flops(self, input_shape: tuple[int, ...]) -> int:
        """Estimate FLOPs for a full forward pass.

        Args:
            input_shape: Unused; the FLOP count depends on ``num_layers``,
                ``num_blocks``, ``dim``, and the sequence length ``N``
                inferred from the actual forward pass.

        Returns:
            Rough FLOP estimate.
        """
        # This is a coarse estimate. Exact FLOPs depend on N from runtime.
        # For each layer l we do:
        #   - MLP: ~2 * D * 4D * N  (two linear layers)
        #   - Cross-attn per i: 2 * N^2 * D (score + weighted sum)
        # Average number of preceding layers per block ~ layers_per_block / 2
        flops_per_layer = 0
        layers_per_block = self.layers_per_block
        avg_preceding = layers_per_block // 2
        # MLP
        flops_per_layer += 2 * self.dim * (self.dim * 4)  # per token
        # Cross-attention (per preceding layer)
        flops_per_layer += avg_preceding * 2 * self.dim  # N^2 scaling omitted; per-token estimate
        total = flops_per_layer * self.num_layers
        return total
