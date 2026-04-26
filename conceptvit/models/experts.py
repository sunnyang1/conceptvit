from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from conceptvit.models.base import BaseModule


class ExpertMLP(BaseModule):
    """Narrow-deep MLP expert network.

    A sequence of hidden layers that projects from ``dim`` down to
    ``width``, processes through ``depth`` hidden layers, and projects
    back to ``dim``. Each hidden layer consists of ``Linear + GELU +
    Dropout``.

    Args:
        dim: Input / output dimension.
        depth: Number of hidden layers (default ``2``).
        width: Hidden dimension (default ``256``).
        dropout: Dropout probability (default ``0.1``).
    """

    def __init__(
        self,
        dim: int,
        depth: int = 2,
        width: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.dim: int = dim
        self.depth: int = depth
        self.width: int = width

        layers: list[nn.Module] = []
        in_dim = dim
        for i in range(depth):
            out_dim = width if i < depth - 1 else dim
            layers.append(nn.Linear(in_dim, out_dim))
            if i < depth - 1:
                layers.append(nn.GELU())
                layers.append(nn.Dropout(dropout))
            in_dim = out_dim
        self.net = nn.Sequential(*layers)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialise linear layers with truncated normal."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape ``[..., D]``.

        Returns:
            Output tensor of shape ``[..., D]``.
        """
        return self.net(x)

    def get_flops(self, input_shape: tuple[int, ...]) -> int:
        """Estimate FLOPs.

        Args:
            input_shape: Shape ``(..., D)``.

        Returns:
            FLOP count.
        """
        d = self.dim
        w = self.width
        depth = self.depth
        numel = 1
        for s in input_shape[:-1]:
            numel *= s
        # Each linear layer: 2 * in * out per token
        flops = 0
        flops += numel * 2 * d * w  # first projection
        for _ in range(depth - 1):
            flops += numel * 2 * w * w
        if depth > 1:
            flops += numel * 2 * w * d  # last projection back
        return int(flops)


class ExpertTransformer(BaseModule):
    """Lightweight Transformer expert.

    Stacked ``depth`` transformer blocks. Each block contains
    multi-head self-attention (MHSA), an MLP, LayerNorm, and residual
    connections. Designed for small-scale expert computation.

    Args:
        dim: Feature dimension.
        depth: Number of transformer blocks (default ``2``).
        num_heads: Number of attention heads (default ``4``).
        mlp_ratio: MLP hidden width ratio relative to ``dim``
            (default ``4.0``).
        dropout: Dropout probability (default ``0.1``).
    """

    def __init__(
        self,
        dim: int,
        depth: int = 2,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.dim: int = dim
        self.depth: int = depth
        self.num_heads: int = num_heads
        self.mlp_ratio: float = mlp_ratio

        self.blocks = nn.ModuleList([
            _ExpertTransformerBlock(dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialise parameters."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape ``[B, N, D]`` or ``[B, D]``.

        Returns:
            Output tensor with the same shape as input.
        """
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x

    def get_flops(self, input_shape: tuple[int, ...]) -> int:
        """Estimate FLOPs.

        Args:
            input_shape: Shape ``(B, N, D)`` or ``(B, D)``.

        Returns:
            FLOP count.
        """
        if len(input_shape) == 2:
            b, d = input_shape
            n = 1
        else:
            b, n, d = input_shape
        # MHSA: 4 * B * N^2 * D per block (q,k,v proj + attention + out proj)
        # MLP: 2 * B * N * D * (mlp_ratio * D)
        attn_flops = 4 * b * n * n * d
        mlp_flops = 2 * b * n * d * int(self.mlp_ratio * d)
        per_block = attn_flops + mlp_flops
        return int(per_block * self.depth)


class _ExpertTransformerBlock(nn.Module):
    """Single transformer block for :class:`ExpertTransformer`."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float,
        dropout: float,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward with pre-norm residual."""
        # Self-attention
        if x.dim() == 2:
            # [B, D] -> add a sequence dimension for MHSA
            x_seq = x.unsqueeze(1)  # [B, 1, D]
            attn_out, _ = self.attn(
                self.norm1(x_seq),
                self.norm1(x_seq),
                self.norm1(x_seq),
            )
            x = x + attn_out.squeeze(1)
        else:
            attn_out, _ = self.attn(
                self.norm1(x),
                self.norm1(x),
                self.norm1(x),
            )
            x = x + attn_out
        # MLP
        x = x + self.mlp(self.norm2(x))
        return x


class ExpertPool(nn.ModuleDict):
    """Dynamic pool of expert networks keyed by concept index.

    Experts are created on demand via :meth:`create_expert` and
    stored in an ``nn.ModuleDict`` so that PyTorch tracks their
    parameters. The :meth:`forward` call computes the Top-K expert
    outputs in parallel and aggregates them with the provided routing
    weights.

    Args:
        dim: Feature dimension shared by all experts.
        num_experts: Initial hint for capacity (default ``0``).
            Experts are created dynamically; this value does not
            pre-allocate anything.
    """

    def __init__(self, dim: int, num_experts: int = 0) -> None:
        super().__init__()
        self.dim: int = dim
        self._num_experts_hint: int = num_experts

    def create_expert(
        self,
        concept_id: int,
        expert_type: str = "mlp",
        **kwargs: Any,
    ) -> None:
        """Create and register a new expert for ``concept_id``.

        If an expert already exists for ``concept_id`` it is replaced.

        Args:
            concept_id: Integer concept index used as the dict key.
            expert_type: One of ``"mlp"`` or ``"transformer"``.
            **kwargs: Additional arguments forwarded to the expert
                constructor (e.g. ``depth``, ``width``, ``num_heads``).
        """
        key = str(concept_id)
        if expert_type == "mlp":
            expert = ExpertMLP(self.dim, **kwargs)
        elif expert_type == "transformer":
            expert = ExpertTransformer(self.dim, **kwargs)
        else:
            raise ValueError(f"Unknown expert_type: {expert_type}")
        self[key] = expert

    def _get_expert_output(
        self,
        x: torch.Tensor,
        expert_key: str,
    ) -> torch.Tensor:
        """Dispatch ``x`` to a single expert by key.

        Args:
            x: Input tensor ``[B, D]``.
            expert_key: String key into ``self``.

        Returns:
            Expert output ``[B, D]``.
        """
        return self[expert_key](x)

    def forward(
        self,
        x: torch.Tensor,
        expert_indices: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the weighted Top-K expert outputs.

        For each batch sample the ``k`` experts indexed by
        ``expert_indices`` are evaluated and combined with
        ``weights``.

        Args:
            x: Input features of shape ``[B, D]``.
            expert_indices: Integer expert indices of shape ``[B, K]``.
            weights: Routing weights of shape ``[B, K]``, softmax-normalised.

        Returns:
            Aggregated expert output of shape ``[B, D]``.
        """
        batch_size, k = expert_indices.shape
        output = torch.zeros(batch_size, self.dim, device=x.device, dtype=x.dtype)

        for slot in range(k):
            indices = expert_indices[:, slot]  # [B]
            # Group by expert to minimise redundant forward calls
            unique_experts = torch.unique(indices).tolist()
            for eid in unique_experts:
                mask = indices == eid  # [B] bool
                if not mask.any():
                    continue
                key = str(int(eid))
                if key not in self:
                    # Fallback: if expert does not exist, treat as identity
                    expert_out = x[mask]
                else:
                    expert_out = self[key](x[mask])  # [masked_B, D]
                # Weighted accumulation
                w = weights[:, slot:slot + 1]  # [B, 1]
                output[mask] = output[mask] + w[mask] * expert_out

        return output
