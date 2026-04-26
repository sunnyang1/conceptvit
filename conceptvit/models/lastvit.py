from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from timm.layers import trunc_normal_

from conceptvit.models.base import BaseModule


def _channel_lowpass_filter(x: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    """Apply a 1-D average-pooling low-pass filter along the embedding (channel) dimension.

    Args:
        x: Tensor of shape ``[B, N, D]``.
        kernel_size: Size of the averaging window. Defaults to 3.

    Returns:
        Smoothed tensor of shape ``[B, N, D]``.
    """
    B, N, D = x.shape
    # AvgPool1d expects [..., C, L]; treat each (B, N) slice as a 1-D signal of length D.
    x_reshaped = x.view(B * N, 1, D)
    smoothed = F.avg_pool1d(
        x_reshaped,
        kernel_size=kernel_size,
        stride=1,
        padding=kernel_size // 2,
        count_include_pad=True,
    )
    return smoothed.view(B, N, D)


def _compute_stability_score(
    raw: torch.Tensor,
    smoothed: torch.Tensor,
    tau: torch.Tensor,
) -> torch.Tensor:
    """Compute stability score as ``exp(-L2_deviation / tau)``.

    Args:
        raw: Original features ``[B, N, D]``.
        smoothed: Low-pass filtered features ``[B, N, D]``.
        tau: Learnable positive scalar, clamped to ``>= 1e-6``.

    Returns:
        Stability scores of shape ``[B, N]`` in range ``(0, 1]``.
    """
    deviation = torch.norm(raw - smoothed, dim=-1)
    # Normalise by sqrt(dim) so that tau=1.0 is a sensible initial
    # temperature regardless of embedding dimension.
    dim = raw.size(-1)
    deviation = deviation / math.sqrt(dim)
    return torch.exp(-deviation / tau.clamp(min=1e-6))


class PatchEmbed(nn.Module):
    """Image to patch embedding via a strided convolution.

    Args:
        img_size: Input image spatial size. Defaults to 224.
        patch_size: Patch spatial size. Defaults to 16.
        in_chans: Number of input channels. Defaults to 3.
        embed_dim: Embedding dimension. Defaults to 768.
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
    ) -> None:
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2

        self.proj = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Image tensor ``[B, C, H, W]``.

        Returns:
            Patch embeddings ``[B, N, D]`` where ``N = (H/p)*(W/p)``.
        """
        x = self.proj(x)  # [B, D, H/p, W/p]
        x = rearrange(x, "b d h w -> b (h w) d")
        return x


class MultiHeadSelfAttention(nn.Module):
    """Standard multi-head self-attention (MHSA) with pre-normalization.

    Args:
        dim: Embedding dimension.
        num_heads: Number of attention heads. Defaults to 12.
        attn_drop: Attention dropout rate. Defaults to 0.0.
        proj_drop: Output projection dropout rate. Defaults to 0.0.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 12,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor ``[B, N, D]``.

        Returns:
            Output tensor ``[B, N, D]``.
        """
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, H, N, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale  # [B, H, N, N]
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out


class MLP(nn.Module):
    """Two-layer MLP with GELU activation and dropout.

    Args:
        in_features: Input dimension.
        hidden_features: Hidden dimension. Defaults to ``in_features * 4``.
        drop: Dropout rate. Defaults to 0.0.
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        hidden_features = hidden_features or in_features * 4
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor ``[B, N, D]``.

        Returns:
            Output tensor ``[B, N, D]``.
        """
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


class TransformerBlock(nn.Module):
    """Standard pre-normalization Transformer block.

    Comprises multi-head self-attention and an MLP, each wrapped
    by layer normalization and a residual shortcut.

    Args:
        dim: Embedding dimension.
        num_heads: Number of attention heads.
        mlp_ratio: MLP hidden dim multiplier. Defaults to 4.
        drop: Dropout rate for MLP and projection. Defaults to 0.0.
        attn_drop: Attention dropout rate. Defaults to 0.0.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        attn_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = MultiHeadSelfAttention(
            dim=dim,
            num_heads=num_heads,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = MLP(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            drop=drop,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor ``[B, N, D]``.

        Returns:
            Output tensor ``[B, N, D]``.
        """
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class LaStViT(BaseModule):
    """LaSt-ViT backbone: patch embedding + Transformer blocks + stability-aware aggregation.

    Outputs per-patch features together with a learnable stability score
    that measures how "stable" each patch embedding is after a channel-wise
    low-pass filter.

    Args:
        img_size: Input image size. Defaults to 224.
        patch_size: Patch size. Defaults to 16.
        in_chans: Number of input channels. Defaults to 3.
        embed_dim: Patch embedding dimension. Defaults to 768.
        depth: Number of Transformer blocks. Defaults to 12.
        num_heads: Number of attention heads. Defaults to 12.
        mlp_ratio: MLP hidden dim multiplier. Defaults to 4.
        drop_rate: Dropout rate. Defaults to 0.1.
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.1,
    ) -> None:
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads

        # 1. Patch embedding
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
        )

        # 2. Positional embedding (learnable 1-D)
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches, embed_dim)
        )

        # 3. Transformer blocks
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    drop=drop_rate,
                    attn_drop=0.0,
                )
                for _ in range(depth)
            ]
        )

        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

        # 4. Learnable temperature for stability computation
        self.tau = nn.Parameter(torch.tensor(1.0))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize weights with ``trunc_normal_`` and set ``tau = 1.0``."""
        super().reset_parameters()
        trunc_normal_(self.pos_embed, std=0.02)
        nn.init.constant_(self.tau, 1.0)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Input image tensor ``[B, 3, H, W]``.

        Returns:
            A tuple of:
                - patches: Patch feature tensor ``[B, N, D]``.
                - stability: Stability score tensor ``[B, N]`` in ``(0, 1]``.
        """
        # Patch embedding: [B, 3, H, W] -> [B, N, D]
        x = self.patch_embed(x)
        x = x + self.pos_embed

        # Transformer blocks
        for block in self.blocks:
            x = block(x)

        x = self.norm(x)

        # Compute stability scores
        stability = self.compute_stability(x)
        return x, stability

    def compute_stability(self, features: torch.Tensor) -> torch.Tensor:
        """Compute per-patch stability scores.

        Applies a channel-wise low-pass filter (1-D average pool, kernel=3)
        along the embedding dimension, measures L2 deviation from the raw
        features, and maps it through an exponential decay with a learnable
        temperature ``tau``.

        Args:
            features: Patch feature tensor ``[B, N, D]``.

        Returns:
            Stability scores ``[B, N]``; higher values mean more stable patches.
        """
        smoothed = _channel_lowpass_filter(features, kernel_size=3)
        return _compute_stability_score(features, smoothed, self.tau)

    def selective_aggregate(
        self,
        features: torch.Tensor,
        stability: torch.Tensor,
        k_ratio: float = 0.15,
    ) -> torch.Tensor:
        """Aggregate top-k most stable patches into a single vector per sample.

        Args:
            features: Patch feature tensor ``[B, N, D]``.
            stability: Stability score tensor ``[B, N]``.
            k_ratio: Fraction of patches to keep. Defaults to 0.15.

        Returns:
            Aggregated feature vector ``[B, D]``.
        """
        B, N, D = features.shape
        k = max(1, int(N * k_ratio))

        # Top-k by stability: values [B, k], indices [B, k]
        topk_values, topk_indices = torch.topk(stability, k, dim=1)

        # Gather selected features: [B, k, D]
        topk_indices_expanded = topk_indices.unsqueeze(-1).expand(-1, -1, D)
        selected_features = torch.gather(features, 1, topk_indices_expanded)

        # Weighted aggregation
        weights = topk_values.unsqueeze(-1)  # [B, k, 1]
        weighted_sum = (weights * selected_features).sum(dim=1)  # [B, D]
        denom = weights.sum(dim=1).squeeze(-1).clamp(min=1e-6)  # [B]
        aggregated = weighted_sum / denom.unsqueeze(-1)
        return aggregated

    def get_flops(self, input_shape: tuple[int, ...]) -> int:
        """Compute approximate FLOPs for LaSt-ViT.

        Args:
            input_shape: ``(B, C, H, W)``.

        Returns:
            Estimated integer FLOP count.
        """
        if len(input_shape) != 4:
            return super().get_flops(input_shape)

        B, C, H, W = input_shape
        N = (H // self.patch_size) * (W // self.patch_size)
        D = self.embed_dim
        Hn = self.num_heads
        hd = D // Hn

        # Patch embedding conv
        patch_flops = B * C * D * H * W  # roughly: kernel*patches conv

        # Positional add (negligible, skip)

        # Per-block FLOPs
        # MHSA: QKV projection + QK^T + softmax + attention @ V + output proj
        qkv_proj = B * N * D * 3 * D
        attn_scores = B * Hn * N * N * hd
        attn_apply = B * Hn * N * N * hd
        out_proj = B * N * D * D
        mlp_fc1 = B * N * D * (D * 4)
        mlp_fc2 = B * N * (D * 4) * D
        block_flops = qkv_proj + attn_scores + attn_apply + out_proj + mlp_fc1 + mlp_fc2

        total = patch_flops + self.depth * block_flops

        # Stability compute: low-pass + L2 norm + exp (small, skip)
        # selective_aggregate not counted in backbone forward
        return int(total)
