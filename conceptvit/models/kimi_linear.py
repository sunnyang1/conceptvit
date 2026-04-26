from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from timm.layers import trunc_normal_

from conceptvit.models.base import BaseModule


class KDA(nn.Module):
    r"""Kernelized Dynamic Attention (KDA).

    Implements a recurrent state update inspired by fast-weight / dynamic
    attention mechanisms.  For each sequence position ``t`` the state
    ``S_t \in \mathbb{R}^{D \times D}`` is updated as

    .. math::

        S_t = (I - \beta_t k_t k_t^T) \, \mathrm{Diag}(\alpha_t) \, S_{t-1}
              + \beta_t k_t v_t^T

    where :math:`\alpha_t = \sigma(W_\alpha x_t)` (channel-level) and
    :math:`\beta_t = \sigma(W_\beta x_t)` (scalar).  The output at step
    ``t`` is :math:`o_t = q_t S_t`.

    Complexity is :math:`O(N \cdot D^2)` — linear in sequence length ``N``.

    Args:
        dim: Embedding dimension :math:`D`.
        num_heads: Number of attention heads (used for output projection).
            Defaults to 8.
    """

    def __init__(self, dim: int, num_heads: int = 8) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert dim % num_heads == 0, "dim must be divisible by num_heads"

        # Projections for gating signals (operate on the key as the token proxy)
        self.W_alpha = nn.Linear(dim, dim, bias=True)
        self.W_beta = nn.Linear(dim, 1, bias=True)

        # Output projection
        self.out_proj = nn.Linear(dim, dim, bias=True)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize weights."""
        nn.init.xavier_uniform_(self.W_alpha.weight)
        nn.init.zeros_(self.W_alpha.bias)
        nn.init.xavier_uniform_(self.W_beta.weight)
        nn.init.zeros_(self.W_beta.bias)
        trunc_normal_(self.out_proj.weight, std=0.02)
        if self.out_proj.bias is not None:
            nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        state_S: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            q: Query tensor ``[B, N, D]``.
            k: Key tensor ``[B, N, D]``.
            v: Value tensor ``[B, N, D]``.
            state_S: Previous state ``[B, D, D]`` or ``None`` (init as zeros).

        Returns:
            A tuple of:
                - output: ``[B, N, D]``.
                - new_state_S: ``[B, D, D]`` (the state after the last token).
        """
        B, N, D = q.shape

        if state_S is None:
            state_S = torch.zeros(B, D, D, device=q.device, dtype=q.dtype)

        # Compute gating signals from keys
        alpha = torch.sigmoid(self.W_alpha(k))  # [B, N, D]
        beta = torch.sigmoid(self.W_beta(k))      # [B, N, 1]

        outputs: list[torch.Tensor] = []
        S = state_S
        for t in range(N):
            a_t = alpha[:, t, :]          # [B, D]
            b_t = beta[:, t, :]           # [B, 1]
            k_t = k[:, t, :]              # [B, D]
            v_t = v[:, t, :]              # [B, D]

            # Diag(alpha_t) as element-wise multiplier on rows of S
            # S: [B, D, D]; a_t: [B, D] -> a_t.unsqueeze(-1): [B, D, 1]
            aS = a_t.unsqueeze(-1) * S     # [B, D, D]

            # (I - beta_t * k_t k_t^T) * aS
            # k_t k_t^T @ aS  = k_t (k_t^T @ aS)
            # k_t^T @ aS: [B, D] @ [B, D, D] -> [B, D]
            kt_aS = torch.einsum("bd,bde->be", k_t, aS)  # [B, D]
            kkT_aS = torch.einsum("bd,be->bde", k_t, kt_aS)  # [B, D, D]
            term1 = aS - b_t.unsqueeze(-1) * kkT_aS  # [B, D, D]

            # beta_t * k_t * v_t^T
            kv_outer_t = torch.einsum("bd,be->bde", k_t, v_t)  # [B, D, D]
            term2 = b_t.unsqueeze(-1) * kv_outer_t  # [B, D, D]

            S = term1 + term2  # [B, D, D]

            # Diag(alpha_t) as element-wise multiplier on rows of S
            # S: [B, D, D]; a_t: [B, D] -> a_t.unsqueeze(-1): [B, D, 1]
            aS = a_t.unsqueeze(-1) * S     # [B, D, D]

            # (I - beta_t * k_t k_t^T) * aS
            # k_t k_t^T @ aS  = k_t (k_t^T @ aS)
            # k_t^T @ aS: [B, D] @ [B, D, D] -> [B, D]
            kt_aS = torch.einsum("bd,bde->be", k_t, aS)  # [B, D]
            kkT_aS = torch.einsum("bd,be->bde", k_t, kt_aS)  # [B, D, D]
            term1 = aS - b_t.unsqueeze(-1) * kkT_aS  # [B, D, D]

            # beta_t * k_t * v_t^T
            kv_outer_t = torch.einsum("bd,be->bde", k_t, v_t)  # [B, D, D]
            term2 = b_t.unsqueeze(-1) * kv_outer_t  # [B, D, D]

            S = term1 + term2  # [B, D, D]

            # output_t = q_t @ S^T  (or q_t @ S)
            # q_t: [B, D], S: [B, D, D]
            q_t = q[:, t, :]  # [B, D]
            out_t = torch.einsum("bd,bde->be", q_t, S)  # [B, D]
            outputs.append(out_t)

        output = torch.stack(outputs, dim=1)  # [B, N, D]
        output = self.out_proj(output)
        return output, S


class FullMLA(nn.Module):
    """Simplified Multi-Head Latent Attention (MLA) with optional NoPE.

    Compresses keys and values into a low-dimensional latent space before
    expanding back to the full dimension for multi-head attention.

    Args:
        dim: Embedding dimension.
        num_heads: Number of attention heads. Defaults to 8.
        latent_dim: Dimension of the compressed latent space.
            Defaults to ``dim // 4``.
        use_nope: If ``True``, no positional encoding is applied.
            Defaults to ``True``.
        attn_drop: Attention dropout rate. Defaults to 0.0.
        proj_drop: Output projection dropout rate. Defaults to 0.0.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        latent_dim: int | None = None,
        use_nope: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert dim % num_heads == 0, "dim must be divisible by num_heads"

        self.latent_dim = latent_dim or (dim // 4)
        self.use_nope = use_nope

        # Query projection (full dim)
        self.q_proj = nn.Linear(dim, dim, bias=True)

        # KV compression: shared down-projection and up-projection
        self.kv_down = nn.Linear(dim, self.latent_dim, bias=True)
        self.kv_up = nn.Linear(self.latent_dim, dim, bias=True)

        # Output projection
        self.out_proj = nn.Linear(dim, dim, bias=True)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

        self.scale = self.head_dim ** -0.5

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize weights."""
        for m in (self.q_proj, self.kv_down, self.kv_up, self.out_proj):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            q: Query tensor ``[B, N, D]``.
            k: Key tensor ``[B, N, D]``.
            v: Value tensor ``[B, N, D]``.

        Returns:
            Output tensor ``[B, N, D]``.
        """
        B, N, D = q.shape

        # Project queries
        q = self.q_proj(q)  # [B, N, D]
        q = rearrange(q, "b n (h d) -> b h n d", h=self.num_heads)

        # Compress and expand K, V
        k_latent = self.kv_down(k)   # [B, N, latent_dim]
        v_latent = self.kv_down(v)   # [B, N, latent_dim]
        k_up = self.kv_up(k_latent)  # [B, N, D]
        v_up = self.kv_up(v_latent)  # [B, N, D]

        k_up = rearrange(k_up, "b n (h d) -> b h n d", h=self.num_heads)
        v_up = rearrange(v_up, "b n (h d) -> b h n d", h=self.num_heads)

        # Scaled dot-product attention
        attn = (q @ k_up.transpose(-2, -1)) * self.scale  # [B, H, N, N]
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        out = (attn @ v_up).transpose(1, 2).reshape(B, N, D)
        out = self.out_proj(out)
        out = self.proj_drop(out)
        return out


class HybridBlock(nn.Module):
    """Hybrid attention block that alternates between KDA and FullMLA.

    Uses KDA for layers where ``layer_idx % 4 < 3`` and FullMLA otherwise.
    Wrapped by layer normalization and residual connections.

    Args:
        dim: Embedding dimension.
        layer_idx: Index of this layer in the stack (determines attention type).
        num_heads: Number of attention heads. Defaults to 8.
        use_kda: Whether KDA layers are active (if ``False``, always use FullMLA).
            Defaults to ``True``.
        mlp_ratio: MLP hidden dim multiplier. Defaults to 4.
        drop: Dropout rate. Defaults to 0.0.
    """

    def __init__(
        self,
        dim: int,
        layer_idx: int,
        num_heads: int = 8,
        use_kda: bool = True,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.use_kda = use_kda

        is_kda_layer = use_kda and (layer_idx % 4 < 3)

        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        if is_kda_layer:
            self.attn = KDA(dim=dim, num_heads=num_heads)
        else:
            self.attn = FullMLA(
                dim=dim,
                num_heads=num_heads,
                attn_drop=0.0,
                proj_drop=drop,
            )
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(drop),
        )

    def forward(
        self,
        x: torch.Tensor,
        state_S: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass.

        Args:
            x: Input tensor ``[B, N, D]``.
            state_S: KDA recurrent state ``[B, D, D]`` or ``None``.
                Only used when this block contains KDA.

        Returns:
            A tuple of:
                - output: ``[B, N, D]``.
                - new_state_S: ``[B, D, D]`` if KDA, otherwise ``None``.
        """
        if isinstance(self.attn, KDA):
            # For KDA we need q, k, v from the same normalized input
            # In a self-attention setting q=k=v=norm1(x)
            normed = self.norm1(x)
            attn_out, new_S = self.attn(normed, normed, normed, state_S)
            x = x + attn_out
        else:
            # FullMLA: self-attention with q=k=v=norm1(x)
            normed = self.norm1(x)
            attn_out = self.attn(normed, normed, normed)
            x = x + attn_out
            new_S = None

        x = x + self.mlp(self.norm2(x))
        return x, new_S


class KimiLinearAttention(BaseModule):
    """Kimi Linear Attention stack: multiple HybridBlocks with KDA state support.

    Alternates between KDA (linear complexity) and FullMLA (quadratic
    complexity) layers.  KDA states can be passed in and returned for
    autoregressive / recurrent inference (e.g. qTTT adaptation).

    Args:
        dim: Embedding dimension.
        depth: Number of HybridBlocks.
        num_heads: Number of attention heads per block. Defaults to 8.
        mlp_ratio: MLP hidden dim multiplier. Defaults to 4.
        drop_rate: Dropout rate. Defaults to 0.0.
        use_kda: Enable KDA layers (otherwise all FullMLA). Defaults to ``True``.
    """

    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.0,
        use_kda: bool = True,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.num_heads = num_heads
        self.use_kda = use_kda

        self.blocks = nn.ModuleList(
            [
                HybridBlock(
                    dim=dim,
                    layer_idx=i,
                    num_heads=num_heads,
                    use_kda=use_kda,
                    mlp_ratio=mlp_ratio,
                    drop=drop_rate,
                )
                for i in range(depth)
            ]
        )

        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize weights."""
        super().reset_parameters()

    def forward(
        self,
        x: torch.Tensor,
        states_S: list[torch.Tensor] | None = None,
    ) -> Tuple[torch.Tensor, list[torch.Tensor | None]]:
        """Forward pass.

        Args:
            x: Input tensor ``[B, N, D]``.
            states_S: Optional list of KDA states, one per block.
                Each element is ``[B, D, D]`` or ``None``.  Only KDA
                blocks consume / produce states.

        Returns:
            A tuple of:
                - output: ``[B, N, D]``.
                - new_states_S: List of updated states (same length as
                  ``self.blocks``).  Entry is ``[B, D, D]`` for KDA
                  layers, ``None`` otherwise.
        """
        if states_S is None:
            states_S = [None] * self.depth

        new_states_S: list[torch.Tensor | None] = []
        for block, state in zip(self.blocks, states_S):
            x, new_state = block(x, state)
            new_states_S.append(new_state)

        x = self.norm(x)
        return x, new_states_S

    def get_flops(self, input_shape: tuple[int, ...]) -> int:
        """Compute approximate FLOPs.

        KDA layers scale linearly with ``N``; FullMLA layers scale
        quadratically with ``N``.

        Args:
            input_shape: ``(B, N, D)``.

        Returns:
            Estimated integer FLOP count.
        """
        if len(input_shape) != 3:
            return super().get_flops(input_shape)

        B, N, D = input_shape
        H = self.num_heads
        hd = D // H
        mlp_hidden = int(D * 4)
        if self.use_kda:
            kda_count = sum(1 for i in range(self.depth) if i % 4 < 3)
            mla_count = self.depth - kda_count
        else:
            kda_count = 0
            mla_count = self.depth

        # KDA per layer: Q/K/V proj (3*D*D for qkv) + O(N * D^2) state ops
        # We approximate as N * (2*D^2) for the recurrent matrix ops
        kda_flops_per_layer = (
            B * N * D * 3 * D  # qkv projections (shared from q=k=v in self-attn)
            + B * N * 2 * D * D  # recurrent S updates per step
            + B * N * D * D      # output generation q @ S
            + B * N * D * D      # out_proj
            + B * N * D * mlp_hidden  # mlp fc1
            + B * N * mlp_hidden * D  # mlp fc2
        )

        # FullMLA per layer: Q proj + KV down/up + standard attention O(N^2)
        mla_flops_per_layer = (
            B * N * D * D        # q_proj
            + B * N * D * (D // 4) * 2  # kv_down for k and v
            + B * N * (D // 4) * D * 2  # kv_up for k and v
            + B * H * N * N * hd * 2    # QK^T + attn@V
            + B * N * D * D        # out_proj
            + B * N * D * mlp_hidden  # mlp fc1
            + B * N * mlp_hidden * D  # mlp fc2
        )

        total = kda_count * kda_flops_per_layer + mla_count * mla_flops_per_layer
        return int(total)
