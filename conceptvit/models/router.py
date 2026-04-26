from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from conceptvit.models.base import BaseModule


class ConceptRouter(BaseModule):
    """Dynamic concept router with soft / hard Top-K expert selection.

    Computes cosine similarity between a CLS token (or pooled feature)
    and a set of concept centroids, then routes each sample to the
    ``top_k`` most similar concepts. During training Gumbel-Softmax
    sampling is used for differentiability; at inference time a
    deterministic Top-K is applied.

    An optional GShard-style load-balance auxiliary loss can be
    computed via :meth:`load_balance_loss`.

    Args:
        dim: Feature dimension :math:`D`.
        num_concepts: Number of concept centroids :math:`C` (default ``128``).
        top_k: Number of experts to activate per sample (default ``2``).
        temperature: Temperature for scaling similarity scores
            (default ``0.1``). Lower values make routing sharper.
        load_balance_coeff: Coefficient for the auxiliary load-balance
            loss. Set to ``0.0`` to disable (default ``0.0``).
    """

    def __init__(
        self,
        dim: int,
        num_concepts: int = 128,
        top_k: int = 2,
        temperature: float = 0.1,
        load_balance_coeff: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim: int = dim
        self.num_concepts: int = num_concepts
        self.top_k: int = top_k
        self.temperature: float = temperature
        self.load_balance_coeff: float = load_balance_coeff

    def compute_similarity(
        self,
        cls: torch.Tensor,
        concept_centers: torch.Tensor,
    ) -> torch.Tensor:
        """Compute temperature-scaled cosine similarity.

        Args:
            cls: CLS token or pooled feature of shape ``[B, D]``.
            concept_centers: Concept centroid matrix of shape ``[C, D]``.

        Returns:
            Similarity scores of shape ``[B, C]``.
        """
        # L2 normalise
        cls_norm = F.normalize(cls, p=2, dim=-1)  # [B, D]
        centers_norm = F.normalize(concept_centers, p=2, dim=-1)  # [C, D]
        # Cosine similarity
        sim = cls_norm @ centers_norm.t()  # [B, C]
        # Temperature scaling
        sim = sim / self.temperature
        return sim

    def route(
        self,
        cls: torch.Tensor,
        concept_centers: torch.Tensor,
        k: int | None = None,
        capacity_factor: float = 1.25,
    ) -> dict[str, torch.Tensor]:
        """Route each sample to its top-k concepts.

        In training mode a Gumbel-Softmax sample is drawn for
        differentiability. In eval mode a deterministic Top-K is used.

        A per-expert capacity is computed as
        ``int(B * k * capacity_factor // C + 1)``. Tokens assigned to
        experts that exceed this capacity are flagged in
        ``overflow_mask``.

        Args:
            cls: Input feature of shape ``[B, D]``.
            concept_centers: Concept centroids of shape ``[C, D]``.
            k: Number of experts to select. Defaults to ``self.top_k``.
            capacity_factor: Multiplier for per-expert capacity
                computation (default ``1.25``).

        Returns:
            Dictionary with keys:

            - ``"weights"``: ``[B, K]`` routing weights (softmax-normalised).
            - ``"expert_indices"``: ``[B, K]`` integer indices of selected experts.
            - ``"overflow_mask"``: ``[B, K]`` boolean mask, ``True`` where
              the assignment exceeds the expert capacity.
        """
        if k is None:
            k = self.top_k
        batch_size = cls.size(0)
        num_concepts = concept_centers.size(0)

        similarity = self.compute_similarity(cls, concept_centers)  # [B, C]

        if self.training:
            # Gumbel-Softmax sampling for differentiability
            uniform = torch.rand_like(similarity)
            # Clamp to avoid log(0)
            uniform = uniform.clamp(min=1e-10, max=1.0 - 1e-10)
            gumbel_noise = -torch.log(-torch.log(uniform))
            logits = similarity + gumbel_noise  # [B, C]
            weights_full = F.softmax(logits, dim=-1)  # [B, C]
            # Top-K selection on the Gumbel-perturbed distribution
            topk_vals, expert_indices = torch.topk(weights_full, k, dim=-1)  # [B, K]
            # Renormalise the selected weights
            weights = F.softmax(topk_vals, dim=-1)  # [B, K]
        else:
            # Deterministic Top-K at inference
            topk_vals, expert_indices = torch.topk(similarity, k, dim=-1)  # [B, K]
            weights = F.softmax(topk_vals, dim=-1)  # [B, K]

        # Capacity: maximum number of tokens each expert can handle
        capacity = int(batch_size * k * capacity_factor // num_concepts + 1)

        # Compute overflow mask
        overflow_mask = torch.zeros_like(expert_indices, dtype=torch.bool)
        for e_idx in range(num_concepts):
            # Find all (batch, k_slot) positions routed to expert e_idx
            mask = expert_indices == e_idx  # [B, K] bool
            total = mask.sum().item()
            if total > capacity:
                # Mark excess assignments as overflow. We keep the first
                # `capacity` and overflow the rest.
                flat_positions = mask.nonzero(as_tuple=False)  # [total, 2]
                overflow_positions = flat_positions[capacity:]
                overflow_mask[overflow_positions[:, 0], overflow_positions[:, 1]] = True

        return {
            "weights": weights,
            "expert_indices": expert_indices,
            "overflow_mask": overflow_mask,
        }

    def load_balance_loss(
        self,
        router_probs: torch.Tensor,
        expert_usage: torch.Tensor,
    ) -> torch.Tensor:
        r"""Compute the GShard-style load-balance auxiliary loss.

        The loss encourages uniform expert utilisation:

        .. math::

            \mathcal{L}_{\text{bal}} = \alpha \cdot C \cdot
            \sum_{c=1}^{C} f_c \cdot \bar{p}_c

        where :math:`f_c` is the fraction of tokens routed to expert
        :math:`c` and :math:`\bar{p}_c` is the mean router probability
        for expert :math:`c`. When ``load_balance_coeff == 0`` a
        zero tensor is returned.

        Args:
            router_probs: Router probability distribution over all
                experts, shape ``[B, C]``.
            expert_usage: Count of how many times each expert was
                selected, shape ``[C]`` (integer or float).

        Returns:
            Scalar loss tensor.
        """
        if self.load_balance_coeff == 0.0:
            return torch.tensor(0.0, device=router_probs.device, dtype=router_probs.dtype)

        num_concepts = router_probs.size(-1)
        total_tokens = expert_usage.sum() + 1e-8
        fraction_of_tokens = expert_usage / total_tokens  # [C]
        mean_router_prob = router_probs.mean(dim=0)  # [C]
        loss = self.load_balance_coeff * num_concepts * (
            fraction_of_tokens * mean_router_prob
        ).sum()
        return loss

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass (not used directly; routing is via :meth:`route`).

        This method simply returns the input unchanged so that
        ``ConceptRouter`` can be composed in ``nn.Sequential`` when
        needed.

        Args:
            x: Input tensor.

        Returns:
            The input tensor unchanged.
        """
        return x

    def get_flops(self, input_shape: tuple[int, ...]) -> int:
        """Estimate FLOPs for a routing decision.

        Args:
            input_shape: Expected shape ``(B, D)``.

        Returns:
            Estimated FLOP count.
        """
        b, d = input_shape[0], input_shape[1]
        c = self.num_concepts
        # cosine: matmul B*C*D + norms 2*B*D + 2*C*D
        flops = b * c * d + 2 * b * d + 2 * c * d
        # topk: negligible compared to matmul
        return int(flops)
