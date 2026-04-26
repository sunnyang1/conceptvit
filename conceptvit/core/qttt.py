"""Query-Time Test-Time Training (QTTT) adapter for dynamic attention alignment.

Optimises the query projection at inference time so that attention mass is
concentrated on target keys / KDA state dimensions.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class QTTTAdapter(nn.Module):
    """Adapter that performs local gradient-based refinement of ``W_q``.

    During ``adapt`` the key/value projections are treated as constants; only
    the query linear layer is updated to maximise attention mass on the
    provided target keys.

    Parameters
    ----------
    w_q:
        The query ``nn.Linear`` module to optimise in-place.
    num_steps:
        Number of inner-loop gradient steps.
    lr:
        Learning rate for the Adam inner optimiser.
    """

    def __init__(
        self,
        w_q: nn.Linear,
        num_steps: int = 3,
        lr: float = 1e-4,
    ) -> None:
        super().__init__()
        self.w_q = w_q
        self.num_steps = num_steps
        self.lr = lr
        # Inner optimiser owns *only* w_q parameters.
        self.inner_optimiser = torch.optim.Adam(w_q.parameters(), lr=lr)

    def adapt(
        self,
        query_input: torch.Tensor,
        target_keys: torch.Tensor,
    ) -> torch.Tensor:
        """Optimise ``W_q`` so that attention mass on ``target_keys`` is maximised.

        The attention score is ``softmax(Q @ K.T)``.  We maximise the total
        probability mass assigned to the target keys (negative cross-entropy with
        a uniform target distribution over the keys).

        Parameters
        ----------
        query_input:
            Query token embeddings ``[B, D]``.
        target_keys:
            Target key embeddings ``[K, D]``.

        Returns
        -------
        torch.Tensor
            Adapted query embeddings ``[B, D]`` after ``num_steps`` optimisation
            steps.
        """
        # Save original parameter state so we can restore after adaptation.
        original_w_q = self.w_q.weight.data.clone()
        if self.w_q.bias is not None:
            original_b_q = self.w_q.bias.data.clone()
        else:
            original_b_q = None

        for _ in range(self.num_steps):
            self.inner_optimiser.zero_grad()

            # Forward through w_q.
            q = self.w_q(query_input)  # [B, D]

            # Attention logits [B, K].
            logits = q @ target_keys.t()
            attn = torch.softmax(logits, dim=-1)  # [B, K]

            # Loss: maximise entropy-weighted mass on targets.
            # Equivalent to minimising negative log-probability of a uniform
            # target over the keys.
            target_probs = torch.ones_like(attn) / attn.size(-1)
            loss = -(attn * target_probs).sum()
            loss.backward()
            self.inner_optimiser.step()

        adapted_query = self.w_q(query_input).detach()

        # Restore original parameters so the global model is not permanently
        # modified by a single adaptation call.
        self.w_q.weight.data.copy_(original_w_q)
        if original_b_q is not None and self.w_q.bias is not None:
            self.w_q.bias.data.copy_(original_b_q)

        return adapted_query

    def adapt_kda(
        self,
        query_input: torch.Tensor,
        target_concept_dim: int,
        kda_state_S: torch.Tensor,
    ) -> torch.Tensor:
        """QTTT variant for Kimi-Differential Attention (KDA) state alignment.

        Maximises the scalar value at ``target_concept_dim`` of
        ``query @ kda_state_S`` via local gradient ascent on ``W_q``.

        Parameters
        ----------
        query_input:
            Query embeddings ``[B, D]``.
        target_concept_dim:
            Index of the concept dimension to maximise.
        kda_state_S:
            KDA state tensor ``[B, D, D]``.

        Returns
        -------
        torch.Tensor
            Adapted query embeddings ``[B, D]``.
        """
        if target_concept_dim < 0 or target_concept_dim >= query_input.size(-1):
            raise ValueError(
                f"target_concept_dim ({target_concept_dim}) out of bounds for D={query_input.size(-1)}"
            )

        # Snapshot original parameters.
        original_w_q = self.w_q.weight.data.clone()
        if self.w_q.bias is not None:
            original_b_q = self.w_q.bias.data.clone()
        else:
            original_b_q = None

        for _ in range(self.num_steps):
            self.inner_optimiser.zero_grad()

            q = self.w_q(query_input)  # [B, D]
            # Contract query with KDA state: [B, D] @ [B, D, D] -> [B, D]
            # Using einsum for clarity.
            q_s = torch.einsum("bd,bdd->bd", q, kda_state_S)
            target_vals = q_s[:, target_concept_dim]  # [B]

            # Maximise target_vals => minimise negative mean.
            loss = -target_vals.mean()
            loss.backward()
            self.inner_optimiser.step()

        adapted_query = self.w_q(query_input).detach()

        # Restore.
        self.w_q.weight.data.copy_(original_w_q)
        if original_b_q is not None and self.w_q.bias is not None:
            self.w_q.bias.data.copy_(original_b_q)

        return adapted_query
