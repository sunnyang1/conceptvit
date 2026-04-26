"""Streaming Muon optimizer with AdamW fallback for 1-D parameters.

Implements the 苏剑林 (Su Jianlin) streaming Muon scheme:

1. Cache :math:`V_{t-1}` (right singular vectors, initialised as identity).
2. Each step compute :math:`MV = G^T G V_{t-1}`.
3. QR decomposition: :math:`Q, R = \text{QR}(MV)`.
4. :math:`V_t = Q`.
5. :math:`U_t = \text{ColNorm}(G V_t)`.
6. Update direction: :math:`U_t V_t^T`.

Cholesky QR acceleration is used when the matrix is well-conditioned
(``cond < 1000``).  One-dimensional parameters (biases, LayerNorm) are
automatically routed to an internal AdamW update.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch.optim.optimizer import Optimizer


class StreamingMuon(Optimizer):
    """Streaming Muon optimiser with decoupled AdamW fallback for 1-D params.

    Parameters
    ----------
    params:
        Iterable of ``torch.Tensor`` or ``dict`` s (param groups).
    lr:
        Learning rate for both Muon and AdamW parameter groups.
    momentum:
        Momentum coefficient for the EMA of gradients in Muon groups.
        Set to ``0`` to disable.  Defaults to ``0.9``.
    nesterov:
        If ``True``, the effective gradient used by Muon is
        ``grad + momentum * momentum_buffer``.  Defaults to ``False``.
    weight_decay:
        Decoupled weight-decay coefficient applied to *all* groups.
        Defaults to ``0.01``.
    adamw_betas:
        ``(beta1, beta2)`` for AdamW groups.  Defaults to ``(0.9, 0.999)``.
    adamw_eps:
        Epsilon for AdamW denominator.  Defaults to ``1e-8``.
    clip_logits:
        If a float is given, the Muon update direction is clamped to
        ``[-clip_logits, clip_logits]`` before being applied.  This is the
        *MuonClip* variant.  ``None`` disables clipping.
        Defaults to ``None``.

    Notes
    -----
    The optimizer automatically partitions the parameter list:

    * Parameters with ``ndim >= 2`` (weights, convolutions) use the streaming
      Muon orthogonal update.
    * Parameters with ``ndim == 1`` (biases, normalisation scales/shifts)
      use AdamW.

    When the user supplies custom parameter groups (list of dicts), each
    group is split in-place into a Muon sub-group and an AdamW sub-group,
    preserving all group-level hyper-parameters.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        momentum: float = 0.9,
        nesterov: bool = False,
        weight_decay: float = 0.01,
        adamw_betas: tuple[float, float] = (0.9, 0.999),
        adamw_eps: float = 1e-8,
        clip_logits: float | None = None,
    ) -> None:
        defaults: dict[str, Any] = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
            clip_logits=clip_logits,
            is_muon=False,
        )

        param_groups: list[dict[str, Any]] = []

        # ------------------------------------------------------------------
        # Case 1 – user already passed parameter groups (list of dicts)
        # ------------------------------------------------------------------
        if (
            isinstance(params, (list, tuple))
            and len(params) > 0
            and isinstance(params[0], dict)
        ):
            for group in params:
                muon_params: list[torch.Tensor] = []
                adamw_params: list[torch.Tensor] = []
                for p in group["params"]:
                    if p is None:
                        continue
                    if p.dim() >= 2:
                        muon_params.append(p)
                    else:
                        adamw_params.append(p)

                base = {k: v for k, v in group.items() if k != "params"}

                if muon_params:
                    g = dict(base)
                    g["params"] = muon_params
                    g["is_muon"] = True
                    param_groups.append(g)

                if adamw_params:
                    g = dict(base)
                    g["params"] = adamw_params
                    g["is_muon"] = False
                    if "adamw_betas" not in g:
                        g["adamw_betas"] = adamw_betas
                    if "adamw_eps" not in g:
                        g["adamw_eps"] = adamw_eps
                    param_groups.append(g)
        else:
            # --------------------------------------------------------------
            # Case 2 – flat iterable of parameters
            # --------------------------------------------------------------
            muon_params = []
            adamw_params = []
            for p in params:
                if p is None:
                    continue
                if p.dim() >= 2:
                    muon_params.append(p)
                else:
                    adamw_params.append(p)

            if muon_params:
                param_groups.append(
                    {
                        "params": muon_params,
                        "lr": lr,
                        "momentum": momentum,
                        "nesterov": nesterov,
                        "weight_decay": weight_decay,
                        "clip_logits": clip_logits,
                        "is_muon": True,
                    }
                )
            if adamw_params:
                param_groups.append(
                    {
                        "params": adamw_params,
                        "lr": lr,
                        "weight_decay": weight_decay,
                        "adamw_betas": adamw_betas,
                        "adamw_eps": adamw_eps,
                        "is_muon": False,
                    }
                )

        super().__init__(param_groups, defaults)

    # ------------------------------------------------------------------
    # Helpers for reshaping multi-dimensional tensors to 2-D matrices
    # ------------------------------------------------------------------

    @staticmethod
    def _reshape_for_muon(tensor: torch.Tensor) -> torch.Tensor:
        """Reshape a parameter/gradient to a 2-D matrix suitable for Muon.

        * ``dim == 2``  → returned unchanged.
        * ``dim > 2``   → reshaped as ``[first_dim, prod(remaining_dims)]``.

        This treats the first dimension as the "output" axis (e.g.
        ``out_channels`` for Conv2d) and flattens everything else into the
        "input" axis.
        """
        if tensor.dim() == 2:
            return tensor
        return tensor.view(tensor.shape[0], -1)

    @staticmethod
    def _unreshape_from_muon(
        tensor: torch.Tensor, target_shape: torch.Size
    ) -> torch.Tensor:
        """Undo :meth:`_reshape_for_muon`."""
        return tensor.view(target_shape)

    # ------------------------------------------------------------------
    # QR decomposition with optional Cholesky-QR acceleration
    # ------------------------------------------------------------------

    def _qr_decompose(self, MV: torch.Tensor) -> torch.Tensor:
        """Return the orthonormal :math:`Q` factor of ``MV``.

        When the matrix is small enough and well-conditioned
        (``cond < 1000``) a Cholesky-QR path is used for speed:

        .. math::

            A = MV^T MV = L L^T \\quad\\text{(Cholesky)}\\\\
            Q = MV \\ , L^{-T}

        Otherwise the standard ``torch.linalg.qr`` path is taken.

        Parameters
        ----------
        MV:
            Square or tall matrix ``[n, n]``.

        Returns
        -------
        torch.Tensor
            Orthonormal matrix ``Q`` with ``Q^T Q = I``.
        """
        n = MV.size(0)
        use_cholesky = False

        # Only compute condition number for modest-sized matrices – the SVD
        # cost is O(n³), same as QR, so we skip the check for very large n.
        if n <= 2048:
            try:
                cond = torch.linalg.cond(MV)
                use_cholesky = bool(cond.item() < 1000)
            except Exception:
                pass

        if use_cholesky:
            try:
                A = MV.t() @ MV
                L = torch.linalg.cholesky(A)
                # Solve L Y = MV^T  →  Y = L^{-1} MV^T  →  Q = Y^T = MV L^{-T}
                Y = torch.linalg.solve_triangular(L, MV.t(), upper=False)
                return Y.t()
            except RuntimeError:
                pass

        Q, _ = torch.linalg.qr(MV)
        return Q

    # ------------------------------------------------------------------
    # Muon update for one parameter group
    # ------------------------------------------------------------------

    def _muon_step(self, group: dict[str, Any]) -> None:
        """Perform one streaming-Muon step for every parameter in *group*."""
        lr = group["lr"]
        momentum = group["momentum"]
        nesterov = group["nesterov"]
        weight_decay = group["weight_decay"]
        clip_logits = group.get("clip_logits", None)

        for p in group["params"]:
            if p.grad is None:
                continue

            grad = p.grad
            state = self.state[p]

            # Lazy state initialisation
            if len(state) == 0:
                state["step"] = 0
                reshaped = self._reshape_for_muon(p.data)
                _, n = reshaped.shape
                state["V"] = torch.eye(n, device=p.device, dtype=p.dtype)
                if momentum > 0:
                    state["momentum_buffer"] = torch.zeros_like(p.data)

            state["step"] += 1
            step = state["step"]
            V = state["V"]

            # Decoupled weight decay (applied *before* the gradient update)
            if weight_decay != 0:
                p.data.mul_(1.0 - lr * weight_decay)

            # ----- momentum on raw gradient (PyTorch SGD semantics) -----
            if momentum > 0:
                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(grad)
                if nesterov:
                    grad_eff = grad + momentum * buf
                else:
                    grad_eff = buf
            else:
                grad_eff = grad

            # Reshape to 2-D matrix
            G = self._reshape_for_muon(grad_eff)
            m, n = G.shape

            # 1. MV = G^T @ G @ V_{t-1}
            #    Computed as G^T @ (G @ V) for better memory locality.
            GV = G @ V  # [m, n]
            MV = G.t() @ GV  # [n, n]

            # 2. QR decomposition (Cholesky-QR or standard QR)
            Q = self._qr_decompose(MV)

            # 3. V_t = Q
            V_t = Q
            state["V"] = V_t

            # 4. U_t = normalize(G @ V_t, dim=0)  (column normalisation)
            GV_t = G @ V_t  # [m, n]
            U_t = F.normalize(GV_t, dim=0)
            # Guard against NaN when a column is all-zeros
            U_t = torch.nan_to_num(U_t, nan=0.0, posinf=0.0, neginf=0.0)

            # 5. Update direction = U_t @ V_t^T
            update = U_t @ V_t.t()  # [m, n]

            # MuonClip variant
            if clip_logits is not None:
                update = torch.clamp(update, -clip_logits, clip_logits)

            # Reshape back and apply
            update = self._unreshape_from_muon(update, p.shape)
            p.data.add_(update, alpha=-lr)

    # ------------------------------------------------------------------
    # AdamW update for one parameter group (1-D parameters)
    # ------------------------------------------------------------------

    def _adamw_step(self, group: dict[str, Any]) -> None:
        """Perform one AdamW step for every parameter in *group*."""
        lr = group["lr"]
        weight_decay = group["weight_decay"]
        beta1, beta2 = group["adamw_betas"]
        eps = group["adamw_eps"]

        for p in group["params"]:
            if p.grad is None:
                continue

            grad = p.grad
            state = self.state[p]

            # Lazy state initialisation
            if len(state) == 0:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p.data)
                state["exp_avg_sq"] = torch.zeros_like(p.data)

            state["step"] += 1
            step = state["step"]
            exp_avg = state["exp_avg"]
            exp_avg_sq = state["exp_avg_sq"]

            # Decoupled weight decay
            if weight_decay != 0:
                p.data.mul_(1.0 - lr * weight_decay)

            # AdamW moments
            exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

            bias_correction1 = 1.0 - beta1 ** step
            bias_correction2 = 1.0 - beta2 ** step
            step_size = lr / bias_correction1

            denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)
            p.data.addcdiv_(exp_avg, denom, value=-step_size)

    # ------------------------------------------------------------------
    # Public step
    # ------------------------------------------------------------------

    @torch.no_grad()
    def step(self, closure=None) -> float | None:
        """Perform a single optimisation step.

        Parameters
        ----------
        closure:
            A closure that re-evaluates the model and returns the loss.
            Optional; used by some PyTorch training patterns.

        Returns
        -------
        float | None
            The loss returned by *closure* if provided, otherwise ``None``.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group.get("is_muon", False):
                self._muon_step(group)
            else:
                self._adamw_step(group)

        return loss
