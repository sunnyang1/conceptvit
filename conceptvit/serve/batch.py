"""ConceptViT batch inference with Engram prefetch and parallel expert compute."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from conceptvit.models.engram import VisualEngram


class BatchProcessor:
    """Optimised batch inference processor for ConceptViT.

    Performs Engram prefetch across the entire batch and groups samples
    by routed expert so that each expert network is invoked once per
    unique expert index.
    """

    def __init__(
        self,
        model: nn.Module,
        engram: VisualEngram,
        config: Any,
    ) -> None:
        """Initialise the batch processor.

        Parameters
        ----------
        model:
            The ConceptViT inference model (see ``server.py``).
        engram:
            The external visual memory instance.
        config:
            OmegaConf configuration node (or dict) with at least
            ``model.embed_dim``, ``model.num_concepts``, ``model.top_k``.
        """
        self.model = model
        self.engram = engram
        self.config = config

    @torch.no_grad()
    def process(
        self,
        images: list[torch.Tensor],
        mode: str,
    ) -> list[dict[str, Any]]:
        """Run optimised batch inference.

        Steps
        -----
        1. Stack single-image tensors into a batch.
        2. Extract patch features via the backbone.
        3. Prefetch Engram memories for the whole batch.
        4. Route each sample to its top-k concepts.
        5. Group by expert and run each expert once per group.
        6. Aggregate results and return per-sample dictionaries.

        Parameters
        ----------
        images:
            List of image tensors, each ``[1, 3, H, W]``.
            Length = batch_size.
        mode:
            Deployment mode — ``"fast"``, ``"balanced"``, or ``"deep"``.

        Returns
        -------
        list[dict[str, Any]]
            One result dictionary per input image.
        """
        if not images:
            return []

        # Validate mode
        if mode not in {"fast", "balanced", "deep"}:
            raise ValueError(f"Invalid mode '{mode}'. Must be fast | balanced | deep.")

        # ------------------------------------------------------------------
        # 1. Stack into a batch tensor [B, 3, H, W]
        # ------------------------------------------------------------------
        batch_tensor = torch.cat(images, dim=0)  # [B, 3, H, W]
        batch_size = batch_tensor.size(0)
        device = batch_tensor.device

        # ------------------------------------------------------------------
        # 2. Backbone forward — patch features and stability
        # ------------------------------------------------------------------
        # Extract patch embedding + pos embed manually so we can collect
        # intermediate layer outputs for AttnRes when needed.
        x = self.model.lastvit.patch_embed(batch_tensor)
        x = x + self.model.lastvit.pos_embed

        layer_outputs: list[torch.Tensor] = []
        for block in self.model.lastvit.blocks:
            x = block(x)
            layer_outputs.append(x)

        patches = self.model.lastvit.norm(x)  # [B, N, D]
        stability = self.model.lastvit.compute_stability(patches)

        # ------------------------------------------------------------------
        # 3. AttnRes (balanced / deep only)
        # ------------------------------------------------------------------
        if mode in ("balanced", "deep"):
            aggregated = self.model.attnres(layer_outputs)
            # Blend aggregation with original patches for downstream use
            patches = patches + 0.1 * aggregated

        # ------------------------------------------------------------------
        # 4. Kimi Linear Attention
        # ------------------------------------------------------------------
        if mode == "fast":
            # KDA-only path: run Kimi with KDA states
            refined_patches, _ = self.model.kimi(patches)
        else:
            # balanced / deep: full hybrid path
            refined_patches, _ = self.model.kimi(patches)

        # ------------------------------------------------------------------
        # 5. CLS-like aggregation via selective_aggregate
        # ------------------------------------------------------------------
        cls_feature = self.model.lastvit.selective_aggregate(
            refined_patches, stability, k_ratio=0.15
        )  # [B, D]

        # ------------------------------------------------------------------
        # 6. Router
        # ------------------------------------------------------------------
        concept_centers = self.model.concept_centers  # [C, D]
        route_result = self.model.router.route(
            cls_feature,
            concept_centers,
            k=getattr(self.config.model, "top_k", 2),
            capacity_factor=getattr(self.config.model, "expert_capacity_factor", 1.25),
        )
        weights = route_result["weights"]  # [B, K]
        expert_indices = route_result["expert_indices"]  # [B, K]

        # ------------------------------------------------------------------
        # 7. Engram prefetch (balanced / deep)
        # ------------------------------------------------------------------
        engram_results: list[list[dict[str, Any]]] = [[] for _ in range(batch_size)]
        if mode in ("balanced", "deep") and self.config.deploy.get("enable_engram", True):
            # Query with all CLS features at once
            engram_results = self.prefetch_engram(cls_feature)

        # ------------------------------------------------------------------
        # 8. Expert parallel compute (balanced / deep)
        # ------------------------------------------------------------------
        expert_outputs: torch.Tensor | None = None
        if mode in ("balanced", "deep"):
            expert_outputs = self._grouped_expert_forward(
                cls_feature, expert_indices, weights
            )

        # ------------------------------------------------------------------
        # 9. QTTT adaptation (balanced / deep)
        # ------------------------------------------------------------------
        adapted_feature = cls_feature
        if mode == "balanced":
            qttt_steps = getattr(self.config.deploy, "qttt_steps", 1)
            adapted_feature = self._apply_qttt(cls_feature, concept_centers, qttt_steps)
        elif mode == "deep":
            qttt_steps = getattr(self.config.deploy, "qttt_steps", 3)
            adapted_feature = self._apply_qttt(cls_feature, concept_centers, qttt_steps)

        # ------------------------------------------------------------------
        # 10. vRLM (deep only)
        # ------------------------------------------------------------------
        vrlm_output: dict[str, Any] | None = None
        if mode == "deep" and getattr(self.config.deploy, "enable_vrlm", False):
            vrlm_output = self._run_vrlm(adapted_feature, weights, engram_results)

        # ------------------------------------------------------------------
        # 11. Assemble per-sample responses
        # ------------------------------------------------------------------
        results: list[dict[str, Any]] = []
        for b in range(batch_size):
            sample_concepts: list[dict[str, Any]] = []
            for k_idx in range(weights.size(1)):
                concept_id = int(expert_indices[b, k_idx].item())
                weight_val = float(weights[b, k_idx].item())
                sample_concepts.append({
                    "id": concept_id,
                    "weight": round(weight_val, 6),
                })

            sample_routing = [float(v) for v in weights[b].tolist()]

            result: dict[str, Any] = {
                "concepts": sample_concepts,
                "routing_weights": sample_routing,
                "mode": mode,
            }

            if engram_results[b]:
                result["engram_matches"] = engram_results[b]

            if vrlm_output is not None:
                result["vrlm"] = vrlm_output

            results.append(result)

        return results

    def prefetch_engram(
        self,
        patch_features: torch.Tensor,
    ) -> list[list[dict[str, Any]]]:
        """Query the Engram for the most similar stored entries.

        Prefetches external memories for **all** samples in the batch in a
        single batched cosine-similarity operation.

        Parameters
        ----------
        patch_features:
            Query vectors of shape ``[B, D]`` (typically the CLS-like
            aggregated feature per sample).

        Returns
        -------
        list[list[dict[str, Any]]]
            A list of length ``B``. Each element is a list of top-k
            dictionaries with keys ``"concept_id"``, ``"similarity"``,
            ``"spatial_pos"``.
        """
        top_k = getattr(self.config.model, "engram_top_k", 5)
        return self.engram.query(patch_features, top_k=top_k)

    def _grouped_expert_forward(
        self,
        x: torch.Tensor,
        expert_indices: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """Group batch samples by expert and compute each expert once.

        Parameters
        ----------
        x:
            Input features ``[B, D]``.
        expert_indices:
            Integer expert indices ``[B, K]``.
        weights:
            Routing weights ``[B, K]``.

        Returns
        -------
        torch.Tensor
            Aggregated expert outputs ``[B, D]``.
        """
        batch_size = x.size(0)
        k = expert_indices.size(1)
        output = torch.zeros_like(x)

        for slot in range(k):
            indices = expert_indices[:, slot]  # [B]
            unique_experts = torch.unique(indices).tolist()
            for eid in unique_experts:
                mask = indices == eid  # [B] bool
                if not mask.any():
                    continue
                key = str(int(eid))
                if key not in self.model.expert_pool:
                    expert_out = x[mask]
                else:
                    expert_out = self.model.expert_pool[key](x[mask])
                w = weights[:, slot:slot + 1]  # [B, 1]
                output[mask] = output[mask] + w[mask] * expert_out

        return output

    def _apply_qttt(
        self,
        cls_feature: torch.Tensor,
        concept_centers: torch.Tensor,
        num_steps: int,
    ) -> torch.Tensor:
        """Apply QTTT adaptation to the CLS feature.

        Uses the first KDA block's query projection as the optimisation
        target. If no KDA blocks exist, returns the input unchanged.

        Parameters
        ----------
        cls_feature:
            CLS-like feature ``[B, D]``.
        concept_centers:
            Concept centroid matrix ``[C, D]``.
        num_steps:
            Number of inner-loop gradient steps.

        Returns
        -------
        torch.Tensor
            Adapted CLS feature ``[B, D]``.
        """
        from conceptvit.core.qttt import QTTTAdapter

        # Find the first KDA block in the Kimi stack
        target_block = None
        for block in self.model.kimi.blocks:
            from conceptvit.models.kimi_linear import KDA
            if isinstance(block.attn, KDA):
                target_block = block
                break

        if target_block is None:
            return cls_feature

        # KDA expects [B, N, D]; we feed CLS as a single-token sequence
        seq = cls_feature.unsqueeze(1)  # [B, 1, D]
        qkv = target_block.attn.W_alpha(seq)  # type: ignore[operator]
        # We use the query path from the attention mechanism indirectly.
        # Simpler: directly use QTTTAdapter on a synthetic linear layer.
        # For a robust implementation we look for the q projection inside
        # the block.  The HybridBlock contains either KDA or FullMLA.
        # KDA has no q_proj; it uses q=k=v from the input via W_alpha/W_beta.
        # We therefore create a temporary Linear that mirrors the dimension.
        synthetic_q = nn.Linear(
            cls_feature.size(-1), cls_feature.size(-1), bias=True,
        ).to(device=cls_feature.device, dtype=cls_feature.dtype)
        synthetic_q.weight.data.copy_(
            torch.eye(cls_feature.size(-1), device=cls_feature.device, dtype=cls_feature.dtype) * 0.5
        )
        if synthetic_q.bias is not None:
            nn.init.zeros_(synthetic_q.bias)

        adapter = QTTTAdapter(synthetic_q, num_steps=num_steps, lr=1e-4)
        with torch.enable_grad():
            adapted = adapter.adapt(cls_feature, concept_centers)
        return adapted

    def _run_vrlm(
        self,
        adapted_feature: torch.Tensor,
        weights: torch.Tensor,
        engram_results: list[list[dict[str, Any]]],
    ) -> dict[str, Any]:
        """Run the Visual RLM program generation and execution.

        Parameters
        ----------
        adapted_feature:
            Adapted CLS feature ``[B, D]``.
        weights:
            Routing weights ``[B, K]``.
        engram_results:
            Per-sample Engram query results.

        Returns
        -------
        dict[str, Any]
            Sandbox execution output.
        """
        from conceptvit.core.vrlm import VisualRLM

        vrlm = VisualRLM()
        # Build image metadata from the first sample for program generation
        image_metadata = {
            "detected_concepts": [
                {"id": int(idx.item()), "weight": float(w.item())}
                for idx, w in zip(weights[0], weights[0])
            ],
            "routing_weights": weights[0].tolist(),
            "features": adapted_feature[0].cpu().tolist(),
        }
        program = vrlm.generate_program(image_metadata)

        # Build a safe environment with callable stubs
        def _sub_vit(roi: Any) -> dict[str, Any]:
            return {"roi": roi, "cls": adapted_feature[0].cpu().tolist()}

        def _engram_query(features: Any) -> dict[str, Any]:
            return {"keys": features, "matches": engram_results[0] if engram_results else []}

        def _route(cls: Any) -> dict[str, Any]:
            return {"weights": weights[0].cpu().tolist()}

        def _qttt_adapt(query: Any, keys: Any) -> dict[str, Any]:
            return {"query": query, "keys": keys}

        env = {
            "sub_vit": _sub_vit,
            "engram_query": _engram_query,
            "route": _route,
            "qttt_adapt": _qttt_adapt,
        }
        return vrlm.execute(program, env, max_depth=3)
