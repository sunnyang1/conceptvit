"""ConceptViT FastAPI inference server.

Supports three deploy modes — **fast**, **balanced**, **deep** — with
single-image ``/predict`` and batched ``/batch`` endpoints.
"""

from __future__ import annotations

import base64
import logging
import os
import time
from io import BytesIO
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException, status
from omegaconf import OmegaConf
from PIL import Image
from pydantic import BaseModel, Field, validator

from conceptvit.core.vrlm import VisualRLM
from conceptvit.models.attnres import BlockAttentionResidual
from conceptvit.models.engram import VisualEngram
from conceptvit.models.experts import ExpertPool
from conceptvit.models.kimi_linear import KimiLinearAttention
from conceptvit.models.lastvit import LaStViT
from conceptvit.models.router import ConceptRouter
from conceptvit.serve.batch import BatchProcessor
from conceptvit.utils.checkpoint import load_checkpoint

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Pydantic request / response schemas
# ---------------------------------------------------------------------------


class ImageRequest(BaseModel):
    """Single-image inference request."""

    image: str = Field(
        ...,
        description="Base64-encoded image string (PNG or JPEG).",
    )
    mode: str = Field(
        default="balanced",
        description='Deploy mode: "fast", "balanced", or "deep".',
    )

    @validator("mode")
    def _validate_mode(cls, v: str) -> str:  # noqa: N805
        if v not in {"fast", "balanced", "deep"}:
            raise ValueError('mode must be "fast", "balanced", or "deep"')
        return v


class BatchRequest(BaseModel):
    """Batch inference request."""

    images: list[str] = Field(
        ...,
        description="List of base64-encoded image strings.",
    )
    mode: str = Field(
        default="balanced",
        description='Deploy mode: "fast", "balanced", or "deep".',
    )

    @validator("mode")
    def _validate_mode(cls, v: str) -> str:  # noqa: N805
        if v not in {"fast", "balanced", "deep"}:
            raise ValueError('mode must be "fast", "balanced", or "deep"')
        return v


class PredictResponse(BaseModel):
    """Single-image inference response."""

    concepts: list[dict[str, Any]] = Field(
        ...,
        description="Detected concepts, each with 'id' (int) and 'weight' (float).",
    )
    routing_weights: list[float] = Field(
        ...,
        description="Softmax-normalised routing weights for the top-k experts.",
    )
    latency_ms: float = Field(
        ...,
        description="End-to-end server-side latency in milliseconds.",
    )
    mode: str = Field(
        ...,
        description="Deploy mode that produced this result.",
    )


# ---------------------------------------------------------------------------
# Internal inference model (holds all sub-modules in one nn.Module)
# ---------------------------------------------------------------------------


class _InferenceModel(nn.Module):
    """Container for all ConceptViT sub-modules.

    Keeping every component as an attribute lets us load a single
    ``state_dict`` (e.g. from training) via ``load_state_dict`` with
    ``strict=False``, which gracefully ignores keys for modules that are
    not instantiated in a given deploy mode.
    """

    def __init__(self, cfg: Any) -> None:
        """Initialise sub-modules from an OmegaConf / dict config.

        Parameters
        ----------
        cfg:
            Configuration node with ``model.*`` keys.
        """
        super().__init__()
        m = cfg.model

        # LaSt-ViT backbone (always present)
        self.lastvit = LaStViT(
            img_size=getattr(m, "img_size", 224),
            patch_size=getattr(m, "patch_size", 16),
            in_chans=3,
            embed_dim=getattr(m, "embed_dim", 768),
            depth=getattr(m, "depth", 12),
            num_heads=getattr(m, "num_heads", 12),
            mlp_ratio=getattr(m, "mlp_ratio", 4.0),
            drop_rate=getattr(m, "drop_rate", 0.1),
        )

        # Kimi Linear Attention (always present; KDA enabled only in fast)
        self.kimi = KimiLinearAttention(
            dim=getattr(m, "embed_dim", 768),
            depth=getattr(m, "num_layers", 12),
            num_heads=getattr(m, "num_heads", 12),
            mlp_ratio=getattr(m, "mlp_ratio", 4.0),
            drop_rate=0.0,
            use_kda=True,
        )

        # AttnRes (balanced / deep)
        self.attnres = BlockAttentionResidual(
            dim=getattr(m, "embed_dim", 768),
            num_blocks=4,
            num_layers=getattr(m, "depth", 12),
            dropout=getattr(m, "drop_rate", 0.1),
        )

        # Router (always present)
        self.router = ConceptRouter(
            dim=getattr(m, "embed_dim", 768),
            num_concepts=getattr(m, "num_concepts", 128),
            top_k=getattr(m, "top_k", 2),
            temperature=0.1,
            load_balance_coeff=0.0,
        )

        # Expert pool (balanced / deep)
        self.expert_pool = ExpertPool(
            dim=getattr(m, "embed_dim", 768),
            num_experts=getattr(m, "num_experts", 8),
        )

        # Engram (balanced / deep)
        self.engram = VisualEngram(
            dim=getattr(m, "embed_dim", 768),
            vocab_size=100_000,
            max_entries=getattr(m, "engram_capacity", 100_000),
        )

        # Learnable concept centres [C, D] — used by the router
        embed_dim = getattr(m, "embed_dim", 768)
        num_concepts = getattr(m, "num_concepts", 128)
        self.concept_centers = nn.Parameter(
            torch.randn(num_concepts, embed_dim) * 0.02
        )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Custom initialisation for concept centres."""
        nn.init.trunc_normal_(self.concept_centers, std=0.02)


# ---------------------------------------------------------------------------
# Server class
# ---------------------------------------------------------------------------


class ConceptViTServer:
    """ConceptViT inference server.

    Loads an OmegaConf configuration, builds the model graph according to
    the requested deploy mode, restores checkpoint weights if available,
    and exposes ``predict`` / ``batch_predict`` entry points.
    """

    def __init__(self, config_path: str) -> None:
        """Initialise the server.

        Parameters
        ----------
        config_path:
            Path to an OmegaConf YAML file (or a directory with
            ``config.yaml`` inside).
        """
        if not os.path.isfile(config_path):
            raise FileNotFoundError(f"Config file not found: {config_path}")

        self.cfg = OmegaConf.load(config_path)

        # Normalise flat configs into nested ``model`` / ``deploy`` blocks.
        # Some deployment YAMLs are flat (all keys at top level); others may
        # already be nested.  We detect by the presence of ``host`` / ``port``
        # versus ``img_size`` / ``patch_size``.
        has_deploy_keys = any(k in self.cfg for k in ("host", "port", "mode", "workers"))
        has_model_keys = any(k in self.cfg for k in ("img_size", "patch_size", "embed_dim"))

        if has_deploy_keys and not OmegaConf.is_missing(self.cfg, "deploy") and "deploy" not in self.cfg:
            # Flat deploy config — hoist deploy keys into a ``deploy`` node
            deploy_keys = {
                "host", "port", "mode", "workers", "qttt_steps",
                "enable_engram", "enable_vrlm", "max_batch_size",
                "timeout", "model_checkpoint",
            }
            deploy_dict = {k: self.cfg[k] for k in deploy_keys if k in self.cfg}
            for k in deploy_dict:
                del self.cfg[k]
            self.cfg.deploy = deploy_dict

        if has_model_keys and not OmegaConf.is_missing(self.cfg, "model") and "model" not in self.cfg:
            # Flat model config — hoist model keys into a ``model`` node
            model_keys = {
                "name", "patch_size", "embed_dim", "depth", "num_heads",
                "drop_rate", "attn_drop_rate", "drop_path_rate", "mlp_ratio",
                "num_classes", "img_size", "hybrid_pattern", "kda_dim",
                "full_mla_dim", "num_layers", "num_concepts", "num_experts",
                "top_k", "expert_capacity_factor", "engram_capacity",
                "engram_quantize", "engram_top_k",
            }
            model_dict = {k: self.cfg[k] for k in model_keys if k in self.cfg}
            for k in model_dict:
                del self.cfg[k]
            self.cfg.model = model_dict

        # If still missing a ``model`` block, load the base model config.
        if "model" not in self.cfg:
            model_cfg_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "configs",
                "model",
                "lastvit_base.yaml",
            )
            if os.path.isfile(model_cfg_path):
                model_cfg = OmegaConf.load(model_cfg_path)
                # model_cfg itself is flat — wrap it
                self.cfg.model = model_cfg
            else:
                self.cfg.model = {
                    "img_size": 224,
                    "patch_size": 16,
                    "embed_dim": 768,
                    "depth": 12,
                    "num_heads": 12,
                    "mlp_ratio": 4.0,
                    "drop_rate": 0.1,
                    "num_concepts": 128,
                    "top_k": 2,
                    "expert_capacity_factor": 1.25,
                    "engram_capacity": 100_000,
                    "num_experts": 8,
                    "num_layers": 12,
                }

        # Ensure deploy block exists even if missing
        if "deploy" not in self.cfg:
            self.cfg.deploy = {
                "mode": "balanced",
                "workers": 1,
                "qttt_steps": 1,
                "enable_engram": True,
                "enable_vrlm": False,
                "max_batch_size": 32,
                "timeout": 30.0,
                "model_checkpoint": None,
            }

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Build the inference model container
        self.model = _InferenceModel(self.cfg)
        self.model.to(self.device)

        # Load checkpoint if configured
        ckpt_path = getattr(self.cfg.deploy, "model_checkpoint", None)
        if ckpt_path and os.path.isfile(ckpt_path):
            self._load_checkpoint(ckpt_path)
        else:
            logger.warning(
                "No checkpoint loaded (path=%s). Model runs with random init.",
                ckpt_path,
            )

        # Build batch processor (shared Engram + expert grouping)
        self.batch_processor = BatchProcessor(
            model=self.model,
            engram=self.model.engram,
            config=self.cfg,
        )

        # Set eval mode for all sub-modules
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def _load_checkpoint(self, path: str) -> None:
        """Restore weights from a checkpoint file.

        Supports both ``{model_state_dict: {...}}`` and raw state-dict
        formats.  Uses ``strict=False`` so that missing keys (e.g. AttnRes
        in fast mode) do not raise errors.

        Parameters
        ----------
        path:
            Path to ``.pth`` / ``.pt`` checkpoint.
        """
        checkpoint = load_checkpoint(path, map_location=str(self.device))
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        if not isinstance(state_dict, dict):
            raise TypeError(
                f"Checkpoint does not contain a state dict: {type(state_dict)}"
            )

        missing, unexpected = self.model.load_state_dict(
            state_dict, strict=False
        )
        if missing:
            logger.info("Checkpoint missing keys: %s", missing[:10])
        if unexpected:
            logger.info("Checkpoint unexpected keys: %s", unexpected[:10])
        logger.info("Checkpoint loaded from %s", path)

    def _decode_image(self, image_base64: str) -> torch.Tensor:
        """Decode a base64 string into a normalised torch.Tensor.

        Parameters
        ----------
        image_base64:
            Base64-encoded PNG or JPEG image.

        Returns
        -------
        torch.Tensor
            Normalised image tensor ``[1, 3, H, W]`` with dtype float32.

        Raises
        ------
        HTTPException
            If decoding fails (400 Bad Request).
        """
        try:
            raw = base64.b64decode(image_base64)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid base64 string: {exc}",
            ) from exc

        try:
            img = Image.open(BytesIO(raw)).convert("RGB")
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Cannot open image: {exc}",
            ) from exc

        # Resize to model input size
        img_size = getattr(self.cfg.model, "img_size", 224)
        img = img.resize((img_size, img_size), Image.BILINEAR)

        arr = np.array(img, dtype=np.float32) / 255.0

        # Normalise with ImageNet mean / std
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std

        # HWC -> CHW
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        return tensor.to(device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def predict(self, image_base64: str, mode: str) -> dict[str, Any]:
        """Run single-image inference.

        Parameters
        ----------
        image_base64:
            Base64-encoded image.
        mode:
            Deploy mode — ``"fast"``, ``"balanced"``, or ``"deep"``.

        Returns
        -------
        dict[str, Any]
            Result with keys ``concepts``, ``routing_weights``,
            ``latency_ms``, ``mode``.

        Raises
        ------
        HTTPException
            If the model is not loaded or an internal error occurs.
        """
        if mode not in {"fast", "balanced", "deep"}:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid mode '{mode}'. Must be fast | balanced | deep.",
            )

        t0 = time.perf_counter()

        # Decode image
        image_tensor = self._decode_image(image_base64)  # [1, 3, H, W]

        # Run forward according to mode
        result = self._forward(image_tensor, mode)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        result["latency_ms"] = round(latency_ms, 3)
        return result

    def batch_predict(
        self,
        images_base64: list[str],
        mode: str,
    ) -> list[dict[str, Any]]:
        """Run batch inference with Engram prefetch and grouped experts.

        Parameters
        ----------
        images_base64:
            List of base64-encoded images.
        mode:
            Deploy mode.

        Returns
        -------
        list[dict[str, Any]]
            One result dictionary per image.
        """
        if mode not in {"fast", "balanced", "deep"}:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid mode '{mode}'. Must be fast | balanced | deep.",
            )

        t0 = time.perf_counter()

        # Decode all images
        tensors: list[torch.Tensor] = []
        for b64 in images_base64:
            tensors.append(self._decode_image(b64))

        # Batch processor returns per-sample results without latency
        results = self.batch_processor.process(tensors, mode)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        # Distribute total latency across samples (simple average)
        per_sample_latency = latency_ms / max(len(results), 1)
        for r in results:
            r["latency_ms"] = round(per_sample_latency, 3)

        return results

    # ------------------------------------------------------------------
    # Internal forward logic
    # ------------------------------------------------------------------

    def _forward(
        self,
        x: torch.Tensor,
        mode: str,
    ) -> dict[str, Any]:
        """Mode-specific forward pass.

        Parameters
        ----------
        x:
            Input image tensor ``[B, 3, H, W]``.
        mode:
            Deploy mode.

        Returns
        -------
        dict[str, Any]
            Response payload (without ``latency_ms``).
        """
        if mode == "fast":
            return self._forward_fast(x)
        if mode == "balanced":
            return self._forward_balanced(x)
        return self._forward_deep(x)

    def _forward_fast(self, x: torch.Tensor) -> dict[str, Any]:
        """Fast path: LaSt-ViT + Kimi Linear (KDA) + router.

        Disables qTTT, Engram, vRLM, AttnRes, and ExpertPool.
        """
        # 1. LaSt-ViT backbone
        patches, stability = self.model.lastvit(x)  # [B, N, D], [B, N]

        # 2. Kimi Linear Attention (KDA layers are active by default)
        refined_patches, _ = self.model.kimi(patches)

        # 3. Stability-weighted aggregation → CLS-like vector
        cls_feature = self.model.lastvit.selective_aggregate(
            refined_patches, stability, k_ratio=0.15
        )  # [B, D]

        # 4. Router
        route_result = self.model.router.route(
            cls_feature,
            self.model.concept_centers,
            k=getattr(self.cfg.model, "top_k", 2),
            capacity_factor=getattr(
                self.cfg.model, "expert_capacity_factor", 1.25
            ),
        )
        weights = route_result["weights"]  # [B, K]
        expert_indices = route_result["expert_indices"]  # [B, K]

        # 5. Build response
        return self._build_response(weights, expert_indices, mode="fast")

    def _forward_balanced(self, x: torch.Tensor) -> dict[str, Any]:
        """Balanced path: all components, qTTT steps=1, Engram enabled.
        """
        # 1. LaSt-ViT with layer-output collection for AttnRes
        x_emb = self.model.lastvit.patch_embed(x)
        x_emb = x_emb + self.model.lastvit.pos_embed

        layer_outputs: list[torch.Tensor] = []
        for block in self.model.lastvit.blocks:
            x_emb = block(x_emb)
            layer_outputs.append(x_emb)

        patches = self.model.lastvit.norm(x_emb)
        stability = self.model.lastvit.compute_stability(patches)

        # 2. AttnRes deep aggregation
        aggregated = self.model.attnres(layer_outputs)
        patches = patches + 0.1 * aggregated

        # 3. Kimi Linear Attention
        refined_patches, _ = self.model.kimi(patches)

        # 4. Selective aggregate
        cls_feature = self.model.lastvit.selective_aggregate(
            refined_patches, stability, k_ratio=0.15
        )

        # 5. Router
        route_result = self.model.router.route(
            cls_feature,
            self.model.concept_centers,
            k=getattr(self.cfg.model, "top_k", 2),
            capacity_factor=getattr(
                self.cfg.model, "expert_capacity_factor", 1.25
            ),
        )
        weights = route_result["weights"]
        expert_indices = route_result["expert_indices"]

        # 6. Expert pool
        expert_out = self.model.expert_pool(
            cls_feature, expert_indices, weights
        )
        cls_feature = cls_feature + 0.05 * expert_out

        # 7. Engram query
        engram_matches: list[list[dict[str, Any]]] = []
        if getattr(self.cfg.deploy, "enable_engram", True):
            engram_matches = self.model.engram.query(
                cls_feature, top_k=getattr(self.cfg.model, "engram_top_k", 5)
            )

        # 8. QTTT adaptation (steps=1)
        qttt_steps = getattr(self.cfg.deploy, "qttt_steps", 1)
        adapted = self._apply_qttt(cls_feature, qttt_steps)
        cls_feature = cls_feature + 0.05 * (adapted - cls_feature)

        return self._build_response(
            weights, expert_indices, mode="balanced",
            engram_matches=engram_matches[0] if engram_matches else [],
        )

    def _forward_deep(self, x: torch.Tensor) -> dict[str, Any]:
        """Deep path: full components + vRLM + full qTTT.
        """
        # 1–5. Same as balanced up to router + experts
        x_emb = self.model.lastvit.patch_embed(x)
        x_emb = x_emb + self.model.lastvit.pos_embed

        layer_outputs: list[torch.Tensor] = []
        for block in self.model.lastvit.blocks:
            x_emb = block(x_emb)
            layer_outputs.append(x_emb)

        patches = self.model.lastvit.norm(x_emb)
        stability = self.model.lastvit.compute_stability(patches)

        aggregated = self.model.attnres(layer_outputs)
        patches = patches + 0.1 * aggregated

        refined_patches, _ = self.model.kimi(patches)
        cls_feature = self.model.lastvit.selective_aggregate(
            refined_patches, stability, k_ratio=0.15
        )

        route_result = self.model.router.route(
            cls_feature,
            self.model.concept_centers,
            k=getattr(self.cfg.model, "top_k", 2),
            capacity_factor=getattr(
                self.cfg.model, "expert_capacity_factor", 1.25
            ),
        )
        weights = route_result["weights"]
        expert_indices = route_result["expert_indices"]

        expert_out = self.model.expert_pool(
            cls_feature, expert_indices, weights
        )
        cls_feature = cls_feature + 0.05 * expert_out

        # 6. Engram query
        engram_matches: list[list[dict[str, Any]]] = []
        if getattr(self.cfg.deploy, "enable_engram", True):
            engram_matches = self.model.engram.query(
                cls_feature, top_k=getattr(self.cfg.model, "engram_top_k", 5)
            )

        # 7. Full qTTT (more steps)
        qttt_steps = getattr(self.cfg.deploy, "qttt_steps", 3)
        adapted = self._apply_qttt(cls_feature, qttt_steps)
        cls_feature = cls_feature + 0.1 * (adapted - cls_feature)

        # 8. vRLM program generation + sandbox execution
        vrlm_result: dict[str, Any] | None = None
        if getattr(self.cfg.deploy, "enable_vrlm", False):
            vrlm_result = self._run_vrlm(
                cls_feature, weights, engram_matches
            )

        return self._build_response(
            weights, expert_indices, mode="deep",
            engram_matches=engram_matches[0] if engram_matches else [],
            vrlm_result=vrlm_result,
        )

    def _apply_qttt(
        self,
        cls_feature: torch.Tensor,
        num_steps: int,
    ) -> torch.Tensor:
        """Apply QTTT adaptation to the CLS feature.

        Creates a temporary ``QTTTAdapter`` on a synthetic query
        projection and optimises it against the concept centres.
        This routine temporarily enables gradient computation because
        the inner Adam optimiser needs ``backward()``.

        Parameters
        ----------
        cls_feature:
            CLS-like feature ``[B, D]``.
        num_steps:
            Number of inner-loop gradient steps.

        Returns
        -------
        torch.Tensor
            Adapted feature ``[B, D]``.
        """
        from conceptvit.core.qttt import QTTTAdapter

        d = cls_feature.size(-1)
        device = cls_feature.device
        dtype = cls_feature.dtype

        synthetic_q = nn.Linear(d, d, bias=True).to(device=device, dtype=dtype)
        synthetic_q.weight.data.copy_(torch.eye(d, device=device, dtype=dtype) * 0.5)
        if synthetic_q.bias is not None:
            nn.init.zeros_(synthetic_q.bias)

        adapter = QTTTAdapter(synthetic_q, num_steps=num_steps, lr=1e-4)

        # QTTT requires backward(); temporarily override the no_grad
        # context that wraps predict / batch_predict.
        with torch.enable_grad():
            adapted = adapter.adapt(cls_feature, self.model.concept_centers)
        return adapted

    def _run_vrlm(
        self,
        cls_feature: torch.Tensor,
        weights: torch.Tensor,
        engram_matches: list[list[dict[str, Any]]],
    ) -> dict[str, Any]:
        """Generate and execute a vRLM program.

        Parameters
        ----------
        cls_feature:
            Adapted CLS feature ``[B, D]``.
        weights:
            Routing weights ``[B, K]``.
        engram_matches:
            Per-sample Engram query results.

        Returns
        -------
        dict[str, Any]
            Sandbox execution output.
        """
        vrlm = VisualRLM()
        image_metadata = {
            "detected_concepts": [
                {"id": int(idx.item()), "weight": float(w.item())}
                for idx, w in zip(weights[0], weights[0])
            ],
            "routing_weights": weights[0].tolist(),
            "features": cls_feature[0].cpu().tolist(),
        }
        program = vrlm.generate_program(image_metadata)

        def _sub_vit(roi: Any) -> dict[str, Any]:
            return {"roi": roi, "cls": cls_feature[0].cpu().tolist()}

        def _engram_query(features: Any) -> dict[str, Any]:
            return {
                "keys": features,
                "matches": engram_matches[0] if engram_matches else [],
            }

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

    @staticmethod
    def _build_response(
        weights: torch.Tensor,
        expert_indices: torch.Tensor,
        mode: str,
        engram_matches: list[dict[str, Any]] | None = None,
        vrlm_result: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Pack routing tensors into a JSON-friendly dictionary.

        Parameters
        ----------
        weights:
            Routing weights ``[B, K]``.
        expert_indices:
            Expert indices ``[B, K]``.
        mode:
            Deploy mode string.
        engram_matches:
            Optional Engram query results for the first sample.
        vrlm_result:
            Optional vRLM execution output.

        Returns
        -------
        dict[str, Any]
            Response payload.
        """
        concepts: list[dict[str, Any]] = []
        for k_idx in range(weights.size(1)):
            concept_id = int(expert_indices[0, k_idx].item())
            weight_val = float(weights[0, k_idx].item())
            concepts.append({
                "id": concept_id,
                "weight": round(weight_val, 6),
            })

        payload: dict[str, Any] = {
            "concepts": concepts,
            "routing_weights": [float(v) for v in weights[0].tolist()],
            "mode": mode,
        }

        if engram_matches is not None:
            payload["engram_matches"] = engram_matches
        if vrlm_result is not None:
            payload["vrlm"] = vrlm_result

        return payload


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="ConceptViT Inference Service",
    description="Single-image and batch inference with three deploy modes.",
    version="1.0.0",
)

# Global server instance (populated on startup via config path from env)
_server: ConceptViTServer | None = None


@app.on_event("startup")
def _startup() -> None:
    """Load the server on application startup.

    The configuration path is read from the ``CONCEPTVIT_CONFIG``
    environment variable.  If unset, the default
    ``configs/deploy/edge.yaml`` is tried.
    """
    global _server
    config_path = os.environ.get(
        "CONCEPTVIT_CONFIG",
        "configs/deploy/edge.yaml",
    )
    # Resolve relative to the package root if needed
    if not os.path.isabs(config_path):
        pkg_root = os.path.dirname(
            os.path.dirname(os.path.abspath(__file__))
        )
        config_path = os.path.join(pkg_root, "..", config_path)
        config_path = os.path.normpath(config_path)

    _server = ConceptViTServer(config_path)
    logger.info("ConceptViT server ready (mode=%s)", _server.cfg.deploy.mode)


@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(request: ImageRequest) -> PredictResponse:
    """Predict concepts for a single base64-encoded image."""
    if _server is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Server not initialised.",
        )

    try:
        result = _server.predict(request.image, request.mode)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal prediction error: {exc}",
        ) from exc

    return PredictResponse(
        concepts=result["concepts"],
        routing_weights=result["routing_weights"],
        latency_ms=result["latency_ms"],
        mode=result["mode"],
    )


@app.post("/batch", response_model=list[PredictResponse])
def batch_endpoint(request: BatchRequest) -> list[PredictResponse]:
    """Predict concepts for a batch of base64-encoded images."""
    if _server is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Server not initialised.",
        )

    try:
        results = _server.batch_predict(request.images, request.mode)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Batch prediction failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal batch prediction error: {exc}",
        ) from exc

    return [
        PredictResponse(
            concepts=r["concepts"],
            routing_weights=r["routing_weights"],
            latency_ms=r["latency_ms"],
            mode=r["mode"],
        )
        for r in results
    ]
