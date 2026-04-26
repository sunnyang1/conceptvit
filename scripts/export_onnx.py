"""ONNX export script for ConceptViT.

Loads a PyTorch checkpoint, builds the full model graph (LaSt-ViT +
KimiLinearAttention + router + classification head), and exports it to
ONNX with dynamic batch support.
"""

from __future__ import annotations

import argparse
import logging
import os
from typing import Any

import torch
import torch.nn as nn
from omegaconf import OmegaConf

from conceptvit.models.kimi_linear import KimiLinearAttention
from conceptvit.models.lastvit import LaStViT
from conceptvit.models.router import ConceptRouter

logger = logging.getLogger(__name__)


class _ExportWrapper(nn.Module):
    """Wrapper that bundles LaSt-ViT, Kimi Linear, router, and head.

    This container is used purely for ONNX export.  It guarantees that
    the forward signature and outputs match what the export script expects.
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

        self.kimi = KimiLinearAttention(
            dim=getattr(m, "embed_dim", 768),
            depth=getattr(m, "num_layers", 12),
            num_heads=getattr(m, "num_heads", 12),
            mlp_ratio=getattr(m, "mlp_ratio", 4.0),
            drop_rate=0.0,
            use_kda=True,
        )

        self.router = ConceptRouter(
            dim=getattr(m, "embed_dim", 768),
            num_concepts=getattr(m, "num_concepts", 128),
            top_k=getattr(m, "top_k", 2),
            temperature=0.1,
            load_balance_coeff=0.0,
        )

        embed_dim = getattr(m, "embed_dim", 768)
        num_concepts = getattr(m, "num_concepts", 128)
        self.concept_centers = nn.Parameter(
            torch.randn(num_concepts, embed_dim) * 0.02
        )

        self.head = nn.Linear(embed_dim, getattr(m, "num_classes", 1000))

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass for ONNX export.

        Parameters
        ----------
        images:
            Input image tensor ``[B, 3, H, W]``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            - logits ``[B, num_classes]``
            - concepts ``[B, K]`` (expert indices)
            - routing_weights ``[B, K]``
        """
        patches, stability = self.lastvit(images)
        refined_patches, _ = self.kimi(patches)
        cls_feature = self.lastvit.selective_aggregate(
            refined_patches, stability, k_ratio=0.15
        )
        logits = self.head(cls_feature)

        route_result = self.router.route(
            cls_feature,
            self.concept_centers,
            k=self.router.top_k,
        )
        concepts = route_result["expert_indices"]
        routing_weights = route_result["weights"]
        return logits, concepts, routing_weights


def _load_config_near_checkpoint(checkpoint_path: str) -> Any:
    """Attempt to load a matching config near the checkpoint.

    Parameters
    ----------
    checkpoint_path:
        Path to the ``.pth`` checkpoint.

    Returns
    -------
    OmegaConf config object (or dict-like).
    """
    # Try to find a sibling config file
    ckpt_dir = os.path.dirname(checkpoint_path)
    candidates = [
        os.path.join(ckpt_dir, "config.yaml"),
        os.path.join(ckpt_dir, "cfg.yaml"),
    ]
    for cand in candidates:
        if os.path.isfile(cand):
            return OmegaConf.load(cand)

    # Fallback to the default deploy config
    pkg_root = os.path.dirname(os.path.abspath(__file__))
    default_cfg = os.path.join(pkg_root, "..", "configs", "deploy", "edge.yaml")
    if os.path.isfile(default_cfg):
        cfg = OmegaConf.load(default_cfg)
    else:
        cfg = OmegaConf.create({})

    # Ensure a ``model`` block exists
    if "model" not in cfg:
        model_cfg_path = os.path.join(
            pkg_root, "..", "configs", "model", "lastvit_base.yaml"
        )
        if os.path.isfile(model_cfg_path):
            model_cfg = OmegaConf.load(model_cfg_path)
            cfg.model = model_cfg
        else:
            cfg.model = {
                "img_size": 224,
                "patch_size": 16,
                "embed_dim": 768,
                "depth": 12,
                "num_heads": 12,
                "mlp_ratio": 4.0,
                "drop_rate": 0.1,
                "num_classes": 1000,
                "num_concepts": 128,
                "top_k": 2,
                "num_layers": 12,
            }
    return cfg


def main(
    checkpoint_path: str,
    output_path: str | None = None,
    img_size: int = 224,
) -> None:
    """Export a ConceptViT checkpoint to ONNX.

    Parameters
    ----------
    checkpoint_path:
        Path to the PyTorch ``.pth`` / ``.pt`` checkpoint.
    output_path:
        Destination ONNX file path. If ``None``, the path is derived from
        ``checkpoint_path`` by replacing the extension with ``.onnx``.
    img_size:
        Spatial resolution of the dummy input image (default ``224``).
    """
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    if output_path is None:
        base, _ = os.path.splitext(checkpoint_path)
        output_path = base + ".onnx"

    logger.info("Loading checkpoint from %s", checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    if not isinstance(state_dict, dict):
        raise TypeError(
            f"Checkpoint does not contain a state dict: {type(state_dict)}"
        )

    cfg = _load_config_near_checkpoint(checkpoint_path)

    # Build model
    logger.info("Building export wrapper …")
    model = _ExportWrapper(cfg)
    model.eval()

    # Load weights (strict=False because the export wrapper is a subset)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        logger.warning("Missing keys: %s", missing[:10])
    if unexpected:
        logger.warning("Unexpected keys: %s", unexpected[:10])

    # Create dummy input
    dummy_input = torch.randn(1, 3, img_size, img_size)

    # Export to ONNX
    logger.info("Exporting to %s (img_size=%d) …", output_path, img_size)
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        operator_export_type=torch.onnx.OperatorExportTypes.ONNX_ATEN_FALLBACK,
        input_names=["images"],
        output_names=["logits", "concepts", "routing_weights"],
        dynamic_axes={
            "images": {0: "batch_size"},
            "logits": {0: "batch_size"},
            "concepts": {0: "batch_size"},
            "routing_weights": {0: "batch_size"},
        },
    )

    # Validate the exported ONNX model
    _validate_onnx(output_path)

    logger.info("ONNX export complete: %s", output_path)
    logger.info("  Input : images [batch_size, 3, %d, %d]", img_size, img_size)
    logger.info("  Outputs: logits, concepts, routing_weights")


def _validate_onnx(path: str) -> None:
    """Run ONNX checker and a quick onnxruntime inference sanity check.

    Parameters
    ----------
    path:
        Path to the exported ``.onnx`` file.
    """
    import onnx

    logger.info("Validating ONNX model …")
    onnx_model = onnx.load(path)
    onnx.checker.check_model(onnx_model)
    logger.info("ONNX checker passed.")

    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(path)
        input_name = sess.get_inputs()[0].name
        img_size = sess.get_inputs()[0].shape[2]
        if img_size is None:
            img_size = 224
        dummy = torch.randn(1, 3, int(img_size), int(img_size)).numpy()
        outputs = sess.run(None, {input_name: dummy})
        logger.info(
            "ONNX Runtime sanity-check passed (outputs=%d).", len(outputs)
        )
    except ImportError:
        logger.info("onnxruntime not installed; skipping runtime validation.")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Export a ConceptViT checkpoint to ONNX."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to the PyTorch checkpoint (.pth).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output ONNX file path (default: same name with .onnx).",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=224,
        help="Input image size for the dummy tensor (default: 224).",
    )
    args = parser.parse_args()
    main(args.checkpoint, args.output, args.img_size)
