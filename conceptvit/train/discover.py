"""Stage 2 – Concept discovery via ASE-Clustering.

Loads a pretrained checkpoint, extracts patch-level features from the
LaSt-ViT backbone, accumulates them across the dataset, and runs
two-stage ASEC clustering to produce concept centres.

CLI entry (registered in ``cli.py``):

.. code-block:: bash

    conceptvit train discover --checkpoint checkpoints/pretrain/best.pth \
                              --data /path/to/imagenet \
                              --num-concepts 128 \
                              --output concepts/asec_128.pkl
"""
from __future__ import annotations

import logging
import os
import pickle
import sys
from pathlib import Path
from typing import Any

import click
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from conceptvit.core.concepts import asec_cluster
from conceptvit.models.kimi_linear import KimiLinearAttention
from conceptvit.models.lastvit import LaStViT
from conceptvit.utils.checkpoint import load_checkpoint

logger = logging.getLogger(__name__)


class ConceptDiscovery:
    """Discover visual concepts by clustering patch features.

    Parameters
    ----------
    checkpoint_path:
        Path to a pretrained checkpoint (``.pth``) containing at least
        ``model_state_dict``.
    data_path:
        Root directory of the dataset used for feature extraction.
    num_concepts:
        Target number of clusters for ASEC.
    output_path:
        Destination path for the pickled concept database.
    config_path:
        Optional path to a YAML config that describes model architecture.
        If ``None``, sensible defaults are inferred from the checkpoint.
    batch_size:
        Batch size for feature extraction.
    num_workers:
        DataLoader workers.
    device:
        ``torch.device`` for inference.
    """

    def __init__(
        self,
        checkpoint_path: str,
        data_path: str,
        num_concepts: int,
        output_path: str,
        config_path: str | None = None,
        batch_size: int = 128,
        num_workers: int = 8,
        device: torch.device | None = None,
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.data_path = data_path
        self.num_concepts = num_concepts
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.config_path = config_path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------------
    # Model construction
    # ------------------------------------------------------------------

    def _build_model(self) -> nn.Module:
        """Construct the backbone (LaSt-ViT + Kimi Linear) from config."""
        if self.config_path is not None:
            cfg = OmegaConf.load(self.config_path)
            lastvit_cfg = dict(cfg.get("model", {}).get("lastvit", {}))
            kimi_cfg = dict(cfg.get("model", {}).get("kimi_linear", {}))
        else:
            lastvit_cfg = {}
            kimi_cfg = {}

        # Fallback defaults
        if not lastvit_cfg:
            lastvit_cfg = {
                "img_size": 224,
                "patch_size": 16,
                "embed_dim": 768,
                "depth": 12,
                "num_heads": 12,
                "mlp_ratio": 4.0,
                "drop_rate": 0.1,
            }
        if not kimi_cfg:
            kimi_cfg = {
                "dim": 768,
                "depth": 4,
                "num_heads": 12,
                "mlp_ratio": 4.0,
                "drop_rate": 0.0,
                "use_kda": True,
            }

        # Compatibility mappings
        if "embed_dim" in kimi_cfg and "dim" not in kimi_cfg:
            kimi_cfg["dim"] = kimi_cfg.pop("embed_dim")
        if "num_layers" in kimi_cfg and "depth" not in kimi_cfg:
            kimi_cfg["depth"] = kimi_cfg.pop("num_layers")

        backbone = LaStViT(**lastvit_cfg)
        kimi = KimiLinearAttention(**kimi_cfg)

        model = nn.Sequential(
            ("backbone", backbone),
            ("kimi", kimi),
        )
        return model

    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _extract_features(self, model: nn.Module) -> torch.Tensor:
        """Run the dataset through the backbone and collect patch features.

        Returns a concatenated tensor of shape ``[total_patches, D]``.
        """
        # Minimal transform (resize + normalise) – no augmentation needed
        try:
            import torchvision.transforms as T
            transform = T.Compose(
                [
                    T.Resize(224),
                    T.CenterCrop(224),
                    T.ToTensor(),
                    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            )
        except ImportError:
            import numpy as np
            from PIL import Image

            class _SimpleTransform:
                def __call__(self, img: Image.Image) -> torch.Tensor:
                    img = img.resize((224, 224), Image.BILINEAR)
                    arr = np.array(img).astype(np.float32) / 255.0
                    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
                    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
                    arr = (arr - mean) / std
                    arr = np.transpose(arr, (2, 0, 1))
                    return torch.from_numpy(arr)

            transform = _SimpleTransform()

        # Dataset
        try:
            from torchvision.datasets import ImageFolder
            dataset = ImageFolder(self.data_path, transform=transform)
        except ImportError:
            # Minimal fallback
            root = Path(self.data_path)
            classes = sorted([d.name for d in root.iterdir() if d.is_dir()])
            class_to_idx = {cls: i for i, cls in enumerate(classes)}
            samples = []
            for cls in classes:
                cls_dir = root / cls
                for p in cls_dir.iterdir():
                    if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}:
                        samples.append((str(p), class_to_idx[cls]))

            class _SimpleDataset(torch.utils.data.Dataset):
                def __init__(self, samples, transform):
                    self.samples = samples
                    self.transform = transform

                def __len__(self):
                    return len(self.samples)

                def __getitem__(self, idx):
                    path, target = self.samples[idx]
                    from PIL import Image
                    with open(path, "rb") as f:
                        img = Image.open(f).convert("RGB")
                    if self.transform is not None:
                        img = self.transform(img)
                    return img, target

            dataset = _SimpleDataset(samples, transform)

        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=False,
        )

        model.eval()
        all_features: list[torch.Tensor] = []

        for batch_idx, (images, _) in enumerate(dataloader):
            images = images.to(self.device, non_blocking=True)
            # backbone outputs [B, N, D]; kimi outputs [B, N, D]
            features, _ = model[0](images)  # LaStViT
            processed, _ = model[1](features)  # KimiLinearAttention
            # Flatten batch and patch dimensions: [B, N, D] -> [B*N, D]
            b, n, d = processed.shape
            processed = processed.view(b * n, d)
            all_features.append(processed.cpu())

            if batch_idx % 50 == 0:
                logger.info("Extracted %d / %d batches", batch_idx, len(dataloader))

        return torch.cat(all_features, dim=0)

    # ------------------------------------------------------------------
    # Main run
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Execute the full discovery pipeline: extract, cluster, save."""
        logger.info("Loading checkpoint from %s", self.checkpoint_path)
        checkpoint = load_checkpoint(self.checkpoint_path, map_location="cpu")

        model = self._build_model()
        # Load only backbone + kimi weights from the checkpoint
        model_state = checkpoint.get("model_state_dict", checkpoint)
        # Filter keys that belong to backbone or kimi
        filtered: dict[str, torch.Tensor] = {}
        for k, v in model_state.items():
            if k.startswith("backbone.") or k.startswith("kimi."):
                filtered[k] = v
        if filtered:
            missing, unexpected = model.load_state_dict(filtered, strict=False)
            if missing:
                logger.warning("Missing keys: %s", missing)
            if unexpected:
                logger.warning("Unexpected keys: %s", unexpected)
        else:
            # If the checkpoint stores a raw state_dict without prefixes,
            # try loading directly (strict=False)
            model.load_state_dict(model_state, strict=False)

        model.to(self.device)

        logger.info("Extracting patch features from %s", self.data_path)
        features = self._extract_features(model)
        logger.info("Collected %d patch features of dim %d", features.size(0), features.size(1))

        logger.info(
            "Running ASEC clustering (num_clusters=%d)",
            self.num_concepts,
        )
        centers, assignments = asec_cluster(
            features,
            num_clusters=self.num_concepts,
            max_iters=10,
        )
        logger.info(
            "Clustering complete.  Centers shape: %s  Assignments shape: %s",
            centers.shape,
            assignments.shape,
        )

        concept_db = {
            "centers": centers,
            "assignments": assignments,
            "num_concepts": self.num_concepts,
            "feature_dim": features.size(1),
            "num_patches": features.size(0),
        }

        with open(self.output_path, "wb") as f:
            pickle.dump(concept_db, f)
        logger.info("Concept database saved to %s", self.output_path)


# ---------------------------------------------------------------------------
# CLI entry
# ---------------------------------------------------------------------------

@click.command()
@click.option("--checkpoint", required=True, type=click.Path(exists=True), help="Path to pretrained checkpoint.")
@click.option("--data", required=True, type=click.Path(exists=True), help="Path to dataset root.")
@click.option("--num-concepts", default=128, type=int, help="Number of concepts to discover.")
@click.option("--output", default="concepts/asec_128.pkl", type=click.Path(), help="Output concept database path.")
@click.option("--config", default=None, type=click.Path(exists=True), help="Optional model config YAML.")
@click.option("--batch-size", default=128, type=int, help="Batch size for feature extraction.")
def main(
    checkpoint: str,
    data: str,
    num_concepts: int,
    output: str,
    config: str | None,
    batch_size: int,
) -> None:
    """Stage 2: Discover visual concepts via ASEC clustering."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )
    discovery = ConceptDiscovery(
        checkpoint_path=checkpoint,
        data_path=data,
        num_concepts=num_concepts,
        output_path=output,
        config_path=config,
        batch_size=batch_size,
    )
    discovery.run()


if __name__ == "__main__":
    main()
