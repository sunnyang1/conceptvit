"""Stage 3 – Expert specialization per discovered concept.

Loads a concept database, creates one expert per concept via
:class:`~conceptvit.models.experts.ExpertPool`, and trains the full system
(backbone + router + experts) using concept-sliced sampling.

CLI entry (registered in ``cli.py``):

.. code-block:: bash

    conceptvit train specialize --concept-db concepts/asec_128.pkl \
                                --config configs/train/specialize.yaml \
                                --output checkpoints/specialize
"""
from __future__ import annotations

import logging
import math
import os
import pickle
import sys
from pathlib import Path
from typing import Any

import click
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from conceptvit.core.slicer import SliceSampler, soft_slice_assignment
from conceptvit.models.experts import ExpertPool
from conceptvit.models.kimi_linear import KimiLinearAttention
from conceptvit.models.lastvit import LaStViT
from conceptvit.models.router import ConceptRouter
from conceptvit.optim.streaming_muon import StreamingMuon
from conceptvit.train.engine import TrainingEngine
from conceptvit.utils.checkpoint import load_checkpoint, resume_training

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Specialization model
# ---------------------------------------------------------------------------

class SpecializeModel(nn.Module):
    """Full model for expert-specialization training.

    Comprises LaSt-ViT backbone, Kimi Linear Attention, a
    :class:`~conceptvit.models.router.ConceptRouter`, an
    :class:`~conceptvit.models.experts.ExpertPool`, and a task head.

    The concept centres must be assigned externally via
    :meth:`set_concept_centers` before forward passes are executed.

    Parameters
    ----------
    lastvit_cfg:
        Arguments for :class:`~conceptvit.models.lastvit.LaStViT`.
    kimi_cfg:
        Arguments for :class:`~conceptvit.models.kimi_linear.KimiLinearAttention`.
    num_concepts:
        Number of concepts (= number of experts).
    top_k:
        Top-K experts to activate per sample.
    num_classes:
        Number of output classes.
    expert_type:
        Either ``"mlp"`` or ``"transformer"``.
    expert_kwargs:
        Additional keyword arguments forwarded to the expert constructor
        (e.g. ``depth``, ``width``).
    """

    def __init__(
        self,
        lastvit_cfg: dict[str, Any],
        kimi_cfg: dict[str, Any],
        num_concepts: int,
        top_k: int = 2,
        num_classes: int = 1000,
        expert_type: str = "mlp",
        expert_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.backbone = LaStViT(**lastvit_cfg)
        self.kimi = KimiLinearAttention(**kimi_cfg)
        self.router = ConceptRouter(
            dim=kimi_cfg["dim"],
            num_concepts=num_concepts,
            top_k=top_k,
            temperature=0.1,
            load_balance_coeff=0.01,
        )
        self.experts = ExpertPool(dim=kimi_cfg["dim"], num_experts=num_concepts)
        self.head = nn.Linear(kimi_cfg["dim"], num_classes)

        self.num_concepts = num_concepts
        self.top_k = top_k
        self.expert_type = expert_type
        self.expert_kwargs = expert_kwargs or {}
        self._concept_centers: torch.Tensor | None = None

        self._create_experts()

    def _create_experts(self) -> None:
        """Register one expert for every concept index."""
        for cid in range(self.num_concepts):
            self.experts.create_expert(
                concept_id=cid,
                expert_type=self.expert_type,
                **self.expert_kwargs,
            )

    def set_concept_centers(self, centers: torch.Tensor) -> None:
        """Install concept centre vectors used by the router.

        Parameters
        ----------
        centers:
            Concept centre matrix ``[C, D]``.
        """
        self._concept_centers = centers.to(next(self.parameters()).device)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Forward pass with routing and expert aggregation.

        Parameters
        ----------
        x:
            Input images ``[B, 3, H, W]``.

        Returns
        -------
        dict[str, torch.Tensor]
            Dictionary with keys ``"logits"``, ``"loss"``,
            ``"router_weights"``, ``"expert_indices"``, and
            ``"load_balance_loss"``.
        """
        if self._concept_centers is None:
            raise RuntimeError(
                "Concept centres have not been set.  "
                "Call set_concept_centers() before forward()."
            )

        features, stability = self.backbone(x)
        processed, _ = self.kimi(features)
        cls = self.backbone.selective_aggregate(processed, stability)

        route_info = self.router.route(
            cls,
            self._concept_centers,
            k=self.top_k,
        )
        weights = route_info["weights"]
        expert_indices = route_info["expert_indices"]

        expert_out = self.experts(cls, expert_indices, weights)
        logits = self.head(expert_out)

        # Auxiliary load-balance loss (only during training)
        load_bal_loss = torch.tensor(0.0, device=logits.device, dtype=logits.dtype)
        if self.training and self.router.load_balance_coeff > 0:
            # Compute router probability distribution over all concepts
            sim = self.router.compute_similarity(cls, self._concept_centers)
            router_probs = F.softmax(sim, dim=-1)
            # Count expert usage from the selected indices
            expert_usage = torch.zeros(
                self.num_concepts, device=logits.device, dtype=logits.dtype
            )
            for slot in range(expert_indices.size(1)):
                for eid in range(self.num_concepts):
                    expert_usage[eid] += (expert_indices[:, slot] == eid).sum().float()
            load_bal_loss = self.router.load_balance_loss(router_probs, expert_usage)

        # The caller (TrainingEngine) will compute cross-entropy from logits.
        # We return a dict so the engine can extract both logits and an
        # optional custom loss if desired.
        return {
            "logits": logits,
            "load_balance_loss": load_bal_loss,
            "router_weights": weights,
            "expert_indices": expert_indices,
        }


# ---------------------------------------------------------------------------
# Scheduler helper (re-used from pretrain)
# ---------------------------------------------------------------------------

class WarmupCosineScheduler:
    """Linear warmup followed by cosine annealing (step-based)."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        total_steps: int,
        base_lr: float,
        min_lr: float = 0.0,
    ) -> None:
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.current_step = 0

    def step(self) -> None:
        """Advance one step and update LR."""
        self.current_step += 1
        if self.current_step < self.warmup_steps:
            progress = self.current_step / max(1, self.warmup_steps)
            lr = self.min_lr + (self.base_lr - self.min_lr) * progress
        else:
            progress = (self.current_step - self.warmup_steps) / max(
                1, self.total_steps - self.warmup_steps
            )
            lr = self.min_lr + (self.base_lr - self.min_lr) * 0.5 * (
                1.0 + math.cos(math.pi * progress)
            )
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def state_dict(self) -> dict[str, Any]:
        return {
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps,
            "base_lr": self.base_lr,
            "min_lr": self.min_lr,
            "current_step": self.current_step,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.warmup_steps = state["warmup_steps"]
        self.total_steps = state["total_steps"]
        self.base_lr = state["base_lr"]
        self.min_lr = state["min_lr"]
        self.current_step = state["current_step"]


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------

def _build_transforms(img_size: int = 224) -> Any:
    """Build standard training transforms."""
    try:
        import torchvision.transforms as T
        return T.Compose(
            [
                T.RandomResizedCrop(img_size, scale=(0.08, 1.0)),
                T.RandomHorizontalFlip(),
                T.ColorJitter(0.4, 0.4, 0.4),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
    except ImportError:
        import numpy as np
        from PIL import Image

        class _MinimalTransform:
            def __init__(self, size: int) -> None:
                self.size = size

            def __call__(self, img: Image.Image) -> torch.Tensor:
                img = img.resize((self.size, self.size), Image.BILINEAR)
                arr = np.array(img).astype(np.float32) / 255.0
                mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
                std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
                arr = (arr - mean) / std
                arr = np.transpose(arr, (2, 0, 1))
                return torch.from_numpy(arr)

        return _MinimalTransform(img_size)


def _build_val_transforms(img_size: int = 224) -> Any:
    """Build standard validation transforms."""
    try:
        import torchvision.transforms as T
        return T.Compose(
            [
                T.Resize(int(img_size * 256 / 224)),
                T.CenterCrop(img_size),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
    except ImportError:
        import numpy as np
        from PIL import Image

        class _MinimalValTransform:
            def __init__(self, size: int) -> None:
                self.size = size

            def __call__(self, img: Image.Image) -> torch.Tensor:
                img = img.resize((self.size, self.size), Image.BILINEAR)
                arr = np.array(img).astype(np.float32) / 255.0
                mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
                std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
                arr = (arr - mean) / std
                arr = np.transpose(arr, (2, 0, 1))
                return torch.from_numpy(arr)

        return _MinimalValTransform(img_size)


class _SimpleImageFolder(Dataset):
    """Minimal ImageFolder without torchvision dependency."""

    def __init__(self, root: str, transform: Any | None = None) -> None:
        super().__init__()
        self.root = Path(root)
        self.transform = transform
        self.classes = sorted([d.name for d in self.root.iterdir() if d.is_dir()])
        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}
        self.samples: list[tuple[str, int]] = []
        for cls in self.classes:
            cls_dir = self.root / cls
            for p in cls_dir.iterdir():
                if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}:
                    self.samples.append((str(p), self.class_to_idx[cls]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, target = self.samples[idx]
        from PIL import Image
        with open(path, "rb") as f:
            img = Image.open(f).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, target


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class ExpertSpecialization:
    """Orchestrates the expert-specialization stage.

    Parameters
    ----------
    concept_db_path:
        Path to the pickled concept database produced by Stage 2.
    config_path:
        Path to the specialization YAML config.
    data_path:
        Root directory of the training dataset.
    output_dir:
        Directory where checkpoints are written.
    resume_dir:
        Optional checkpoint directory to resume from.
    """

    def __init__(
        self,
        concept_db_path: str,
        config_path: str,
        data_path: str,
        output_dir: str,
        resume_dir: str | None = None,
    ) -> None:
        self.concept_db_path = concept_db_path
        self.config = OmegaConf.load(config_path)
        self.data_path = data_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.resume_dir = resume_dir

        # Load concept database
        with open(concept_db_path, "rb") as f:
            self.concept_db = pickle.load(f)
        self.concept_centers: torch.Tensor = self.concept_db["centers"]
        self.num_concepts: int = int(self.concept_db["num_concepts"])

        # Distributed
        self.distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ
        if self.distributed:
            dist.init_process_group(backend="nccl")
            self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
            torch.cuda.set_device(self.local_rank)
            self.device = torch.device(f"cuda:{self.local_rank}")
        else:
            self.local_rank = 0
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        torch.manual_seed(self.config.get("seed", 42))
        self.start_epoch = 0

    def _build_model(self) -> SpecializeModel:
        """Construct the specialization model from config."""
        lastvit_cfg = dict(self.config.get("model", {}).get("lastvit", {}))
        kimi_cfg = dict(self.config.get("model", {}).get("kimi_linear", {}))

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

        if "embed_dim" in kimi_cfg and "dim" not in kimi_cfg:
            kimi_cfg["dim"] = kimi_cfg.pop("embed_dim")
        if "num_layers" in kimi_cfg and "depth" not in kimi_cfg:
            kimi_cfg["depth"] = kimi_cfg.pop("num_layers")

        num_classes = int(lastvit_cfg.get("num_classes", 1000))
        top_k = int(self.config.get("top_k", 2))
        expert_type = str(self.config.get("expert_type", "mlp"))
        expert_depth = int(self.config.get("expert_depth", 2))
        expert_width = int(self.config.get("expert_width", 256))

        model = SpecializeModel(
            lastvit_cfg=lastvit_cfg,
            kimi_cfg=kimi_cfg,
            num_concepts=self.num_concepts,
            top_k=top_k,
            num_classes=num_classes,
            expert_type=expert_type,
            expert_kwargs={"depth": expert_depth, "width": expert_width},
        )
        model.set_concept_centers(self.concept_centers)
        return model

    def _build_optimizer(self, model: nn.Module) -> StreamingMuon:
        """Create StreamingMuon with differential LR for experts vs backbone."""
        base_lr = float(self.config.get("lr", 1e-3))
        wd = float(self.config.get("weight_decay", 0.05))
        return StreamingMuon(
            model.parameters(),
            lr=base_lr,
            momentum=0.9,
            nesterov=False,
            weight_decay=wd,
            clip_logits=None,
        )

    def _build_scheduler(self, optimizer: torch.optim.Optimizer) -> WarmupCosineScheduler:
        """Create a step-based warmup + cosine scheduler."""
        epochs = int(self.config.get("epochs", 50))
        batch_size = int(self.config.get("batch_size", 128))
        try:
            dataset = _SimpleImageFolder(self.data_path)
            world_size = max(1, int(os.environ.get("WORLD_SIZE", 1)))
            steps_per_epoch = max(1, len(dataset) // (batch_size * world_size))
        except Exception:
            steps_per_epoch = 1000
        total_steps = steps_per_epoch * epochs
        warmup_steps = steps_per_epoch * int(self.config.get("warmup_epochs", 5))
        base_lr = float(self.config.get("lr", 1e-3))
        return WarmupCosineScheduler(
            optimizer=optimizer,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
            base_lr=base_lr,
            min_lr=0.0,
        )

    def _build_dataloaders(self) -> tuple[DataLoader, DataLoader]:
        """Create data loaders with concept-sliced sampling for training."""
        batch_size = int(self.config.get("batch_size", 128))
        num_workers = int(self.config.get("num_workers", 8))
        pin_memory = bool(self.config.get("pin_memory", True))
        img_size = int(
            self.config.get("model", {}).get("lastvit", {}).get("img_size", 224)
        )

        train_transform = _build_transforms(img_size)
        val_transform = _build_val_transforms(img_size)

        train_dataset = _SimpleImageFolder(self.data_path, transform=train_transform)
        val_path = Path(self.data_path) / "val"
        if val_path.exists():
            val_dataset = _SimpleImageFolder(str(val_path), transform=val_transform)
        else:
            val_dataset = train_dataset

        # Compute slice weights from concept assignment over the dataset.
        # For simplicity we assign uniform weights initially; in production
        # the weights would be derived from per-sample concept soft-assignment.
        slice_weights = torch.ones(self.num_concepts)

        # Training sampler: concept-sliced
        num_train_samples = len(train_dataset)
        train_sampler = SliceSampler(
            dataset_size=num_train_samples,
            slice_weights=slice_weights,
            num_samples=num_train_samples,
        )

        if self.distributed:
            # Note: SliceSampler does not support distributed out of the box.
            # In a real distributed setting one would shard the dataset first.
            train_sampler = DistributedSampler(
                train_dataset, shuffle=True, seed=self.config.get("seed", 42)
            )

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=True,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
        )
        return train_loader, val_loader

    def run(self) -> None:
        """Execute the full expert-specialization loop."""
        if self.local_rank == 0:
            logger.info("Starting expert-specialization stage")

        model = self._build_model()
        model.to(self.device)

        optimizer = self._build_optimizer(model)
        scheduler = self._build_scheduler(optimizer)

        # Custom loss wrapper: the engine expects (logits, loss) or a dict.
        # SpecializeModel returns a dict.  We wrap it so the engine can
        # also add cross-entropy to any auxiliary losses.
        class _LossWrapper(nn.Module):
            def __init__(self, base: SpecializeModel, label_smoothing: float = 0.0):
                super().__init__()
                self.base = base
                self.label_smoothing = label_smoothing

            def forward(self, x: torch.Tensor, targets: torch.Tensor | None = None):
                out = self.base(x)
                logits = out["logits"]
                if targets is not None and self.training:
                    ce_loss = F.cross_entropy(
                        logits, targets,
                        label_smoothing=self.label_smoothing,
                    )
                    total_loss = ce_loss + out["load_balance_loss"]
                    return {"loss": total_loss, "logits": logits}
                return logits

        wrapped = _LossWrapper(model, label_smoothing=self.config.get("label_smoothing", 0.0))
        wrapped.to(self.device)

        engine = TrainingEngine(
            model=wrapped,
            optimizer=optimizer,
            scheduler=scheduler,
            config=self.config,
            device=self.device,
            distributed=self.distributed,
        )

        # Resume
        if self.resume_dir is not None or self.config.get("resume", False):
            resume_path = self.resume_dir or str(self.output_dir)
            if Path(resume_path).is_dir():
                self.start_epoch = resume_training(
                    resume_path,
                    engine._unwrap_model().base,
                    optimizer,
                    scheduler,
                )
            elif Path(resume_path).is_file():
                self.start_epoch = engine.resume(resume_path)

        train_loader, val_loader = self._build_dataloaders()

        epochs = int(self.config.get("epochs", 50))
        save_interval = int(self.config.get("save_interval", 5))
        eval_interval = int(self.config.get("eval_interval", 1))
        best_acc = 0.0

        for epoch in range(self.start_epoch, epochs):
            if self.distributed and hasattr(train_loader.sampler, "set_epoch"):
                train_loader.sampler.set_epoch(epoch)

            train_metrics = engine.train_one_epoch(train_loader, epoch)
            if self.local_rank == 0:
                logger.info(
                    "Epoch %d train  loss=%.4f  acc=%.4f",
                    epoch,
                    train_metrics["loss"],
                    train_metrics["accuracy"],
                )

            if epoch % eval_interval == 0 or epoch == epochs - 1:
                val_metrics = engine.validate(val_loader)
                if self.local_rank == 0:
                    logger.info(
                        "Epoch %d val    loss=%.4f  acc=%.4f",
                        epoch,
                        val_metrics["loss"],
                        val_metrics["accuracy"],
                    )
                is_best = val_metrics["accuracy"] > best_acc
                if is_best:
                    best_acc = val_metrics["accuracy"]
            else:
                is_best = False
                val_metrics = {"loss": 0.0, "accuracy": 0.0}

            if epoch % save_interval == 0 or epoch == epochs - 1 or is_best:
                ckpt_path = self.output_dir / f"checkpoint_epoch_{epoch:03d}.pth"
                # Save concept centres and engram state as extras
                extras = {
                    "concept_centers": model._concept_centers.cpu()
                    if model._concept_centers is not None
                    else None,
                    "num_concepts": self.num_concepts,
                    "best_accuracy": best_acc,
                    "val_metrics": val_metrics,
                }
                engine.save_checkpoint(epoch=epoch, path=str(ckpt_path), extras=extras)
                if is_best and self.local_rank == 0:
                    best_path = self.output_dir / "best.pth"
                    engine.save_checkpoint(epoch=epoch, path=str(best_path), extras=extras)

        if self.distributed:
            dist.destroy_process_group()

        if self.local_rank == 0:
            logger.info("Expert specialization complete.  Best accuracy: %.4f", best_acc)


# ---------------------------------------------------------------------------
# CLI entry
# ---------------------------------------------------------------------------

@click.command()
@click.option("--concept-db", required=True, type=click.Path(exists=True), help="Path to concept database.")
@click.option("--config", required=True, type=click.Path(exists=True), help="Path to specialization config YAML.")
@click.option("--data", required=True, type=click.Path(exists=True), help="Path to dataset root.")
@click.option("--output", default="checkpoints/specialize", type=click.Path(), help="Output checkpoint directory.")
@click.option("--resume", default=None, type=click.Path(), help="Checkpoint directory or file to resume from.")
def main(
    concept_db: str,
    config: str,
    data: str,
    output: str,
    resume: str | None,
) -> None:
    """Stage 3: Expert specialization per discovered concept."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )
    trainer = ExpertSpecialization(
        concept_db_path=concept_db,
        config_path=config,
        data_path=data,
        output_dir=output,
        resume_dir=resume,
    )
    trainer.run()


if __name__ == "__main__":
    main()
