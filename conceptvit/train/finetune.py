"""Stage 4 – Task-specific finetuning.

Loads a specialization checkpoint, applies a freeze / unfreeze strategy
(low LR for backbone, higher LR for task head), and fine-tunes the full
system on a downstream classification dataset.

CLI entry (registered in ``cli.py``):

.. code-block:: bash

    conceptvit train finetune --config configs/train/finetune.yaml \
                            --resume checkpoints/specialize/ \
                            --data /path/to/downstream \
                            --output checkpoints/finetune
"""
from __future__ import annotations

import logging
import math
import os
import sys
from pathlib import Path
from typing import Any

import click
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from conceptvit.models.experts import ExpertPool
from conceptvit.models.kimi_linear import KimiLinearAttention
from conceptvit.models.lastvit import LaStViT
from conceptvit.models.router import ConceptRouter
from conceptvit.optim.streaming_muon import StreamingMuon
from conceptvit.train.engine import TrainingEngine
from conceptvit.utils.checkpoint import load_checkpoint, resume_training

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Finetune model
# ---------------------------------------------------------------------------

class FinetuneModel(nn.Module):
    """Full ConceptViT model for task finetuning.

    Loads a specialization checkpoint and optionally replaces the task
    head for a different number of downstream classes.

    Parameters
    ----------
    lastvit_cfg:
        LaSt-ViT config dict.
    kimi_cfg:
        Kimi Linear Attention config dict.
    num_concepts:
        Number of discovered concepts.
    top_k:
        Top-K routing.
    num_classes:
        Number of target classes for the new task head.
    expert_type:
        Expert architecture (``"mlp"`` or ``"transformer"``).
    expert_kwargs:
        Extra arguments for expert construction.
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
            load_balance_coeff=0.0,  # disable auxiliary loss in finetune
        )
        self.experts = ExpertPool(dim=kimi_cfg["dim"], num_experts=num_concepts)
        self.head = nn.Linear(kimi_cfg["dim"], num_classes)

        self.num_concepts = num_concepts
        self.top_k = top_k
        self.expert_type = expert_type
        self.expert_kwargs = expert_kwargs or {}

        # Create experts
        for cid in range(self.num_concepts):
            self.experts.create_expert(
                concept_id=cid,
                expert_type=self.expert_type,
                **self.expert_kwargs,
            )

        self._concept_centers: torch.Tensor | None = None

    def set_concept_centers(self, centers: torch.Tensor) -> None:
        """Install concept centres.

        Parameters
        ----------
        centers:
            Concept centre matrix ``[C, D]``.
        """
        self._concept_centers = centers.to(next(self.parameters()).device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x:
            Input images ``[B, 3, H, W]``.

        Returns
        -------
        torch.Tensor
            Classification logits ``[B, num_classes]``.
        """
        if self._concept_centers is None:
            raise RuntimeError(
                "Concept centres have not been set.  "
                "Call set_concept_centers() before forward()."
            )

        features, stability = self.backbone(x)
        processed, _ = self.kimi(features)
        cls = self.backbone.selective_aggregate(processed, stability)

        route_info = self.router.route(cls, self._concept_centers, k=self.top_k)
        weights = route_info["weights"]
        expert_indices = route_info["expert_indices"]

        expert_out = self.experts(cls, expert_indices, weights)
        logits = self.head(expert_out)
        return logits


# ---------------------------------------------------------------------------
# Scheduler helper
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
        """Advance one step and update learning rates."""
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
    """Build training transforms."""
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
    """Build validation transforms."""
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


class _SimpleImageFolder(torch.utils.data.Dataset):
    """Minimal ImageFolder implementation."""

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

class FinetuneTrainer:
    """Orchestrates task-specific finetuning.

    Parameters
    ----------
    config_path:
        Path to the finetuning YAML config.
    data_path:
        Root directory of the downstream dataset.
    resume_dir:
        Directory or file path of the specialization checkpoint to resume from.
    output_dir:
        Directory where finetuning checkpoints are written.
    """

    def __init__(
        self,
        config_path: str,
        data_path: str,
        resume_dir: str,
        output_dir: str,
    ) -> None:
        self.config = OmegaConf.load(config_path)
        self.data_path = data_path
        self.resume_dir = resume_dir
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Distributed setup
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

    def _build_model(self, concept_centers: torch.Tensor | None = None) -> FinetuneModel:
        """Construct the finetuning model from config."""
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

        # Detect number of concepts from concept_centers if available
        num_concepts = self.config.get("num_concepts", 128)
        if concept_centers is not None:
            num_concepts = concept_centers.size(0)

        model = FinetuneModel(
            lastvit_cfg=lastvit_cfg,
            kimi_cfg=kimi_cfg,
            num_concepts=num_concepts,
            top_k=top_k,
            num_classes=num_classes,
            expert_type=expert_type,
            expert_kwargs={"depth": expert_depth, "width": expert_width},
        )
        if concept_centers is not None:
            model.set_concept_centers(concept_centers)
        return model

    def _load_resume_checkpoint(self, model: FinetuneModel) -> dict[str, Any]:
        """Load a specialization or previous finetune checkpoint.

        Returns the checkpoint dict so that caller can extract extras such
        as concept centres.
        """
        path = self.resume_dir
        if Path(path).is_dir():
            # Scan for latest checkpoint
            import glob
            pattern = os.path.join(path, "checkpoint_epoch_*.pth")
            checkpoints = glob.glob(pattern)
            if not checkpoints:
                raise FileNotFoundError(f"No checkpoints found in {path}")

            def _epoch_key(p: str) -> int:
                import re
                m = re.search(r"checkpoint_epoch_(\d+)\.pth", os.path.basename(p))
                return int(m.group(1)) if m else -1

            path = max(checkpoints, key=_epoch_key)

        checkpoint = load_checkpoint(path, map_location="cpu")
        model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        return checkpoint

    def _build_optimizer(self, model: nn.Module) -> StreamingMuon:
        """Create optimizer with differential LR (low for backbone, high for head)."""
        base_lr = float(self.config.get("lr", 1e-4))
        wd = float(self.config.get("weight_decay", 0.01))

        # Separate parameter groups for backbone vs head vs router/experts
        backbone_params = []
        head_params = []
        router_expert_params = []

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if "head" in name:
                head_params.append(param)
            elif "router" in name or "experts" in name:
                router_expert_params.append(param)
            else:
                backbone_params.append(param)

        param_groups: list[dict[str, Any]] = []
        if backbone_params:
            param_groups.append(
                {
                    "params": backbone_params,
                    "lr": base_lr * 0.1,  # low LR for frozen-ish backbone
                    "momentum": 0.9,
                    "nesterov": False,
                    "weight_decay": wd,
                    "clip_logits": None,
                    "is_muon": True,
                }
            )
        if head_params:
            param_groups.append(
                {
                    "params": head_params,
                    "lr": base_lr,  # full LR for new head
                    "momentum": 0.9,
                    "nesterov": False,
                    "weight_decay": wd,
                    "clip_logits": None,
                    "is_muon": True,
                }
            )
        if router_expert_params:
            param_groups.append(
                {
                    "params": router_expert_params,
                    "lr": base_lr * 0.5,  # medium LR for router/experts
                    "momentum": 0.9,
                    "nesterov": False,
                    "weight_decay": wd,
                    "clip_logits": None,
                    "is_muon": True,
                }
            )

        return StreamingMuon(param_groups)

    def _build_scheduler(self, optimizer: torch.optim.Optimizer) -> WarmupCosineScheduler:
        """Create step-based warmup + cosine scheduler."""
        epochs = int(self.config.get("epochs", 30))
        batch_size = int(self.config.get("batch_size", 128))
        try:
            dataset = _SimpleImageFolder(self.data_path)
            world_size = max(1, int(os.environ.get("WORLD_SIZE", 1)))
            steps_per_epoch = max(1, len(dataset) // (batch_size * world_size))
        except Exception:
            steps_per_epoch = 500
        total_steps = steps_per_epoch * epochs
        warmup_steps = steps_per_epoch * int(self.config.get("warmup_epochs", 2))
        base_lr = float(self.config.get("lr", 1e-4))
        return WarmupCosineScheduler(
            optimizer=optimizer,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
            base_lr=base_lr,
            min_lr=0.0,
        )

    def _build_dataloaders(self) -> tuple[DataLoader, DataLoader]:
        """Create training and validation data loaders."""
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

        train_sampler = None
        if self.distributed:
            train_sampler = DistributedSampler(
                train_dataset, shuffle=True, seed=self.config.get("seed", 42)
            )

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=(train_sampler is None),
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
        """Execute the full finetuning loop."""
        if self.local_rank == 0:
            logger.info("Starting finetuning stage")

        # Load resume checkpoint to extract concept centres
        checkpoint = None
        concept_centers: torch.Tensor | None = None
        if self.resume_dir is not None:
            # Load checkpoint first to get concept centres
            path = self.resume_dir
            if Path(path).is_dir():
                import glob
                import re

                pattern = os.path.join(path, "checkpoint_epoch_*.pth")
                checkpoints = glob.glob(pattern)
                if checkpoints:

                    def _epoch_key(p: str) -> int:
                        m = re.search(r"checkpoint_epoch_(\d+)\.pth", os.path.basename(p))
                        return int(m.group(1)) if m else -1

                    path = max(checkpoints, key=_epoch_key)

            if Path(path).exists():
                checkpoint = load_checkpoint(path, map_location="cpu")
                concept_centers = checkpoint.get("concept_centers", None)

        model = self._build_model(concept_centers=concept_centers)
        model.to(self.device)

        # Apply freeze strategy from config
        freeze_backbone = self.config.get("freeze_backbone", True)
        if freeze_backbone:
            for name, param in model.named_parameters():
                if "head" not in name:
                    param.requires_grad = False
            # Unfreeze router and experts for adaptation
            for name, param in model.named_parameters():
                if "router" in name or "experts" in name:
                    param.requires_grad = True
            # Always unfreeze head
            for name, param in model.named_parameters():
                if "head" in name:
                    param.requires_grad = True

        # If we have a checkpoint, restore weights
        if checkpoint is not None:
            missing, unexpected = model.load_state_dict(
                checkpoint["model_state_dict"], strict=False
            )
            if missing and self.local_rank == 0:
                logger.warning("Missing keys on resume: %s", missing)
            if unexpected and self.local_rank == 0:
                logger.warning("Unexpected keys on resume: %s", unexpected)

        optimizer = self._build_optimizer(model)
        scheduler = self._build_scheduler(optimizer)

        engine = TrainingEngine(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            config=self.config,
            device=self.device,
            distributed=self.distributed,
        )

        # Resume training state (optimizer, scheduler)
        if checkpoint is not None:
            if "optimizer_state_dict" in checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            if "scheduler_state_dict" in checkpoint and checkpoint["scheduler_state_dict"] is not None:
                scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            self.start_epoch = checkpoint.get("epoch", 0)

        train_loader, val_loader = self._build_dataloaders()

        epochs = int(self.config.get("epochs", 30))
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
                extras = {
                    "concept_centers": model._concept_centers.cpu()
                    if model._concept_centers is not None
                    else None,
                    "num_concepts": model.num_concepts,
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
            logger.info("Finetuning complete.  Best accuracy: %.4f", best_acc)


# ---------------------------------------------------------------------------
# CLI entry
# ---------------------------------------------------------------------------

@click.command()
@click.option("--config", required=True, type=click.Path(exists=True), help="Path to finetune config YAML.")
@click.option("--data", required=True, type=click.Path(exists=True), help="Path to dataset root.")
@click.option("--resume", required=True, type=click.Path(exists=True), help="Checkpoint directory or file to resume from.")
@click.option("--output", default="checkpoints/finetune", type=click.Path(), help="Output checkpoint directory.")
def main(
    config: str,
    data: str,
    resume: str,
    output: str,
) -> None:
    """Stage 4: Task-specific finetuning."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )
    trainer = FinetuneTrainer(
        config_path=config,
        data_path=data,
        resume_dir=resume,
        output_dir=output,
    )
    trainer.run()


if __name__ == "__main__":
    main()
