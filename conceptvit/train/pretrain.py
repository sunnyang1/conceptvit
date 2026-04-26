"""Stage 1 – General pretraining of LaSt-ViT + Kimi Linear backbone.

Builds a combined model, trains it on a classification dataset using the
:class:`~conceptvit.train.engine.TrainingEngine`, and saves checkpoints.

CLI entry (registered in ``cli.py``):

.. code-block:: bash

    conceptvit train pretrain --config configs/train/pretrain.yaml \
                            --data /path/to/imagenet \
                            --output checkpoints/pretrain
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
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from conceptvit.models.kimi_linear import KimiLinearAttention
from conceptvit.models.lastvit import LaStViT
from conceptvit.optim.streaming_muon import StreamingMuon
from conceptvit.train.engine import TrainingEngine
from conceptvit.utils.checkpoint import load_checkpoint, resume_training

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pretrain model wrapper
# ---------------------------------------------------------------------------

class PretrainModel(nn.Module):
    """LaSt-ViT + Kimi Linear Attention + classification head.

    The forward pass extracts patch features via LaSt-ViT, processes them
    with Kimi Linear Attention, performs stability-aware selective aggregation
    to obtain a CLS-style vector, and classifies.

    Parameters
    ----------
    lastvit_cfg:
        Keyword arguments forwarded to :class:`~conceptvit.models.lastvit.LaStViT`.
    kimi_cfg:
        Keyword arguments forwarded to
        :class:`~conceptvit.models.kimi_linear.KimiLinearAttention`.
    num_classes:
        Number of output classes for the linear head.
    """

    def __init__(
        self,
        lastvit_cfg: dict[str, Any],
        kimi_cfg: dict[str, Any],
        num_classes: int,
    ) -> None:
        super().__init__()
        self.backbone = LaStViT(**lastvit_cfg)
        self.kimi = KimiLinearAttention(**kimi_cfg)
        self.head = nn.Linear(kimi_cfg["dim"], num_classes)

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
        features, stability = self.backbone(x)
        processed, _ = self.kimi(features)
        cls = self.backbone.selective_aggregate(processed, stability)
        return self.head(cls)


# ---------------------------------------------------------------------------
# Scheduler helper
# ---------------------------------------------------------------------------

class WarmupCosineScheduler:
    """Linear warmup followed by cosine annealing.

    Parameters
    ----------
    optimizer:
        The optimiser whose learning rate is adjusted.
    warmup_steps:
        Number of steps (not epochs) for linear warmup.
    total_steps:
        Total number of training steps.
    base_lr:
        Peak learning rate after warmup.
    min_lr:
        Minimum learning rate at the end of cosine annealing.
        Defaults to ``0.0``.
    """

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
        """Advance one step and update all param-group learning rates."""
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
        """Return serialisable state."""
        return {
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps,
            "base_lr": self.base_lr,
            "min_lr": self.min_lr,
            "current_step": self.current_step,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore state from a checkpoint."""
        self.warmup_steps = state["warmup_steps"]
        self.total_steps = state["total_steps"]
        self.base_lr = state["base_lr"]
        self.min_lr = state["min_lr"]
        self.current_step = state["current_step"]


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------

class _SimpleImageFolder(Dataset):
    """Minimal ImageFolder-compatible dataset without torchvision."""

    def __init__(
        self,
        root: str,
        transform: Any | None = None,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        self.transform = transform
        self.classes: list[str] = sorted(
            [
                d.name
                for d in self.root.iterdir()
                if d.is_dir()
            ]
        )
        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}
        self.samples: list[tuple[str, int]] = []
        for cls in self.classes:
            cls_dir = self.root / cls
            for path in cls_dir.iterdir():
                if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}:
                    self.samples.append((str(path), self.class_to_idx[cls]))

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
        # Fallback – minimal transform that at least resizes and normalises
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


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class PretrainTrainer:
    """Orchestrates the general pretraining stage.

    Parameters
    ----------
    config_path:
        Path to the pretraining YAML config (OmegaConf).
    data_path:
        Root directory of the training dataset.
    output_dir:
        Directory where checkpoints are written.
    resume_dir:
        Optional checkpoint directory to resume from.  If ``None`` and
        ``config.resume`` is ``True``, *output_dir* is scanned.
    """

    def __init__(
        self,
        config_path: str,
        data_path: str,
        output_dir: str,
        resume_dir: str | None = None,
    ) -> None:
        self.config = OmegaConf.load(config_path)
        self.data_path = data_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.resume_dir = resume_dir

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

        # Reproducibility
        torch.manual_seed(self.config.get("seed", 42))

        self.model: PretrainModel | nn.parallel.DistributedDataParallel
        self.engine: TrainingEngine
        self.start_epoch = 0

    def _build_model(self) -> PretrainModel:
        """Construct LaSt-ViT + Kimi Linear + head from config."""
        # Merge model configs if they are referenced in the train config
        lastvit_cfg = dict(self.config.get("model", {}).get("lastvit", {}))
        kimi_cfg = dict(self.config.get("model", {}).get("kimi_linear", {}))

        # Fallback defaults from the architecture specification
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

        # Ensure keyword compatibility
        if "embed_dim" in lastvit_cfg and "embed_dim" not in {
            "img_size",
            "patch_size",
            "in_chans",
            "embed_dim",
            "depth",
            "num_heads",
            "mlp_ratio",
            "drop_rate",
        }:
            pass  # LaStViT accepts embed_dim

        # Map kimi config fields to constructor names
        if "embed_dim" in kimi_cfg and "dim" not in kimi_cfg:
            kimi_cfg["dim"] = kimi_cfg.pop("embed_dim")
        if "num_layers" in kimi_cfg and "depth" not in kimi_cfg:
            kimi_cfg["depth"] = kimi_cfg.pop("num_layers")

        num_classes = int(lastvit_cfg.get("num_classes", 1000))

        model = PretrainModel(lastvit_cfg, kimi_cfg, num_classes)
        return model

    def _build_optimizer(self, model: nn.Module) -> StreamingMuon:
        """Create the StreamingMuon optimiser."""
        lr = float(self.config.get("lr", 1e-3))
        wd = float(self.config.get("weight_decay", 0.05))
        return StreamingMuon(
            model.parameters(),
            lr=lr,
            momentum=0.9,
            nesterov=False,
            weight_decay=wd,
            clip_logits=None,
        )

    def _build_scheduler(self, optimizer: torch.optim.Optimizer) -> WarmupCosineScheduler:
        """Create a step-based warmup + cosine scheduler."""
        epochs = int(self.config.get("epochs", 100))
        batch_size = int(self.config.get("batch_size", 256))
        num_workers = int(self.config.get("num_workers", 8))
        # Estimate number of steps per epoch from dataset size
        try:
            dataset = _SimpleImageFolder(self.data_path)
            steps_per_epoch = max(1, len(dataset) // (batch_size * max(1, int(os.environ.get("WORLD_SIZE", 1)))))
        except Exception:
            steps_per_epoch = 1000  # rough fallback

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
        """Create training and validation data loaders."""
        batch_size = int(self.config.get("batch_size", 256))
        num_workers = int(self.config.get("num_workers", 8))
        pin_memory = bool(self.config.get("pin_memory", True))
        img_size = int(
            self.config.get("model", {}).get("lastvit", {}).get("img_size", 224)
        )

        train_transform = _build_transforms(img_size)
        val_transform = _build_val_transforms(img_size)

        train_dataset = _SimpleImageFolder(self.data_path, transform=train_transform)
        # Use a sub-folder "val" if it exists, otherwise fall back to train split
        val_path = Path(self.data_path) / "val"
        if val_path.exists():
            val_dataset = _SimpleImageFolder(str(val_path), transform=val_transform)
        else:
            # No dedicated val folder – reuse train (not ideal, but avoids hard crash)
            val_dataset = train_dataset

        train_sampler = None
        if self.distributed:
            train_sampler = DistributedSampler(
                train_dataset,
                shuffle=True,
                seed=self.config.get("seed", 42),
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
        """Execute the full pretraining loop."""
        if self.local_rank == 0:
            logger.info("Starting pretraining stage")

        # Model
        model = self._build_model()
        model.to(self.device)

        # Optimizer & scheduler
        optimizer = self._build_optimizer(model)
        scheduler = self._build_scheduler(optimizer)

        # Engine
        self.engine = TrainingEngine(
            model=model,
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
                epoch = resume_training(
                    resume_path,
                    self.engine._unwrap_model(),
                    optimizer,
                    scheduler,
                )
                self.start_epoch = epoch
            elif Path(resume_path).is_file():
                self.start_epoch = self.engine.resume(resume_path)

        # Data
        train_loader, val_loader = self._build_dataloaders()

        epochs = int(self.config.get("epochs", 100))
        save_interval = int(self.config.get("save_interval", 10))
        eval_interval = int(self.config.get("eval_interval", 1))
        best_acc = 0.0

        for epoch in range(self.start_epoch, epochs):
            if self.distributed and hasattr(train_loader.sampler, "set_epoch"):
                train_loader.sampler.set_epoch(epoch)

            train_metrics = self.engine.train_one_epoch(train_loader, epoch)
            if self.local_rank == 0:
                logger.info(
                    "Epoch %d train  loss=%.4f  acc=%.4f",
                    epoch,
                    train_metrics["loss"],
                    train_metrics["accuracy"],
                )

            # Validation
            if epoch % eval_interval == 0 or epoch == epochs - 1:
                val_metrics = self.engine.validate(val_loader)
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

            # Checkpoint
            if epoch % save_interval == 0 or epoch == epochs - 1 or is_best:
                ckpt_path = self.output_dir / f"checkpoint_epoch_{epoch:03d}.pth"
                self.engine.save_checkpoint(
                    epoch=epoch,
                    path=str(ckpt_path),
                    extras={
                        "best_accuracy": best_acc,
                        "val_metrics": val_metrics,
                    },
                )
                if is_best and self.local_rank == 0:
                    best_path = self.output_dir / "best.pth"
                    self.engine.save_checkpoint(
                        epoch=epoch,
                        path=str(best_path),
                        extras={
                            "best_accuracy": best_acc,
                            "val_metrics": val_metrics,
                        },
                    )

            # Scheduler step (per-epoch for standard schedulers)
            # Note: WarmupCosineScheduler is step-based and already stepped
            # inside train_one_epoch via the engine.  If we switch to a
            # per-epoch scheduler we would call scheduler.step() here.

        if self.distributed:
            dist.destroy_process_group()

        if self.local_rank == 0:
            logger.info("Pretraining complete.  Best accuracy: %.4f", best_acc)


# ---------------------------------------------------------------------------
# CLI entry
# ---------------------------------------------------------------------------

@click.command()
@click.option("--config", required=True, type=click.Path(exists=True), help="Path to pretrain config YAML.")
@click.option("--data", required=True, type=click.Path(exists=True), help="Path to dataset root.")
@click.option("--output", default="checkpoints/pretrain", type=click.Path(), help="Output checkpoint directory.")
@click.option("--resume", default=None, type=click.Path(), help="Checkpoint directory or file to resume from.")
def main(config: str, data: str, output: str, resume: str | None) -> None:
    """Stage 1: General pretraining."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )
    trainer = PretrainTrainer(
        config_path=config,
        data_path=data,
        output_dir=output,
        resume_dir=resume,
    )
    trainer.run()


if __name__ == "__main__":
    main()
