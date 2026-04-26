"""Training engine for ConceptViT.

Provides mixed-precision training, gradient clipping, distributed training
via DDP, checkpoint save / resume, and per-epoch metric tracking.
"""
from __future__ import annotations

import logging
import os
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast
from torch.cuda.amp import GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.data import DataLoader

from conceptvit.utils.checkpoint import load_checkpoint, save_checkpoint

logger = logging.getLogger(__name__)


class TrainingEngine:
    """Orchestrates mixed-precision training with distributed support.

    The engine wraps a model, optimizer, and optional scheduler.  It
    provides ``train_one_epoch`` and ``validate`` methods that handle
    ``torch.cuda.amp`` autocasting, ``GradScaler`` gradient scaling,
    gradient clipping, and distributed all-reduce of metrics.

    Parameters
    ----------
    model:
        The neural network to train.
    optimizer:
        PyTorch optimiser instance (e.g. :class:`~conceptvit.optim.StreamingMuon`).
    scheduler:
        Learning-rate scheduler or ``None``.
    config:
        Training configuration object (OmegaConf ``DictConfig`` or plain
        ``dict``).  Must expose at least ``grad_clip``, ``mixed_precision``,
        ``log_interval``, and ``label_smoothing``.
    device:
        ``torch.device`` on which training runs.
    distributed:
        If ``True``, the model is wrapped in ``DistributedDataParallel``
        and metric all-reduce is performed.  Requires an externally
        initialised ``torch.distributed`` process group.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        scheduler: _LRScheduler | None,
        config: Any,
        device: torch.device,
        distributed: bool = False,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.device = device
        self.distributed = distributed

        if distributed:
            if not dist.is_available() or not dist.is_initialized():
                raise RuntimeError(
                    "torch.distributed is not initialised.  "
                    "Call dist.init_process_group() before creating the engine."
                )
            self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
            self.world_size = dist.get_world_size()
            self.global_rank = dist.get_rank()
            self.model = DDP(
                model.to(device),
                device_ids=[self.local_rank],
                output_device=self.local_rank,
                find_unused_parameters=False,
            )
        else:
            self.model = model.to(device)
            self.local_rank = 0
            self.world_size = 1
            self.global_rank = 0

        self.use_amp = bool(getattr(config, "mixed_precision", False))
        self.scaler = GradScaler() if self.use_amp else None
        self.grad_clip = float(getattr(config, "grad_clip", 1.0))
        self.log_interval = int(getattr(config, "log_interval", 100))
        self.label_smoothing = float(getattr(config, "label_smoothing", 0.0))

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train_one_epoch(self, dataloader: DataLoader, epoch: int) -> dict[str, float]:
        """Train for one full epoch.

        Parameters
        ----------
        dataloader:
            Training data loader.  Each batch is assumed to be a tuple
            ``(inputs, targets)`` or a dict with keys ``"image"`` and
            ``"label"``.
        epoch:
            Current epoch index (used for logging only).

        Returns
        -------
        dict[str, float]
            Dictionary with keys ``"loss"`` and ``"accuracy"`` (averaged
            across the whole dataset, with distributed all-reduce if
            applicable).
        """
        self.model.train()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for batch_idx, batch in enumerate(dataloader):
            inputs, targets = self._unpack_batch(batch)
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            self.optimizer.zero_grad()

            with autocast(device_type=str(self.device.type), enabled=self.use_amp):
                outputs = self.model(inputs)
                logits, loss = self._extract_logits_and_loss(outputs, targets)

            # Back-propagation with gradient scaling
            if self.use_amp:
                assert self.scaler is not None
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self._get_model_params(), max_norm=self.grad_clip
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self._get_model_params(), max_norm=self.grad_clip
                )
                self.optimizer.step()

            # Metrics
            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            if logits is not None:
                preds = logits.argmax(dim=-1)
                total_correct += (preds == targets).sum().item()
            total_samples += batch_size

            # Logging
            if (
                batch_idx % self.log_interval == 0
                and self.local_rank == 0
            ):
                logger.info(
                    "Epoch %d [%d/%d] loss=%.4f",
                    epoch,
                    batch_idx,
                    len(dataloader),
                    loss.item(),
                )

        # Distributed all-reduce of raw sums
        avg_loss, accuracy = self._reduce_metrics(
            total_loss, total_correct, total_samples
        )

        return {"loss": avg_loss, "accuracy": accuracy}

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def validate(self, dataloader: DataLoader) -> dict[str, float]:
        """Evaluate on a validation set.

        Parameters
        ----------
        dataloader:
            Validation data loader.

        Returns
        -------
        dict[str, float]
            Dictionary with keys ``"loss"`` and ``"accuracy"``.
        """
        self.model.eval()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for batch in dataloader:
            inputs, targets = self._unpack_batch(batch)
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            with autocast(device_type=str(self.device.type), enabled=self.use_amp):
                outputs = self.model(inputs)
                logits, loss = self._extract_logits_and_loss(
                    outputs, targets, compute_loss=True
                )

            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            if logits is not None:
                preds = logits.argmax(dim=-1)
                total_correct += (preds == targets).sum().item()
            total_samples += batch_size

        avg_loss, accuracy = self._reduce_metrics(
            total_loss, total_correct, total_samples
        )

        return {"loss": avg_loss, "accuracy": accuracy}

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def save_checkpoint(
        self,
        epoch: int,
        path: str,
        extras: dict[str, Any] | None = None,
    ) -> None:
        """Save a training checkpoint atomically.

        The saved dictionary contains ``epoch``, ``model_state_dict``,
        ``optimizer_state_dict``, ``scheduler_state_dict``, and any
        additional state provided in *extras* (e.g. concept centres,
        Engram buffers, expert-pool state).

        Parameters
        ----------
        epoch:
            Current epoch number to record in the checkpoint.
        path:
            Destination file path (``.pth`` or ``.pt``).
        extras:
            Optional dictionary merged into the checkpoint state.
        """
        model = self._unwrap_model()
        state: dict[str, Any] = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": (
                self.scheduler.state_dict()
                if self.scheduler is not None
                else None
            ),
        }
        if extras is not None:
            state.update(extras)
        save_checkpoint(state, path)

    def resume(self, checkpoint_path: str) -> int:
        """Resume training from a checkpoint file.

        Restores model, optimizer, and scheduler states.  The caller is
        responsible for setting the starting epoch to ``returned_epoch + 1``.

        Parameters
        ----------
        checkpoint_path:
            Path to the checkpoint file.

        Returns
        -------
        int
            The epoch stored in the checkpoint (``0`` if the key is missing).
        """
        checkpoint = load_checkpoint(checkpoint_path, map_location=str(self.device))
        model = self._unwrap_model()
        model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        sched_state = checkpoint.get("scheduler_state_dict", None)
        if sched_state is not None and self.scheduler is not None:
            self.scheduler.load_state_dict(sched_state)

        epoch = checkpoint.get("epoch", 0)
        if self.local_rank == 0:
            logger.info("Resumed from checkpoint %s (epoch %d)", checkpoint_path, epoch)
        return epoch

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _unpack_batch(
        self, batch: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalise a batch into ``(inputs, targets)`` tensors."""
        if isinstance(batch, (list, tuple)) and len(batch) >= 2:
            return batch[0], batch[1]
        if isinstance(batch, dict):
            return batch["image"], batch["label"]
        raise TypeError(f"Unsupported batch type: {type(batch)}")

    def _extract_logits_and_loss(
        self,
        outputs: torch.Tensor | dict[str, torch.Tensor],
        targets: torch.Tensor,
        compute_loss: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Extract logits and compute cross-entropy loss from model outputs.

        If *outputs* is a dict, keys ``"loss"`` and ``"logits"`` are
        expected.  If *outputs* is a plain tensor it is treated as logits
        and the loss is computed with label smoothing.
        """
        if isinstance(outputs, dict):
            loss = outputs["loss"]
            logits = outputs.get("logits", None)
            return logits, loss

        logits = outputs
        if compute_loss:
            loss = F.cross_entropy(
                logits,
                targets,
                label_smoothing=self.label_smoothing if self.model.training else 0.0,
            )
        else:
            loss = torch.tensor(0.0, device=logits.device)
        return logits, loss

    def _get_model_params(self) -> Any:
        """Return the underlying ``nn.Module.parameters()`` for grad clipping."""
        model = self._unwrap_model()
        return model.parameters()

    def _unwrap_model(self) -> nn.Module:
        """Return the raw model, unwrapping DDP if necessary."""
        if isinstance(self.model, DDP):
            return self.model.module
        return self.model

    def _reduce_metrics(
        self, total_loss: float, total_correct: int, total_samples: int
    ) -> tuple[float, float]:
        """All-reduce metric sums in distributed mode and return averages.

        Returns
        -------
        tuple[float, float]
            ``(avg_loss, accuracy)``.
        """
        if self.distributed:
            metrics = torch.tensor(
                [total_loss, float(total_correct), float(total_samples)],
                device=self.device,
                dtype=torch.float64,
            )
            dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
            total_loss_all = metrics[0].item()
            total_correct_all = int(metrics[1].item())
            total_samples_all = int(metrics[2].item())
            avg_loss = (
                total_loss_all / total_samples_all if total_samples_all > 0 else 0.0
            )
            accuracy = (
                total_correct_all / total_samples_all if total_samples_all > 0 else 0.0
            )
        else:
            avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
            accuracy = total_correct / total_samples if total_samples > 0 else 0.0

        return avg_loss, accuracy
