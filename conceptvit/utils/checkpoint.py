"""Safe checkpoint save / load / resume utilities for ConceptViT.

All operations use atomic writes (temporary file + rename) to avoid
partial checkpoint corruption on unexpected process termination.
"""

from __future__ import annotations

import glob
import json
import logging
import os
import re
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler

logger = logging.getLogger(__name__)


def _atomic_write(data: dict[str, Any], path: str) -> None:
    """Serialize *data* to *path* atomically via a temporary file.

    The destination directory is created if it does not exist.
    """
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    temp_path = f"{path}.tmp.{os.getpid()}"
    torch.save(data, temp_path)
    os.replace(temp_path, path)


def save_checkpoint(
    state: dict[str, Any],
    path: str,
    is_best: bool = False,
) -> None:
    """Save a training checkpoint atomically.

    Parameters
    ----------
    state:
        Dictionary typically containing ``epoch``, ``model_state_dict``,
        ``optimizer_state_dict``, ``scheduler_state_dict``, and any
        auxiliary training state.
    path:
        Destination file path (``.pth`` or ``.pt``).
    is_best:
        If ``True``, also writes a symlink / copy named
        ``best.pth`` alongside the checkpoint.
    """
    _atomic_write(state, path)
    logger.info("Checkpoint saved to %s", path)

    if is_best:
        best_path = os.path.join(os.path.dirname(path), "best.pth")
        _atomic_write(state, best_path)
        logger.info("Best checkpoint mirrored to %s", best_path)


def load_checkpoint(
    path: str,
    map_location: str = "cpu",
) -> dict[str, Any]:
    """Load a checkpoint from disk.

    Parameters
    ----------
    path:
        File path to the checkpoint.
    map_location:
        Device mapping for ``torch.load``. Default is ``"cpu"``.

    Returns
    -------
    dict[str, Any]
        The deserialized checkpoint dictionary.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint: dict[str, Any] = torch.load(path, map_location=map_location)
    logger.info("Checkpoint loaded from %s (map_location=%s)", path, map_location)
    return checkpoint


def resume_training(
    checkpoint_dir: str,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: _LRScheduler,
) -> int:
    """Resume training from the latest checkpoint in *checkpoint_dir*.

    The function scans *checkpoint_dir* for files matching
    ``checkpoint_epoch_*.pth``, selects the highest epoch number,
    and restores ``model``, ``optimizer``, and ``scheduler`` states.

    Parameters
    ----------
    checkpoint_dir:
        Directory containing epoch-named checkpoints.
    model:
        Model instance whose state will be restored.
    optimizer:
        Optimizer instance whose state will be restored.
    scheduler:
        Learning-rate scheduler instance whose state will be restored.

    Returns
    -------
    int
        The epoch number to resume from (next epoch = returned value + 1).
        Returns ``0`` if no checkpoint is found.
    """
    if not os.path.isdir(checkpoint_dir):
        logger.warning("Checkpoint directory not found: %s", checkpoint_dir)
        return 0

    pattern = os.path.join(checkpoint_dir, "checkpoint_epoch_*.pth")
    checkpoints = glob.glob(pattern)
    if not checkpoints:
        logger.warning("No checkpoints found in %s", checkpoint_dir)
        return 0

    def _epoch_from_path(p: str) -> int:
        match = re.search(r"checkpoint_epoch_(\d+)\.pth", os.path.basename(p))
        return int(match.group(1)) if match else -1

    latest_path = max(checkpoints, key=_epoch_from_path)
    epoch = _epoch_from_path(latest_path)

    checkpoint = load_checkpoint(latest_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if "scheduler_state_dict" in checkpoint and checkpoint["scheduler_state_dict"] is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    logger.info("Training resumed from epoch %d (%s)", epoch, latest_path)
    return epoch
