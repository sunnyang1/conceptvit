"""Test fixtures and shared configuration for ConceptViT."""

from __future__ import annotations

import pytest
import torch
from omegaconf import OmegaConf


@pytest.fixture(scope="session")
def device() -> torch.device:
    """Return the preferred compute device for tests.

    Returns
    -------
    torch.device
        ``torch.device("cuda")`` when a CUDA GPU is available,
        otherwise ``torch.device("cpu")``.
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="session")
def dummy_image() -> torch.Tensor:
    """Return a standard dummy image batch for forward tests.

    Returns
    -------
    torch.Tensor
        Random normal tensor of shape ``[2, 3, 224, 224]``.
    """
    return torch.randn(2, 3, 224, 224)


@pytest.fixture(scope="session")
def model_config() -> dict:
    """Return the base LaSt-ViT model configuration as an OmegaConf dict.

    The configuration is loaded from ``configs/model/lastvit_base.yaml``.

    Returns
    -------
    dict
        OmegaConf dictionary with model hyperparameters.
    """
    import os

    cfg_path = "configs/model/lastvit_base.yaml"
    if not os.path.isfile(cfg_path):
        pkg_root = os.path.dirname(os.path.abspath(__file__))
        cfg_path = os.path.join(pkg_root, "..", "configs", "model", "lastvit_base.yaml")
        cfg_path = os.path.normpath(cfg_path)
    cfg = OmegaConf.load(cfg_path)
    return cfg
