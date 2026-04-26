from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any

import torch
import torch.nn as nn


class BaseModule(nn.Module, ABC):
    """Abstract base class for all ConceptViT modules.

    Provides common interfaces for FLOP counting, parameter counting,
    and custom parameter reset. All model components in ConceptViT must
    inherit from ``BaseModule``.
    """

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor.

        Returns:
            Output tensor.
        """
        ...

    def get_flops(self, input_shape: tuple[int, ...]) -> int:
        """Estimate the number of floating-point operations for a given input shape.

        The default implementation returns ``0``; subclasses that care about
        FLOP counting should override this method with a meaningful
        analytical estimate.

        Args:
            input_shape: Tuple describing the expected input dimensions.

        Returns:
            Estimated FLOP count as an integer.
        """
        return 0

    def get_params(self) -> int:
        """Return the number of trainable parameters in this module.

        Returns:
            Number of trainable parameters.
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def reset_parameters(self) -> None:
        """Custom parameter initialisation.

        The default implementation applies ``trunc_normal_`` with a standard
        deviation of ``0.02`` to every ``nn.Linear`` weight tensor and
        zero-initialises biases. Subclasses may override for specialised
        schemes.
        """
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
