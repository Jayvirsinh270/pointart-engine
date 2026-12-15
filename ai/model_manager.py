"""Lazy availability checks and loading for optional ML runtimes."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelAvailability:
    """Status of optional ML dependencies in the current environment."""

    torch_installed: bool
    torchvision_installed: bool
    onnxruntime_installed: bool

    @property
    def can_run_torch_segmentation(self) -> bool:
        """Return True when both torch and torchvision are importable."""
        return self.torch_installed and self.torchvision_installed


def check_torch_availability() -> ModelAvailability:
    """Check whether optional ML packages are installed without importing them."""
    return ModelAvailability(
        torch_installed=importlib.util.find_spec("torch") is not None,
        torchvision_installed=importlib.util.find_spec("torchvision") is not None,
        onnxruntime_installed=importlib.util.find_spec("onnxruntime") is not None,
    )
