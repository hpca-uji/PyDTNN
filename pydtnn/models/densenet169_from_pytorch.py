"""Get a Resnet50 from PyTorch converted to PyDTNN."""

from pydtnn.models.densenet169_coverter_pytorch import (
    densenet169_coverter_pytorch as densenet169_from_pytorch,
)

__all__ = ("densenet169_from_pytorch",)
