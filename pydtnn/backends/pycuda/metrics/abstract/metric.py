"""PyCUDA implementation of metric calculations for the PyDTNN framework."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pycuda.driver import Function

from pydtnn.backends.pycuda.abstract.base import BasePycuda
from pydtnn.metrics.abstract.metric import Metric
from pydtnn.utils.constants import DTYPE2CTYPE
from pydtnn.utils.tensor_array import TensorArray

__all__ = ("MetricPycuda",)

logger = logging.getLogger(__name__)


class MetricPycuda(Metric[TensorArray], BasePycuda):
    """Extends a Metric class with the attributes and methods required by GPU Metrics."""

    def __init__(self, eps: float = 1e-8) -> None:
        """
        Initializes the PyCUDA metric with a small epsilon value for numerical stability.

        Args:
            eps (float): Small value to prevent division by zero.

        """
        super().__init__(eps)
        # NOTE: The following attributes will be initializated later.
        self.grid = None
        self.block = None

    def _model_init(self) -> None:
        """Initializes the CUDA grid and block dimensions from the associated model."""
        super()._model_init()
        self.grid = self.model.backend.cuda_grid
        self.block = self.model.backend.cuda_block

    def _kernel_init(self) -> Function:
        """
        Initializes the CUDA kernel by setting type definitions and retrieving the function.

        Returns:
            Function: The compiled PyCUDA kernel function.

        """
        self.defines_replaces = {'"TYPE"': DTYPE2CTYPE[self.dtype]}
        self.kernel = self._get_kernel()
