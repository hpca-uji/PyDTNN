"""Numpy-based optimizer implementation for the PyDTNN framework."""

import logging
from typing import TYPE_CHECKING

from pydtnn.backends.numpy.abstract.base import BaseNumpy
from pydtnn.libs import numpy as np
from pydtnn.optimizers.abstract.optimizer import Optimizer

__all__ = ("OptimizerNumpy",)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import numpy as np  # noqa: TC004 (override typing)


class OptimizerNumpy(Optimizer[np.ndarray], BaseNumpy):
    """Extends an Optimizer class with the attributes and methods required by CPU Optimizers."""

    def are_all_zeros(self, ndarray: np.ndarray) -> bool:
        """
        Checks if all elements in the provided numpy array are zero.

        Args:
            ndarray: The numpy array to check.

        Returns:
            True if all elements are zero, False otherwise.

        """
        return not ndarray.any()
