"""Cython-accelerated ReLU6 activation implementation."""

import logging
from typing import TYPE_CHECKING

from pydtnn.backends.cython.activations.abstract.activation import ActivationCython
from pydtnn.backends.cython.utils.relu_cython import capped_relu_cython
from pydtnn.backends.numpy.activations.relu6 import Relu6Numpy
from pydtnn.libs import numpy as np

__all__ = ("Relu6Cython",)

logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    import numpy as np  # noqa: TC004 (override typing)


class Relu6Cython(Relu6Numpy, ActivationCython):
    """Cython implementation of the ReLU6 activation function."""

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Perform the forward pass using Cython-optimized capped ReLU.

        Args:
            x: Input array.

        Returns:
            The result of the ReLU6 activation.

        """
        self.y: np.ndarray = self._y[: x.shape[0], :]
        self.mask: np.ndarray = self._mask[: x.shape[0], :]
        capped_relu_cython(
            x.reshape(-1, copy=False),
            self.y.reshape(-1, copy=False),
            self.mask.reshape(-1, copy=False),
            self.cap,
        )
        return np.asarray(self.y, dtype=self.model.dtype, order="C")
