"""Cython implementation of the Leaky ReLU activation function."""

import logging
from typing import TYPE_CHECKING

from pydtnn.backends.cython.activations.abstract.activation import ActivationCython
from pydtnn.backends.cython.utils.relu_cython import leaky_relu_cython
from pydtnn.backends.numpy.activations.leaky_relu import LeakyReluNumpy
from pydtnn.libs import numpy as np

__all__ = ("LeakyReluCython",)

logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    import numpy as np  # noqa: TC004 (override typing)


class LeakyReluCython(LeakyReluNumpy, ActivationCython):
    """Leaky ReLU activation layer using Cython acceleration."""

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Performs the forward pass of the Leaky ReLU activation.

        Args:
            x: Input tensor.

        Returns:
            The activated tensor.

        """
        self.y = self._y[: x.shape[0], :]
        self.mask = self._mask[: x.shape[0], :]

        leaky_relu_cython(
            x.reshape(-1, copy=False),
            self.y.reshape(-1, copy=False),
            self.mask.reshape(-1, copy=False),
            self.negative_slope,
        )
        return np.asarray(self.y, dtype=self.model.dtype, order="C")
