"""Numpy backend implementation of the Log activation function."""

import logging
from typing import TYPE_CHECKING

from pydtnn.activations.log_sigmoid import LogSigmoid
from pydtnn.backends.numpy.activations.abstract.activation import ActivationNumpy
from pydtnn.libs import numpy as np
from pydtnn.utils.constants import ArrayShape

__all__ = ("LogSigmoidNumpy",)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import numpy as np  # noqa: TC004 (override typing)


class LogSigmoidNumpy(LogSigmoid[np.ndarray], ActivationNumpy):
    """Numpy-based Log Sigmoid activation layer."""

    def _model_init(self, prev_shape: ArrayShape, x: np.ndarray) -> None:
        """Initialize layer buffers and memory tracking."""
        super()._model_init(prev_shape, x)
        # NOTE: These attributes only store data, their value before the operation
        # doesn't matter; they're initalized due avoid warnings in
        # "LayerAndActivationBase.export".
        self._y = np.zeros(shape=(self.model.batch_size, *self.shape), dtype=self.model.dtype)
        self.memory_used += self._y.nbytes

        if not self.model.evaluate_only:
            self.dx = np.zeros(shape=(self.model.batch_size, *self.shape), dtype=self.model.dtype)
            self.memory_used += self.dx.nbytes

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Compute the forward pass of the Log activation."""
        # def forward(self, x: np.ndarray) -> np.ndarray:
        self.y = self._y[: x.shape[0], :]
        # y = np.log(1 / (1 + np.exp(-x)))
        np.multiply(x, -1, out=x, dtype=self.model.dtype)
        np.exp(x, out=x, dtype=self.model.dtype)
        np.add(x, 1, out=x, dtype=self.model.dtype)
        # NOTE: Log propierties: "log(a / b) = log(a) - log(b)", and "log(1) = 0"
        np.log(x, out=self.y, dtype=self.model.dtype)
        np.multiply(self.y, -1, out=self.y, dtype=self.model.dtype)
        self.y = np.asarray(self.y, dtype=self.model.dtype, order="C")
        return self.y

    def backward(self, dy: np.ndarray) -> np.ndarray:
        """Compute the backward pass of the Log activation."""
        # return 1 / (np.exp(dy) + 1)
        # np.exp(dy, out=dy)
        # np.add(dy, 1, out=dy)
        # np.reciprocal(dy, out=dy)
        # return np.asarray(dy, dtype=self.model.dtype, order="C")

        # More or less torch's method:
        # https://github.com/pytorch/pytorch/blob/release/2.14/aten/src/ATen/native/cpu/Activation.cpp#L33
        # dx.fill(0)
        # in_negative = (self.y < 0).all()
        # max_deriv = 1 if in_negative else 0
        # sign = 1 if in_negative else -1
        # z = np.exp(-np.abs(self.y))
        # dx = dy * (max_deriv - sign * (z / (1 + z)))

        # dx = (dy / (np.exp(self.y) + 1.0))
        np.exp(self.y, out=self.y)
        np.add(self.y, 1, out=self.y)
        np.divide(dy, self.y, out=dy)
        return np.asarray(dy, dtype=self.model.dtype, order="C")
