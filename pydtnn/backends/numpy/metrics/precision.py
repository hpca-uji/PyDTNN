"""Numpy backend implementation for the Precision metric."""

import logging
import math
from typing import TYPE_CHECKING

from pydtnn.backends.numpy.metrics.abstract.metric import MetricNumpy
from pydtnn.backends.numpy.metrics.binary_confusion_matrix import BinaryConfusionMatrixNumpy
from pydtnn.libs import numpy as np
from pydtnn.metrics.precision import Precision

__all__ = ("PrecisionNumpy",)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import numpy as np  # noqa: TC004 (override typing)

# from pydtnn.backends.numpy.utils.div_arrays_set_if_zero import div_arrays_set_if_zero


class PrecisionNumpy(Precision[np.ndarray], MetricNumpy):
    """Numpy implementation of the Precision metric for binary classification."""

    conf_matrix_metric: BinaryConfusionMatrixNumpy

    def _model_init(self) -> None:
        """Initializes model-specific memory requirements for precision calculation."""
        super()._model_init()
        self.temp_var_shape = (self.shape[1],)
        self.tmp_memory_used += int(2 * math.prod(self.temp_var_shape)) * np.float32().itemsize
        self.tmp_memory_used += int(1 * math.prod(self.temp_var_shape)) * np.bool_().itemsize
        self.memory_used += self.tmp_memory_used

    def _post_init(self) -> None:
        """Allocates memory buffers for true positives, false positives, and zero-check masks."""
        super()._post_init()
        with self.model.memory:
            self.true_positives = self.model.memory.ndarray(
                self.temp_var_shape, dtype=np.dtype(np.float32)
            )
            self.false_positives = self.model.memory.ndarray(
                self.temp_var_shape, dtype=np.dtype(np.float32)
            )
            self.are_zeros = self.model.memory.ndarray(
                self.temp_var_shape, dtype=np.dtype(np.bool_)
            )

    def compute(self, y_pred: np.ndarray, y_targ: np.ndarray) -> float:
        """
        Computes the precision score based on the confusion matrix statistics.

        Args:
            y_pred: Predicted labels.
            y_targ: Target ground truth labels.

        Returns:
            The average precision score.

        """
        true_positives = self.true_positives
        false_positives = self.false_positives
        are_zeros = self.are_zeros
        # This two variables are not necessary, are to make the code more understandable.
        positives = false_positives
        precision = false_positives

        np.copyto(true_positives, self.conf_matrix_metric.get_true_positives())
        np.copyto(false_positives, self.conf_matrix_metric.get_false_positives())
        # true_positives / (true_positives + false_positives)

        np.add(true_positives, false_positives, out=positives)
        # precision = (precision / divider if divider[i] != 0 else default_value)
        # div_arrays_set_if_zero(precision,  f_positives, default_value=0)
        np.not_equal(positives, 0, out=are_zeros)
        np.divide(true_positives, positives, out=precision, where=(are_zeros))
        return np.average(precision).item()
