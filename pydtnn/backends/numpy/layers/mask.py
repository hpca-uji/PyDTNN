"""Input layer module for PyDTNN."""

import logging
from typing import TYPE_CHECKING, Any

from pydtnn.backends.numpy.abstract.layerable import LayerableNumpy
from pydtnn.libs import numpy as np
from pydtnn.utils.constants import ArrayShape

__all__ = ("MaskLayerNumpy",)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import numpy as np  # noqa: TC004 (override typing)


class MaskLayerNumpy(LayerableNumpy):
    """Layer that sets or unsets value in function of another data."""

    def __init__(self, mask: np.ndarray, shape: ArrayShape = (), **kwargs: Any) -> None:
        """Mask layer initialization"""
        self.mask = mask
        super().__init__(shape=shape, **kwargs)

    # NOTE: Código de Nacho (sale de MultiHeadAttention[Nacho]Numpy).
    def mask_apply(self, x: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Applies an attention mask to the score tensor."""
        if len(mask.shape) == 2:
            seq, seq2 = mask.shape
        else:
            _, seq, seq2 = mask.shape
        if seq == 1:
            for j in range(self.heads):
                for k in range(seq2):
                    x[:, j, k] = x[:, j, k] * mask[:, 0]
        else:
            for j in range(self.heads):
                x[:, j] = x[:, j] * mask[:]
<<<<<<< HEAD
        return x
=======
        return x
>>>>>>> 0015b6fa (ruff)
