"""Decoder module for the PyDTNN framework."""

import logging

from pydtnn.layers.abstract.block_layer import AbstractBlockLayer
from pydtnn.utils.constants import Array, ArrayShape

__all__ = ("DecoderNacho",)

logger = logging.getLogger(__name__)


class DecoderNacho[T: Array](AbstractBlockLayer[T]):
    """Decoder layer implementation for transformer-based architectures."""

    def __init__(
        self,
        embedl: int = 64,
        d_k: int = 3,
        d_ff: int = 256,
        heads: int = 10,
        dropout_rate: float = 0.5,
        shape: ArrayShape = (),
    ) -> None:
        """
        Initializes the Decoder layer.

        Args:
            embedl: Embedding dimension size.
            d_k: Dimension of the key/query/value vectors.
            d_ff: Dimension of the feed-forward network.
            heads: Number of attention heads.
            dropout_rate: Dropout probability.
            shape: Input shape.

        """
        super().__init__([], multiple_inputs=True, shape=shape)
        self.embedl = embedl
        self.heads = heads
        self.d_k = d_k
        self.d_ff = d_ff
        self.dropout_rate = dropout_rate
