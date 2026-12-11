"""Scalar layer implementation for PyDTNN."""

import logging
from typing import Any

from pydtnn.abstract.layerable import Layerable
from pydtnn.activations.softmax import Softmax
from pydtnn.layers.identity import Identity
from pydtnn.layers.mask import MaskLayer
from pydtnn.layers.multiplication_block import MultiplicationBlock
from pydtnn.layers.product_scalar import ProductScalar
from pydtnn.utils.constants import Array, ArrayShape

__all__ = ("ScaledDotProductAttention",)

logger = logging.getLogger(__name__)


class ScaledDotProductAttention[T: Array](MultiplicationBlock[T]):  # noqa: D101 (generics not detected)
    """Implementation of a Scaled Dot-Product Attention. https://arxiv.org/pdf/1706.03762, Figure 2 (left)."""

    def __init__(
        self,
        scale_factor: float,
        mult_layers: tuple[list[list[Layerable[T]]], Layerable[T]] = (
            [[Identity[T]()], [Identity[T]()]],
            Identity[T]()
        ),
        with_masked_layer: bool = False,
        mask: T | None = None,
        shape: ArrayShape = (),
        **kwargs: Any
    ) -> None:
        """Implementation of a Scaled Dot-Product Attention. https://arxiv.org/pdf/1706.03762, Figure 2 (left).

        Parameters:
            - mult_layers (tuple[list[list[Layerable[T]]], Layerable[T]]): The multiplication's input layers.
                By default, they will be a "[[Identity()], [Identity()]]" for the first Multiplication and a Identity()
                for the last one (that is, they will be executed without any modifications).
        """
        # Creating the 1st path: Matmul, Scale, Mask (optional) and Softmax.
        first_path: list[Layerable[T]] = [
            MultiplicationBlock(
                paths=[*mult_layers[0]],
                multiple_inputs=True
            ),
            ProductScalar(scale=scale_factor),
        ]
        if with_masked_layer:
            assert mask is not None
            first_path.append(MaskLayer(mask))
        # else: nothing special.
        first_path.append(Softmax())
        # End 1st path

        paths: list[list[Layerable[T]]] = [
            first_path,
            [
                mult_layers[1]
            ]
        ]

        super().__init__(paths, multiple_inputs=True, shape=shape, **kwargs)
