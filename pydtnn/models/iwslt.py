# https://aclanthology.org/W18-2509.pdf

"""Module for defining the IWSLT transformer model architecture."""

from collections.abc import Sequence

from pydtnn.abstract.layerable import Layerable
from pydtnn.layers.encoder_decoder import EncoderDecoder
from pydtnn.layers.identity import Identity
from pydtnn.utils.constants import ArrayShape

"""Module for defining the IWSLT transformer model architecture."""

__all__ = ("iwslt",)


def iwslt(input_shape: ArrayShape, output_shape: ArrayShape) -> Sequence[Layerable]:
    """
    Constructs the IWSLT transformer model architecture.

    Args:
        input_shape: The shape of the input data.
        output_shape: The shape of the output data.

    Returns:
        A sequence of layers representing the model.

    """
    model = list[Layerable]()
    _ = model.append

    _(Identity(shape=((1, 300, 300), (1, 300, 300))))  # pyright: ignore[reportArgumentType]  # FIXME
    _(EncoderDecoder(enc_layers=6, dec_layers=6, embedl=300, d_k=64, heads=8, d_ff=2048, dropout_rate=0.1))

    return model
