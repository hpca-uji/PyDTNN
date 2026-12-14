"""Numpy implementation of the Encoder-Decoder architecture."""

import logging
from typing import TYPE_CHECKING, Any

from pydtnn.backends.numpy.layers.abstract.block_layer import AbstractBlockLayerNumpy
from pydtnn.backends.numpy.layers.decoder_nacho import DecoderNacho
from pydtnn.backends.numpy.layers.encoder_nacho import EncoderNacho
from pydtnn.layers.encoder_decoder import EncoderDecoder
from pydtnn.libs import numpy as np
from pydtnn.utils.constants import ArrayShape

__all__ = ("EncoderDecoderNumpy",)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import numpy as np  # noqa: TC004 (override typing)


class EncoderDecoderNumpy(EncoderDecoder[np.ndarray], AbstractBlockLayerNumpy):
    """Numpy-based Encoder-Decoder block layer."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Initializes the EncoderDecoderNumpy layer with encoder and decoder stacks."""
        super().__init__(*args, **kwargs)
        self.encoder = [
            EncoderNacho[np.ndarray](
                embedl=self.embedl,
                d_k=self.d_k,
                d_ff=self.d_ff,
                heads=self.heads,
                dropout_rate=self.dropout_rate,
            )
            for _ in range(self.enc_layers)
        ]
        self.decoder = [
            DecoderNacho[np.ndarray](
                embedl=self.embedl,
                d_k=self.d_k,
                d_ff=self.d_ff,
                heads=self.heads,
                dropout_rate=self.dropout_rate,
            )
            for _ in range(self.dec_layers)
        ]
        self.paths = [
            self.encoder + self.decoder  # pyright: ignore[reportAttributeAccessIssue]
        ]

    def _model_init(self, prev_shape: ArrayShape, x: np.ndarray) -> None:
        """Initializes model parameters and sublayers based on input shapes."""
        super()._model_init(prev_shape, x)
        if len(prev_shape) == 2:
            x_enc, x_dec = x if x else (None, None)
            mask_enc = mask_dec = None
            enc_shape = (prev_shape[0], ())
            dec_shape = (prev_shape[0], prev_shape[1], ())
        else:
            x_enc, mask_enc, x_dec, mask_dec = x if x else (None, None, None, None)
            enc_shape = (prev_shape[0], prev_shape[1])
            dec_shape = (prev_shape[2], prev_shape[0], prev_shape[3])
        self.embedl = enc_shape[0][-1]  # pyright: ignore[reportIndexIssue] (This layer is special)

        # Initialize all sublayers
        for layer in self.children:
            layer._init_backend_with_model(self.model)

        # NOTE: encoder has multiple parameters
        self.encoder[0]._model_init(prev_shape=enc_shape, x=(x_enc, mask_enc))  # pyright: ignore[reportArgumentType]
        for layer in self.encoder[1:]:
            layer._model_init(prev_shape=enc_shape, x=(x_enc, mask_enc))  # pyright: ignore[reportArgumentType]
        for layer in self.decoder:
            layer._model_init(prev_shape=dec_shape, x=(x_dec, x_enc, mask_dec))  # pyright: ignore[reportArgumentType]

        for layer in self.children:
            self.fwd_time += layer.fwd_time
            self.bwd_time += layer.bwd_time
            self.nparams += layer.nparams

    def initialize_block_layer(self) -> None:
        """Placeholder for block layer initialization logic."""

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Performs the forward pass through the encoder and decoder stacks."""
        if len(x) == 2:
            x, y = x
            x_mask = y_mask = None
        else:
            try:
                # x_mask e y_mask son generadas dataset/iwslt.py
                # x_mask es "src_mask[i, 0, j] = 1"
                # y_mask es "tgt_mask[i, j, 0: j + 1] = [1] * (j + 1)"
                # Siendo:
                #  - i: 1ª salida de "enumerate(self.dictionary1.pipe(lines1[window[0]: window[1]])"
                #  - j: 1ª salida de "enumerate(doc)", siendo "doc" la 2ª salida del enumerate de arriba.


                x, x_mask, y, y_mask = x
            except Exception as e:  # noqa: BLE001
                # print(e)
                # TODO: CHECK THIS!!
                # breakpoint()
                e  # pyright: ignore[reportUnusedExpression] # noqa: B018 # TODO REMOVE AFTER DEBUG!
        # print(x.shape, x_mask.shape, y.shape, y_mask.shape)
        for i in range(self.enc_layers):  # Encoding layers
            x = self.encoder[i].forward(x, x_mask)  # pyright: ignore[reportCallIssue] (encoder has multiple parameters)
        for i in range(self.dec_layers):  # Decoding layers
            y = self.decoder[i].forward(y, x, y_mask)  # pyright: ignore[reportCallIssue] (decoder has multiple parameters)
        self.y = y
        return y

    def backward(self, prev_dx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Performs the backward pass through the decoder and encoder stacks."""
        dx_tgt = prev_dx
        dx_enc: np.ndarray = 0.0  # pyright: ignore[reportAssignmentType]
        for i in range(self.dec_layers):  # Decoding layers
            dx_tgt, dx2 = self.decoder[-1 * (i + 1)].backward(dx_tgt)
            dx_enc += dx2
        for i in range(self.enc_layers):  # Enconding layers
            dx_enc = self.encoder[-1 * (i + 1)].backward(dx_enc)
        # if self.need_dx:
        return dx_tgt, dx_enc
