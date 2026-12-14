"""Decoder layer implementation for the NumPy backend."""

import logging
from typing import TYPE_CHECKING, Any

from pydtnn.backends.numpy.layers.abstract.block_layer import AbstractBlockLayerNumpy
from pydtnn.layers.decoder_nacho import DecoderNacho
from pydtnn.layers.dropout import Dropout
from pydtnn.layers.feed_forward_nacho import FeedForwardNacho
from pydtnn.layers.layer_normalization import LayerNormalization
from pydtnn.layers.multi_head_attention_nacho import MultiHeadAttentionNacho
from pydtnn.libs import numpy as np
from pydtnn.tracers.abstract.events import PYDTNN_OPS_EVENT, PYDTNN_OPS_EVENTS, OpsEventEnum
from pydtnn.utils.constants import ArrayShape

__all__ = ("DecoderNachoNumpy",)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import numpy as np  # noqa: TC004 (override typing)


class DecoderNachoNumpy(DecoderNacho[np.ndarray], AbstractBlockLayerNumpy):
    """NumPy implementation of the Transformer Decoder block."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Initializes the DecoderNumpy layer with sub-layers."""
        super().__init__(*args, **kwargs)
        self.multiheadattention = MultiHeadAttentionNacho(
            embedl=self.embedl, d_k=self.d_k, heads=self.heads, dropout_rate=self.dropout_rate
        )
        # self.dropout_1 = Dropout(rate=self.dropout_rate)
        self.layernormalization_1 = LayerNormalization(axis=(1, 2))
        self.multiheadattention_enc = MultiHeadAttentionNacho(
            embedl=self.embedl, d_k=self.d_k, heads=self.heads, dropout_rate=self.dropout_rate
        )
        # self.dropout_enc = Dropout(rate=self.dropout_rate)
        self.layernormalization_enc = LayerNormalization(axis=(1, 2))
        self.feedforward = FeedForwardNacho(
            shape=(self.embedl,), d_ff=self.d_ff, dropout_rate=self.dropout_rate
        )
        self.dropout_2 = Dropout(rate=self.dropout_rate)
        self.layernormalization_2 = LayerNormalization(axis=(1, 2))
        # self.paths = [[self.multiheadattention, self.dropout_1, self.layernormalization_1, self.multiheadattention_enc,
        # self.dropout_enc, self.layernormalization_enc, self.feedforward,
        # self.dropout_2, self.layernormalization_2]]
        self.paths = [
            [
                self.multiheadattention,
                self.layernormalization_1,
                self.multiheadattention_enc,
                self.layernormalization_enc,
                self.feedforward,
                self.dropout_2,
                self.layernormalization_2,
            ]
        ]

    def _model_init(self, prev_shape: ArrayShape, x: np.ndarray) -> None:
        """Initializes the model parameters and sub-layers for the decoder."""
        super()._model_init(prev_shape, x)
        x_dec, x_enc, mask_dec = x if x else (None, None, None)
        x_dec_shape, x_enc_shape, mask_dec_shape = prev_shape
        mha_shape = (x_dec_shape, mask_dec_shape)

        # Initialize all sublayers
        for layer in self.children:
            layer._init_backend_with_model(self.model)

        self.multiheadattention._model_init(prev_shape=mha_shape, x=(x_dec, x_dec, x_dec, mask_dec))
        # self.layernormalization_1._model_init(prev_shape=self.shape, x=self.multiheadattention.y)
        self.multiheadattention_enc._model_init(
            prev_shape=mha_shape, x=(x_dec, x_enc, x_enc, mask_dec)
        )
        # self.dropout_enc.initialize(prev_shape=prev_shape, x=self.multiheadattention_enc.y)
        # self.layernormalization_enc._model_init(
        #     prev_shape=self.shape, x=self.multiheadattention_enc.y
        # )

        # x_aux = self.flatten(self.layernormalization_enc.y)
        self.layernormalization_enc_y_flatten = None  # x_aux.copy()

        self.feedforward._model_init(
            prev_shape=self.layernormalization_enc.shape, x=self.layernormalization_enc_y_flatten
        )
        # x_aux = self.unflatten(self.feedforward.y)
        self.feedforward_y_unflatten = None  # x_aux.copy()
        # x_aux = self.unflatten(self.feedforward.dx)
        self.feedforward_dx_unflatten = None  # x_aux.copy()

        self.dropout_2._model_init(
            prev_shape=self.feedforward.shape, x=self.feedforward_y_unflatten
        )

        # self.layernormalization_2._model_init(prev_shape=self.dropout_2.shape, x=self.dropout_2.y)

        self.y = self.layernormalization_2.y

        for layer in self.children:
            self.fwd_time += layer.fwd_time if layer.fwd_time is not None else 0
            self.bwd_time += layer.bwd_time if layer.bwd_time is not None else 0
            self.nparams += layer.nparams

    def initialize_block_layer(self) -> None:
        """Placeholder for block layer initialization."""

    def flatten(self, x: np.ndarray) -> np.ndarray:
        """Flattens the input tensor for feed-forward processing."""
        last_dim = x.shape[-1]
        return x.reshape((int(np.prod(self.first_dims)), last_dim))

    def unflatten(self, x: np.ndarray) -> np.ndarray:
        """Restores the original shape of the tensor after feed-forward processing."""
        last_dim = x.shape[-1]
        return x.reshape((*self.first_dims, last_dim))

    def forward(
        self, x: np.ndarray, x_enc: np.ndarray, mask: np.ndarray | None = None
    ) -> np.ndarray:
        """Performs the forward pass of the decoder layer."""
        # Self Attention
        self.model.tracer.emit_event(
            PYDTNN_OPS_EVENT, self.id * PYDTNN_OPS_EVENTS + OpsEventEnum.FORWARD_MHA
        )
        x_1 = self.multiheadattention.forward(x, x, x, mask)  # pyright: ignore[reportCallIssue] (This layer is special)
        self.model.tracer.emit_event(PYDTNN_OPS_EVENT, 0)
        # x_1 = self.dropout_1.forward(x_1)
        x_1 += x
        x_1 = self.layernormalization_1.forward(x_1)
        # Encoder-Decoder Attention
        self.model.tracer.emit_event(
            PYDTNN_OPS_EVENT, self.id * PYDTNN_OPS_EVENTS + OpsEventEnum.FORWARD_MHA
        )
        x_2 = self.multiheadattention_enc.forward(x_1, x_enc, x_enc, mask)  # pyright: ignore[reportCallIssue]
        self.model.tracer.emit_event(PYDTNN_OPS_EVENT, 0)
        # x_2 = self.dropout_enc.forward(x_2)
        x_2 += x_1
        x_2 = self.layernormalization_enc.forward(x_2)
        # Feed Forward
        self.model.tracer.emit_event(
            PYDTNN_OPS_EVENT,
            self.id * PYDTNN_OPS_EVENTS + OpsEventEnum.FORWARD_FEEDFORWARD,
        )
        x_3 = self.feedforward.forward(x_2)
        self.model.tracer.emit_event(PYDTNN_OPS_EVENT, 0)
        x_3 = self.dropout_2.forward(x_3)
        x_3 += x_2
        x_3 = self.layernormalization_2.forward(x_3)
        return x_3

    def backward(self, dy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Performs the backward pass of the decoder layer."""
        # Feed Forward
        dx_1 = self.layernormalization_2.backward(dy)
        dx_2 = self.dropout_2.backward(dx_1)
        self.model.tracer.emit_event(
            PYDTNN_OPS_EVENT,
            self.id * PYDTNN_OPS_EVENTS + OpsEventEnum.BACKWARD_FEEDFORWARD,
        )
        dx_2 = self.feedforward.backward(dx_2)
        self.model.tracer.emit_event(PYDTNN_OPS_EVENT, 0)
        dx_2 = dx_1 + dx_2
        # Encoder-Decoder Attention
        dx_2 = self.layernormalization_enc.backward(dx_2)
        dx_3 = self.dropout_enc.backward(dx_2)
        self.model.tracer.emit_event(
            PYDTNN_OPS_EVENT, self.id * PYDTNN_OPS_EVENTS + OpsEventEnum.BACKWARD_MHA
        )
        dx_3, dx_4, dx_5 = self.multiheadattention_enc.backward(dx_3)
        self.model.tracer.emit_event(PYDTNN_OPS_EVENT, 0)
        dx_enc = dx_4 + dx_5
        dx_2 = dx_2 + dx_3
        # Self Attention
        dx_2 = self.layernormalization_1.backward(dx_2)
        # dx_3 = self.dropout_1.backward(dx_2)
        self.model.tracer.emit_event(
            PYDTNN_OPS_EVENT, self.id * PYDTNN_OPS_EVENTS + OpsEventEnum.BACKWARD_MHA
        )
        dx_3 = self.multiheadattention.backward(dx_3)
        self.model.tracer.emit_event(PYDTNN_OPS_EVENT, 0)
        # if self.need_dx:
        dx_3, dx_4, dx_5 = dx_3
        dx = dx_2 + dx_3 + dx_4 + dx_5
        return dx, dx_enc
        # else:
        #     return dx_enc
