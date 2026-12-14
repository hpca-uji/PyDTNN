"""Multi-head attention layer implementation for the NumPy backend."""

import logging
from typing import TYPE_CHECKING

from pydtnn.activations.softmax import Softmax
from pydtnn.backends.numpy.layers.abstract.block_layer import AbstractBlockLayerNumpy
from pydtnn.layers.dropout import Dropout
from pydtnn.layers.fc import FC
from pydtnn.layers.multi_head_attention_nacho import MultiHeadAttentionNacho
from pydtnn.layers.multiplication_block import MultiplicationBlock
from pydtnn.layers.product_scalar import ProductScalar
from pydtnn.libs import numpy as np
from pydtnn.model.base import ModelMode
from pydtnn.tracers.abstract.events import PYDTNN_OPS_EVENT, PYDTNN_OPS_EVENTS, OpsEventEnum
from pydtnn.utils import initializers
from pydtnn.utils.constants import ArrayShape

__all__ = ("MultiHeadAttentionNachoNumpy",)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import numpy as np  # noqa: TC004 (override typing)


class MultiHeadAttentionNachoNumpy(MultiHeadAttentionNacho[np.ndarray], AbstractBlockLayerNumpy):
    """NumPy implementation of the Multi-Head Attention mechanism."""

    def __init__(
        self,
        embedl: int = 64,
        d_k: int = 3,
        heads: int = 10,
        dropout_rate: float = 0.5,
        weights_initializer: initializers.InitializerFunc = initializers.glorot_uniform,
        biases_initializer: initializers.InitializerFunc = initializers.zeros,
    ) -> None:
        """Initializes the MultiHeadAttentionNumpy layer with required sublayers."""
        super().__init__(embedl, d_k, heads, dropout_rate, weights_initializer, biases_initializer)
        self.FC_q = FC[np.ndarray](shape=(self.heads * self.d_k,))  # Dim: embedl x heads*d_k
        self.FC_k = FC[np.ndarray](shape=(self.heads * self.d_k,))  # Dim: embedl x heads*d_k
        self.FC_v = FC[np.ndarray](shape=(self.heads * self.d_k,))  # Dim: embedl x heads*d_k
        self.mult_qkt = MultiplicationBlock[np.ndarray]()
        self.scalar_dk = ProductScalar[np.ndarray](scale=1.0 / np.sqrt(self.d_k))
        self.FC_o = FC[np.ndarray](shape=(self.embedl,))  # Dim: heads*d_k x embedl
        self.softmax = Softmax[np.ndarray]()
        self.dropout = Dropout[np.ndarray](rate=self.dropout_rate)
        self.mult_smv = MultiplicationBlock[np.ndarray]()
        self.mult_o = MultiplicationBlock[np.ndarray]()
        self.paths = [
            [
                self.FC_q,
                self.FC_k,
                self.FC_v,
                self.mult_qkt,
                self.scalar_dk,
                self.FC_o,
                self.softmax,
                self.dropout,
                self.mult_smv,
                self.mult_o,
            ]
        ]

        # The next attributes will be initialized later
        self.mask: np.ndarray = None  # pyright: ignore[reportAttributeAccessIssue]

    def _model_init(self, prev_shape: ArrayShape, x: np.ndarray) -> None:
        """Initializes the model structure and sublayers for the NumPy backend."""
        super()._model_init(prev_shape, x)
        self.shape = prev_shape
        if type(prev_shape[0]) is tuple:
            enc_shape = prev_shape[0]
        else:
            enc_shape = prev_shape
        self.embedl = enc_shape[-1]
        seq = enc_shape[-2]

        # Initialize all sublayers
        for layer in self.children:
            layer._init_backend_with_model(self.model)

        self.FC_q._model_init(prev_shape=(self.embedl,), x=x)
        self.FC_k._model_init(prev_shape=(self.embedl,), x=self.FC_q.y)
        self.FC_v._model_init(prev_shape=(self.embedl,), x=self.FC_k.y)
        self.mult_qkt._model_init(prev_shape=(1,), x=self.FC_v.y)
        # breakpoint()
        self.scalar_dk._model_init(prev_shape=(1,), x=self.mult_qkt.y)
        self.FC_o._model_init(prev_shape=(self.heads * self.d_k,), x=self.scalar_dk.y)
        self.softmax._model_init(
            prev_shape=(
                self.heads,
                seq,
                seq,
            ),
            x=self.FC_o.y,
        )
        self.dropout._model_init(
            prev_shape=(
                self.heads,
                seq,
                seq,
            ),
            x=self.softmax.y,
        )
        self.mult_smv._model_init(prev_shape=(1,), x=self.dropout.y)
        self.mult_o._model_init(prev_shape=(1,), x=self.mult_smv.y)

        for layer in self.children:
            if layer.fwd_time is not None:
                self.fwd_time += layer.fwd_time
            if layer.bwd_time is not None:
                self.bwd_time += layer.bwd_time
            if layer.nparams is not None:
                self.nparams += layer.nparams

    def initialize_block_layer(self) -> None:
        """Placeholder for block layer initialization."""

    def transformation_addheads(self, x: np.ndarray) -> np.ndarray:
        """Reshapes input to separate attention heads."""
        return x.reshape(x.shape[:-1] + (self.heads, self.d_k)).swapaxes(-3, -2)

    def transformation_removeheads(self, x: np.ndarray) -> np.ndarray:
        """Reshapes input to merge attention heads."""
        return x.swapaxes(-3, -2).reshape(x.shape[:-3] + (x.shape[-2], self.heads * self.d_k))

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
        return x

    def transpose(self, x: np.ndarray) -> np.ndarray:
        """Transposes the last two dimensions of the input."""
        return x.swapaxes(-2, -1)

    def forward(
        self, query: np.ndarray, key: np.ndarray, value: np.ndarray, mask: np.ndarray | None = None
    ) -> np.ndarray:
        """Performs the forward pass of the multi-head attention mechanism."""
        if self.model.mode == ModelMode.TRAIN:
            # TODO: Check this. (in this case, mask is not None) (I hope)
            self.mask = mask  # pyright: ignore[reportAttributeAccessIssue]

        self.model.tracer.emit_event(
            PYDTNN_OPS_EVENT, self.id * PYDTNN_OPS_EVENTS + OpsEventEnum.FORWARD_MHA_FC_QKV
        )
        query = self.transformation_addheads(self.FC_q.forward(query))
        key = self.transformation_addheads(self.FC_k.forward(key))
        value = self.transformation_addheads(self.FC_v.forward(value))
        self.model.tracer.emit_event(PYDTNN_OPS_EVENT, 0)

        self.model.tracer.emit_event(
            PYDTNN_OPS_EVENT,
            self.id * PYDTNN_OPS_EVENTS + OpsEventEnum.FORWARD_MHA_MATMUL_QK,
        )

        # TODO: CHECK THIS!
        #  breakpoint()
        score = self.mult_qkt.forward(query, self.transpose(key))  # pyright: ignore[reportCallIssue]
        self.model.tracer.emit_event(PYDTNN_OPS_EVENT, 0)

        self.model.tracer.emit_event(
            PYDTNN_OPS_EVENT,
            self.id * PYDTNN_OPS_EVENTS + OpsEventEnum.FORWARD_MHA_SCALARDK,
        )
        score = self.scalar_dk.forward(score)
        self.model.tracer.emit_event(PYDTNN_OPS_EVENT, 0)

        if self.mask is not None:
            score = self.mask_apply(score, self.mask)
        score = self.softmax.forward(score)
        score = self.dropout.forward(score)

        self.model.tracer.emit_event(
            PYDTNN_OPS_EVENT,
            self.id * PYDTNN_OPS_EVENTS + OpsEventEnum.FORWARD_MHA_MATMUL_SMV,
        )

        score = self.mult_smv.forward(score, value)  # pyright: ignore[reportCallIssue]
        self.model.tracer.emit_event(PYDTNN_OPS_EVENT, 0)

        self.model.tracer.emit_event(
            PYDTNN_OPS_EVENT, self.id * PYDTNN_OPS_EVENTS + OpsEventEnum.FORWARD_MHA_FC_O
        )
        score = self.transformation_removeheads(score)
        score = self.FC_o.forward(score)
        self.model.tracer.emit_event(PYDTNN_OPS_EVENT, 0)

        return score

    def backward(self, dy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Performs the backward pass of the multi-head attention mechanism."""
        self.model.tracer.emit_event(
            PYDTNN_OPS_EVENT, self.id * PYDTNN_OPS_EVENTS + OpsEventEnum.BACKWARD_MHA_FC_O
        )
        dx = self.FC_o.backward(dy)
        dx = self.transformation_addheads(dx)
        self.model.tracer.emit_event(PYDTNN_OPS_EVENT, 0)

        self.model.tracer.emit_event(
            PYDTNN_OPS_EVENT,
            self.id * PYDTNN_OPS_EVENTS + OpsEventEnum.BACKWARD_MHA_MATMUL_SMV,
        )
        dx, d_value = self.mult_smv.backward(dx)
        self.model.tracer.emit_event(PYDTNN_OPS_EVENT, 0)

        dx = self.dropout.backward(dx)
        dx = self.softmax.backward(dx)
        if self.mask is not None:
            dx = self.mask_apply(dx, self.mask)

        self.model.tracer.emit_event(
            PYDTNN_OPS_EVENT,
            self.id * PYDTNN_OPS_EVENTS + OpsEventEnum.BACKWARD_MHA_SCALARDK,
        )
        dx = self.scalar_dk.backward(dx)
        self.model.tracer.emit_event(PYDTNN_OPS_EVENT, 0)

        self.model.tracer.emit_event(
            PYDTNN_OPS_EVENT,
            self.id * PYDTNN_OPS_EVENTS + OpsEventEnum.BACKWARD_MHA_MATMUL_QK,
        )
        d_query, d_key = self.mult_qkt.backward(dx)
        d_key = self.transpose(d_key)
        self.model.tracer.emit_event(PYDTNN_OPS_EVENT, 0)

        self.model.tracer.emit_event(
            PYDTNN_OPS_EVENT,
            self.id * PYDTNN_OPS_EVENTS + OpsEventEnum.BACKWARD_MHA_FC_QKV,
        )
        d_query = self.FC_q.backward(self.transformation_removeheads(d_query))
        d_key = self.FC_k.backward(self.transformation_removeheads(d_key))
        d_value = self.FC_v.backward(self.transformation_removeheads(d_value))
        self.model.tracer.emit_event(PYDTNN_OPS_EVENT, 0)

        return d_query, d_key, d_value
