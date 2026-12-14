"""PyCUDA backend implementation for the Leaky ReLU activation layer."""

import logging
import math
from typing import Any

import numpy as np

from pydtnn.activations.leaky_relu import LeakyRelu
from pydtnn.backends.pycuda.activations.abstract.activation import ActivationPycuda
from pydtnn.tracers.abstract.events import PYDTNN_OPS_EVENT, PYDTNN_OPS_EVENTS, OpsEventEnum
from pydtnn.utils.constants import DTYPE2CTYPE, ArrayShape
from pydtnn.utils.performance_models import col2im_time, im2col_time
from pydtnn.utils.tensor_array import FormatType, MemoryType, TensorArray

__all__ = ("LeakyReluPycuda",)

logger = logging.getLogger(__name__)


class LeakyReluPycuda(LeakyRelu[TensorArray], ActivationPycuda):
    """PyCUDA-accelerated Leaky ReLU activation layer."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Initialize the LeakyReluPycuda layer."""
        super().__init__(*args, **kwargs)
        # The following attributes will be initialized later.
        self.mask: TensorArray = None  # pyright: ignore[reportAttributeAccessIssue]
        self.y: TensorArray = None  # pyright: ignore[reportAttributeAccessIssue]

    def _model_init(self, prev_shape: ArrayShape, x: TensorArray) -> None:
        """Initialize model parameters and CUDA kernels."""
        super()._model_init(prev_shape, x)

        self.y = TensorArray.zeros(
            x.shape,
            self.model.dtype,
            tensor_format=self.model.tensor_format,
            mem_type=MemoryType.GLOBAL if self.model.use_gpudirect else MemoryType.DEVICE,
            fmt_type=FormatType.TENSOR,
        )

        self.mask = TensorArray.zeros(
            (self.model.batch_size, *self.prev_shape),
            self.model.dtype,
            tensor_format=self.model.tensor_format,
            mem_type=MemoryType.GLOBAL if self.model.use_gpudirect else MemoryType.DEVICE,
            fmt_type=FormatType.TENSOR,
        )

        self.memory_used += self.y.nbytes + self.mask.nbytes

        self.defines_replaces = {'"TYPE"': DTYPE2CTYPE[self.model.dtype]}
        self.cuda_fwd_func = self._fwd_kernel()
        self.cuda_bwd_func = self._bwd_kernel()

        self.total_num_threads = np.int32(math.prod(self.grid) * math.prod(self.block))

        self.initialize_relu_2d_gpu(prev_shape)

    def initialize_relu_2d_gpu(self, prev_shape: ArrayShape) -> None:
        """Initialize GPU buffers and performance models for 2D ReLU operations."""
        self.ci, self.hi, self.wi = self.model.decode_shape(prev_shape)
        self.shape = prev_shape

        n: int = self.model.batch_size * self.hi * self.wi * self.ci

        self.max = TensorArray.zeros(
            (self.model.batch_size, *self.shape),
            self.model.dtype,
            tensor_format=self.model.tensor_format,
            mem_type=MemoryType.GLOBAL if self.model.use_gpudirect else MemoryType.DEVICE,
            fmt_type=FormatType.TENSOR,
        )

        self.mask = TensorArray.zeros(
            (self.model.batch_size, *self.shape),
            self.model.dtype,
            tensor_format=self.model.tensor_format,
            mem_type=MemoryType.GLOBAL if self.model.use_gpudirect else MemoryType.DEVICE,
            fmt_type=FormatType.TENSOR,
        )

        # Derivative dx
        self.dx = TensorArray.zeros(
            (self.model.batch_size, *self.shape),
            self.model.dtype,
            tensor_format=self.model.tensor_format,
            mem_type=MemoryType.GLOBAL if self.model.use_gpudirect else MemoryType.DEVICE,
            fmt_type=FormatType.TENSOR,
        )

        self.fwd_time = im2col_time(
            m=self.ci,
            n=n,
            cpu_speed=self.model.cpu_speed,
            memory_bw=self.model.memory_bw,
            dtype=self.model.dtype,
        )
        self.bwd_time = col2im_time(
            m=self.ci,
            n=n,
            cpu_speed=self.model.cpu_speed,
            memory_bw=self.model.memory_bw,
            dtype=self.model.dtype,
        )

    def forward(self, x: TensorArray) -> TensorArray:
        """Perform the forward pass on the GPU."""
        self.model.tracer.emit_event(
            PYDTNN_OPS_EVENT, self.id * PYDTNN_OPS_EVENTS + OpsEventEnum.FORWARD_CUDNN
        )

        n = np.int32(math.prod(x.shape))

        self.cuda_fwd_func(
            x.ary,
            self.mask.ary,
            self.max.ary,
            np.float32(self.negative_slope),
            self.total_num_threads,
            n,
            grid=self.grid,
            block=self.block,
            stream=self.model.pycuda_stream,
        )

        self.y: TensorArray = self.mask

        self.model.tracer.emit_event(PYDTNN_OPS_EVENT, 0)

        return self.y

    def backward(self, dy: TensorArray) -> TensorArray:
        """Perform the backward pass on the GPU."""
        self.model.tracer.emit_event(
            PYDTNN_OPS_EVENT, self.id * PYDTNN_OPS_EVENTS + OpsEventEnum.BACKWARD_CUDNN_DX
        )

        n = np.int32(math.prod(dy.shape))

        self.cuda_bwd_func(
            self.dx.ary,
            dy.ary,
            self.mask.ary,
            self.total_num_threads,
            n,
            grid=self.grid,
            block=self.block,
            stream=self.model.pycuda_stream,
        )

        self.model.tracer.emit_event(PYDTNN_OPS_EVENT, 0)
        return self.dx
