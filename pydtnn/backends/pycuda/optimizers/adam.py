"""PyDTNN PyCUDA Adam optimizer implementation."""

import logging

import numpy as np
from pycuda.elementwise import ElementwiseKernel

from pydtnn.backends.pycuda.layers.abstract.layer import LayerPycuda
from pydtnn.backends.pycuda.optimizers.abstract.optimizer import OptimizerPycuda
from pydtnn.optimizers.adam import Adam
from pydtnn.utils.constants import DTYPE2CTYPE
from pydtnn.utils.tensor_array import FormatType, MemoryType, TensorArray

__all__ = ("AdamPycuda",)

logger = logging.getLogger(__name__)


class AdamPycuda(Adam[TensorArray], OptimizerPycuda):
    """PyCUDA implementation of the Adam optimizer."""

    def _kernel_init(self) -> None:
        """Initialize PyCUDA elementwise kernels for Adam updates."""
        func_pow = {np.dtype(np.float32): "powf", np.dtype(np.float64): "pow"}

        # --- GPU ---
        parameters_gpu = (
            "{T} *w, {T} *dw, {T} *m, {T} *v, float it, float lr, float decay, float beta1, float beta2, float epsilon".format(
                T=DTYPE2CTYPE[self.model.dtype]
            )
        )

        ops_gpu = {
            True: "w[i] *= (1 - lr * decay)",
            False: "dw[i] += decay * w[i]",
        }[self.decoupled_decay]

        operations_gpu = """
            {decoupled_decay_ops};
            m[i] = beta1 * m[i] + (1 - beta1) * dw[i];
            v[i] = beta2 * v[i] + (1 - beta2) * {func}(dw[i], 2);
            w[i] -= lr * ((m[i] / (1 - {func}(beta1, it))) / sqrt(v[i] / (1 - {func}(beta2, it)) + epsilon));
        """.format(func=func_pow[self.model.dtype], decoupled_decay_ops=ops_gpu)

        self.update_kernel = ElementwiseKernel(parameters_gpu, operations_gpu, "Adam_kernel")

        # --- GPU DIRECT ---
        self.defines_replaces: dict[str, str] = {
            '"TYPE"': DTYPE2CTYPE[self.model.dtype],
            "powf_or_pow": func_pow[self.model.dtype],
            "DECOUPLED_DECAY_OPS": "DECOUPLED_DECAY_OPS" if self.decoupled_decay else "NOT_DECOUPLED_DECAY",
        }
        self.update_gpudirect = self._get_kernel(func_name_subfix="_gpudirect")

    def _model_init(self, layers: list[LayerPycuda]) -> None:
        """Initialize optimizer state buffers for each layer on the GPU."""
        super()._model_init(layers)  # pyright: ignore[reportArgumentType]

        for layer in layers:
            self.context[layer.id] = dict[str, int | TensorArray]()
            self.context[layer.id]["it"] = 0

            for w_ in layer.grad_vars:
                w = getattr(layer, w_)
                self.context[layer.id][f"m_{w_}"] = TensorArray.zeros(
                    w.shape,
                    layer.model.dtype,
                    mem_type=MemoryType.GLOBAL if self.model.use_gpudirect else MemoryType.DEVICE,
                    fmt_type=FormatType.NONE,
                )
                self.context[layer.id][f"v_{w_}"] = TensorArray.zeros(
                    w.shape,
                    layer.model.dtype,
                    mem_type=MemoryType.GLOBAL if self.model.use_gpudirect else MemoryType.DEVICE,
                    fmt_type=FormatType.NONE,
                )

                self.memory_used += (
                    self.context[layer.id][f"m_{w_}"].nbytes  # pyright: ignore[reportAttributeAccessIssue]
                    + self.context[layer.id][f"v_{w_}"].nbytes  # pyright: ignore[reportAttributeAccessIssue]
                )

    def update(self, layer: LayerPycuda, update: bool = True, sync: bool = True) -> None:
        """
        Perform a single optimization step for the given layer.

        Args:
            layer (Layerable): The layer to update.
            update (bool): Gradients where updated.
            sync (bool): Syncronize with other clients.

        """
        if not layer.grad_vars or not update:
            return

        self.context[layer.id]["it"] += 1
        it: int = self.context[layer.id]["it"]  # pyright: ignore[reportAssignmentType]

        for w_, dw_ in layer.grad_vars.items():
            w, dw = getattr(layer, w_), getattr(layer, dw_)
            m: TensorArray = self.context[layer.id][f"m_{w_}"]  # pyright: ignore[reportAssignmentType]
            v: TensorArray = self.context[layer.id][f"v_{w_}"]  # pyright: ignore[reportAssignmentType]
            w: TensorArray
            dw: TensorArray

            if self.model.use_gpudirect:
                self.update_gpudirect(
                    w.ary,
                    dw.ary,
                    m.ary,
                    v.ary,
                    np.float32(it),
                    np.float32(self.learning_rate),
                    np.float32(self.decay),
                    np.float32(self.beta1),
                    np.float32(self.beta2),
                    np.float32(self.epsilon),
                    np.int32(w.size),
                    self.model.backend.cuda_grid,
                    block=self.model.backend.cuda_block,
                    stream=self.model.pycuda_stream,
                )
            else:
                self.update_kernel(
                    w.ary,
                    dw.ary,
                    m.ary,
                    v.ary,
                    np.float32(it),
                    np.float32(self.learning_rate),
                    np.float32(self.decay),
                    np.float32(self.beta1),
                    np.float32(self.beta2),
                    np.float32(self.epsilon),
                    stream=self.model.pycuda_stream,
                )
