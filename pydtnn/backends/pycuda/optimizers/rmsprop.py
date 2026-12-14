"""RMSProp optimizer implementation for PyCUDA backend."""

import logging

import numpy as np
from pycuda.elementwise import ElementwiseKernel

from pydtnn.abstract.layerable import Layerable
from pydtnn.backends.pycuda.optimizers.abstract.optimizer import OptimizerPycuda
from pydtnn.optimizers.rmsprop import RMSProp
from pydtnn.utils.constants import DTYPE2CTYPE
from pydtnn.utils.tensor_array import FormatType, MemoryType, TensorArray

__all__ = ("RMSPropPycuda",)

logger = logging.getLogger(__name__)


class RMSPropPycuda(RMSProp[TensorArray], OptimizerPycuda):
    """RMSProp optimizer implementation using PyCUDA for GPU acceleration."""

    def _kernel_init(self) -> None:
        """Initialize the PyCUDA ElementwiseKernels for parameter updates."""
        pow_func = {np.dtype(np.float32): "powf", np.dtype(np.float64): "pow"}[self.model.dtype]

        # --- GPU ---
        parameters_gpu = "{T} *w, {T} *dw, {T} *cache, float lr, float decay, float rho, float epsilon".format(
            T=DTYPE2CTYPE[self.model.dtype]
        )
        operations_gpu = (
            f"cache[i] = rho * cache[i] + (1 - rho) * {pow_func}(dw[i], 2);                             "
            "                 w[i] -= lr * (decay * w[i] + (dw[i] / sqrtf(cache[i] + epsilon)))"
        )
        self.update_kernel = ElementwiseKernel(parameters_gpu, operations_gpu, "RMSProp_kernel")

        # GPU DIRECT -
        self.defines_replaces: dict[str, str] = {
            '"TYPE"': DTYPE2CTYPE[self.model.dtype],
            "powf_or_pow": pow_func,
        }
        self.update_gpudirect = self._get_kernel(func_name_subfix="_gpudirect")

    def _model_init(self, layers: list[Layerable[TensorArray]]) -> None:
        """
        Initialize optimizer state buffers for each layer.

        Args:
            layers (list[Layerable[TensorArray]]): List of layers to track.

        """
        super()._model_init(layers)  # pyright: ignore[reportArgumentType]

        for layer in layers:
            list_grad_vars = list(layer.grad_vars.keys())

            if len(list_grad_vars) != 0:
                self.context[layer.id] = dict[str, TensorArray]()  # pyright: ignore[reportArgumentType]
                for w_ in list_grad_vars:
                    w = getattr(layer, w_)
                    self.context[layer.id][f"cache_{w_}"] = TensorArray.zeros(
                        w.shape,
                        layer.model.dtype,
                        mem_type=MemoryType.GLOBAL if self.model.use_gpudirect else MemoryType.DEVICE,
                        fmt_type=FormatType.NONE,
                    )

                    # NOTE: They are both "gpuarray" and not "int"
                    self.memory_used += self.context[layer.id][f"cache_{w_}"].nbytes  # pyright: ignore[reportAttributeAccessIssue]

    def update(self, layer: Layerable[TensorArray], update: bool = True, sync: bool = True) -> None:
        """
        Perform a single optimization step for the given layer.

        Args:
            layer (Layerable): The layer to update.
            update (bool): Gradients where updated.
            sync (bool): Syncronize with other clients.

        """
        if not layer.grad_vars or not update:
            return

        for w_, dw_ in layer.grad_vars.items():
            w, dw = getattr(layer, w_), getattr(layer, dw_)
            cache: TensorArray = self.context[layer.id][f"cache_{w_}"]  # pyright: ignore[reportAssignmentType]
            w: TensorArray
            dw: TensorArray

            if self.model.use_gpudirect:
                self.update_gpudirect(
                    w.ary,
                    dw.ary,
                    cache.ary,
                    np.float32(self.learning_rate),
                    np.float32(self.decay),
                    np.float32(self.rho),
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
                    cache.ary,
                    np.float32(self.learning_rate),
                    np.float32(self.decay),
                    np.float32(self.rho),
                    np.float32(self.epsilon),
                    stream=self.model.pycuda_stream,
                )
