"""PyCUDA implementation of the Stochastic Gradient Descent (SGD) optimizer."""

import logging

import numpy as np
from pycuda.elementwise import ElementwiseKernel

from pydtnn.abstract.layerable import Layerable
from pydtnn.backends.pycuda.optimizers.abstract.optimizer import OptimizerPycuda
from pydtnn.optimizers.sgd import SGD
from pydtnn.utils.constants import DTYPE2CTYPE
from pydtnn.utils.tensor_array import FormatType, MemoryType, TensorArray

__all__ = ("SGDPycuda",)

logger = logging.getLogger(__name__)


class SGDPycuda(SGD[TensorArray], OptimizerPycuda):
    """PyCUDA-accelerated Stochastic Gradient Descent optimizer."""

    def _kernel_init(self) -> None:
        """Initializes the PyCUDA elementwise kernels for parameter updates."""
        # --- GPU ---
        parameters_gpu = "{T} *w, {T} * dw, {T} * v, float lr, float decay, float momentum".format(
            T=DTYPE2CTYPE[self.model.dtype]
        )

        ops_gpu = {
            True: "w[i] -= lr * (dw[i] + momentum * v[i])",
            False: "w[i] -= lr * v[i]",
        }[self.nesterov]

        operations_gpu = (
            f"dw[i] = ({DTYPE2CTYPE[self.model.dtype]}) dw[i] + decay * w[i];v[i] = momentum * v[i] + dw[i];{ops_gpu};"
        )

        self.update_kernel = ElementwiseKernel(parameters_gpu, operations_gpu, "SGD_kernel")

        # --- GPU Direct ---
        self.defines_replaces: dict[str, str] = {
            '"TYPE"': DTYPE2CTYPE[self.model.dtype],
            "NESTEROV_OPS": "NESTEROV_OPS" if self.nesterov else "NOT_NESTEROV",
        }
        self.update_gpudirect = self._get_kernel(func_name_subfix="_gpudirect")

    def _model_init(self, layers: list[Layerable[TensorArray]]) -> None:
        """
        Initializes optimizer state (velocity buffers) for each layer.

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
                    self.context[layer.id][f"velocity_{w_}"] = TensorArray.zeros(
                        w.shape,
                        layer.model.dtype,
                        mem_type=MemoryType.GLOBAL if self.model.use_gpudirect else MemoryType.DEVICE,
                        fmt_type=FormatType.NONE,
                    )

                    # NOTE: They are both "gpuarray" and not "int"
                    self.memory_used += self.context[layer.id][f"velocity_{w_}"].nbytes  # pyright: ignore[reportAttributeAccessIssue]

    def update(self, layer: Layerable[TensorArray], update: bool = True, sync: bool = True) -> None:
        """
        Performs a single optimization step on the provided layer.

        Args:
            layer (Layerable): The layer to update.
            update (bool): Gradients where updated.
            sync (bool): Syncronize with other clients.

        """
        if not layer.grad_vars or not update:
            return

        for w_, dw_ in layer.grad_vars.items():
            w, dw = getattr(layer, w_), getattr(layer, dw_)
            velocity: TensorArray = self.context[layer.id][f"velocity_{w_}"]  # pyright: ignore[reportAssignmentType]
            w: TensorArray
            dw: TensorArray

            if self.model.use_gpudirect:
                self.update_gpudirect(
                    w.ary,
                    dw.ary,
                    velocity.ary,
                    np.float32(self.learning_rate),
                    np.float32(self.decay),
                    np.float32(self.momentum),
                    np.int32(w.size),
                    self.model.backend.cuda_grid,
                    block=self.model.backend.cuda_block,
                    stream=self.model.pycuda_stream,
                )
            else:
                self.update_kernel(
                    w.ary,
                    dw.ary,
                    velocity.ary,
                    np.float32(self.learning_rate),
                    np.float32(self.decay),
                    np.float32(self.momentum),
                    stream=self.model.pycuda_stream,
                )
