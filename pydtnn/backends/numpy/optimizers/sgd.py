"""Numpy implementation of the Stochastic Gradient Descent (SGD) optimizer."""

import logging
import math
from typing import TYPE_CHECKING

from pydtnn.abstract.layerable import Layerable
from pydtnn.backends.numpy.optimizers.abstract.optimizer import OptimizerNumpy
from pydtnn.libs import numpy as np
from pydtnn.optimizers.sgd import SGD

__all__ = ("SGDNumpy",)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import numpy as np  # noqa: TC004 (override typing)


class SGDNumpy(SGD[np.ndarray], OptimizerNumpy):
    """Numpy-specific implementation of the SGD optimizer."""

    def _model_init(self, layers: list[Layerable[np.ndarray]]) -> None:
        """Initializes optimizer state and memory buffers for layers."""
        super()._model_init(layers)  # pyright: ignore[reportArgumentType]

        temp_memory_size = []

        for layer in layers:
            if not layer.grad_vars:
                continue

            list_grad_vars = list(layer.grad_vars.keys())
            self.context[layer.id] = {}
            temp_memory_size_layer = 0

            for w_ in list_grad_vars:
                w: np.ndarray = getattr(layer, w_)
                velocity = np.zeros(w.shape, dtype=self.model.dtype)
                temp_w = None
                temp_v = None
                self.memory_used += velocity.nbytes

                temp_memory_size_layer += int(2 * math.prod(w.shape) * self.model.dtype.itemsize)
                # NOTE: int(2 * math.prod(w.shape)): temp_w.nbytes = temp_v.nbytes =
                # w.nbytes ==> temp_w.nbytes + temp_v.nbytes = 2 * w.nbytes

                self.context[layer.id][f"velocity_{w_}"] = velocity
                self.context[layer.id][f"temp_w_{w_}"] = temp_w  # pyright: ignore[reportArgumentType]
                self.context[layer.id][f"temp_v_{w_}"] = temp_v  # pyright: ignore[reportArgumentType]

            temp_memory_size.append(temp_memory_size_layer)

        self.tmp_memory_used += self.model.memory_cls._total(*temp_memory_size)
        self.memory_used += self.tmp_memory_used

    def _post_init(self) -> None:
        """Allocates memory for temporary buffers after model initialization."""
        super()._post_init()
        for layer_id in self.context:
            with self.model.memory:
                for key in self.context[layer_id]:
                    if "temp_w_" in key:
                        w_ = key.split("temp_w_")[-1]
                    elif "temp_v_" in key:
                        w_ = key.split("temp_v_")[-1]
                    else:
                        w_ = None

                    if w_ is None:
                        continue
                    # if w_ is not None:
                    w_shape = self.context[layer_id][f"velocity_{w_}"].shape  # pyright: ignore[reportAttributeAccessIssue]
                    w_shape = self.context[layer_id][key] = self.model.memory.ndarray(w_shape, dtype=self.model.dtype)

    def update(self, layer: Layerable[np.ndarray], update: bool = True, sync: bool = True) -> None:
        """
        Performs a single optimization step for the given layer.

        Args:
            layer (Layerable): The layer to update.
            update (bool): Gradients where updated.
            sync (bool): Syncronize with other clients.

        """
        if not layer.grad_vars or not update:
            return

        for w_, dw_ in layer.grad_vars.items():
            w, dw = getattr(layer, w_), getattr(layer, dw_)
            velocity: np.ndarray = self.context[layer.id][f"velocity_{w_}"]  # pyright: ignore[reportAssignmentType]
            temp_v_dw: np.ndarray = self.context[layer.id][f"temp_v_{w_}"]  # pyright: ignore[reportAssignmentType]
            w: np.ndarray
            dw: np.ndarray

            if (w is not None and dw is not None) and not (
                self.are_all_zeros(velocity) and self.are_all_zeros(w) and self.are_all_zeros(dw)
            ):
                # NOTE: The operations are unrolled in order to reduce the memory consumed
                # by intermediate copies of the variables during the operations.

                if self.decay != 0:
                    # dw += self.decay * w
                    np.multiply(self.decay, w, dtype=self.model.dtype, out=temp_v_dw)
                    np.add(temp_v_dw, dw, out=dw)
                # else: dw = dw

                if self.momentum != 0:
                    # velocity = self.momentum * velocity + dw
                    np.multiply(velocity, self.momentum, dtype=self.model.dtype, out=velocity)
                    np.add(velocity, dw, out=velocity, dtype=self.model.dtype)

                    if self.nesterov:
                        # dw = (dw + self.momentum * velocity)
                        np.multiply(velocity, self.momentum, dtype=self.model.dtype, out=temp_v_dw)
                        np.add(temp_v_dw, dw, dtype=self.model.dtype, out=dw)
                    else:
                        dw[:] = velocity

                # w -= self.learning_rate * dw
                np.multiply(dw, self.learning_rate, dtype=self.model.dtype, out=dw)
                np.subtract(w, dw, dtype=self.model.dtype, out=w)
            # else: continue
