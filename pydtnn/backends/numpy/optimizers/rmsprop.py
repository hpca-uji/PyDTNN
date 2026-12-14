"""RMSProp optimizer implementation for NumPy backend."""

import logging
import math
from typing import TYPE_CHECKING

from pydtnn.abstract.layerable import Layerable
from pydtnn.backends.numpy.optimizers.abstract.optimizer import OptimizerNumpy
from pydtnn.libs import numpy as np
from pydtnn.optimizers.rmsprop import RMSProp

__all__ = ("RMSPropNumpy",)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import numpy as np  # noqa: TC004 (override typing)


class RMSPropNumpy(RMSProp[np.ndarray], OptimizerNumpy):
    """RMSProp optimizer implementation using NumPy arrays."""

    def _model_init(self, layers: list[Layerable[np.ndarray]]) -> None:
        """Initialize optimizer state for each layer."""
        super()._model_init(layers)  # pyright: ignore[reportArgumentType]

        temp_memory_size = []

        for layer in layers:
            if not layer.grad_vars:
                continue

            list_grad_vars = list(layer.grad_vars.keys())
            self.context[layer.id] = {}
            tmp_memory_used_layer = 0

            for w_ in list_grad_vars:
                w: np.ndarray = getattr(layer, w_)
                cache = np.zeros(w.shape, dtype=layer.model.dtype)
                temp = None
                self.memory_used += cache.nbytes

                tmp_memory_used_layer += int(math.prod(w.shape)) * self.model.dtype.itemsize
                # NOTE: int(math.prod(w.shape)): temp_.nbytes = w.nbytes

                self.context[layer.id][f"cache_{w_}"] = cache
                self.context[layer.id][f"temp_{w_}"] = temp  # pyright: ignore[reportArgumentType]

            temp_memory_size.append(tmp_memory_used_layer)

        self.tmp_memory_used += self.model.memory_cls._total(*temp_memory_size)
        self.memory_used += self.tmp_memory_used

    def _post_init(self) -> None:
        """Finalize memory allocation for temporary buffers."""
        super()._post_init()
        for layer_id in self.context:
            with self.model.memory:
                for key in self.context[layer_id]:
                    if "temp_" in key:
                        w_ = key.split("temp_")[-1]
                        w_shape = self.context[layer_id][f"cache_{w_}"].shape  # pyright: ignore[reportAttributeAccessIssue]
                        w_shape = self.context[layer_id][key] = self.model.memory.ndarray(w_shape, dtype=self.model.dtype)

    def update(self, layer: Layerable[np.ndarray], update: bool = True, sync: bool = True) -> None:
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
            cache: np.ndarray = self.context[layer.id][f"cache_{w_}"]  # pyright: ignore[reportAssignmentType]
            temp: np.ndarray = self.context[layer.id][f"temp_{w_}"]  # pyright: ignore[reportAssignmentType]
            w: np.ndarray
            dw: np.ndarray

            if not (self.are_all_zeros(w) and self.are_all_zeros(dw) and self.are_all_zeros(cache)):
                # NOTE: The operations are unrolled in order to reduce the memory consumed
                # by intermediate copies of the variables during the operations.

                # cache = self.rho * cache + (1 - self.rho) * dw ** 2
                np.multiply(cache, self.rho, dtype=self.model.dtype, out=cache)
                np.power(dw, 2, dtype=self.model.dtype, out=temp)
                np.multiply(temp, (1 - self.rho), dtype=self.model.dtype, out=temp)
                np.add(cache, temp, dtype=self.model.dtype, out=cache)

                # w -= self.learning_rate * (self.decay * w + (dw / np.sqrt(cache + self.epsilon))) ==>
                # w -= (self.learning_rate * self.decay) * w + self.learning_rate * (dw /
                # np.sqrt(cache + self.epsilon)))

                # w -= (self.learning_rate * self.decay) * w
                np.multiply((self.learning_rate * self.decay), w, dtype=self.model.dtype, out=temp)
                np.subtract(w, temp, dtype=self.model.dtype, out=w)

                # w -= self.learning_rate * (dw / np.sqrt(cache + self.epsilon)))
                np.add(cache, self.epsilon, dtype=self.model.dtype, out=temp)
                np.sqrt(temp, dtype=self.model.dtype, out=temp)
                np.divide(dw, temp, dtype=self.model.dtype, out=temp)
                np.multiply(temp, self.learning_rate, dtype=self.model.dtype, out=temp)
                np.subtract(w, temp, dtype=self.model.dtype, out=w)
            # else: continue
