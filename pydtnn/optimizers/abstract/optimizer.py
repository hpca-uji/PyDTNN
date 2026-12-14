"""
Optimizer module for PyDTNN.

This module provides the base class for all optimization algorithms and a utility
function to dynamically select optimizers by name.
"""

import logging

from pydtnn.abstract.base import Base
from pydtnn.abstract.layerable import Layerable
from pydtnn.utils.constants import Array

__all__ = ("Optimizer",)

logger = logging.getLogger(__name__)


class Optimizer[T: Array](Base[T]):
    """
    Optimizer abstract base class for updating model parameters.

    Attributes:
        learning_rate (float): The step size used for parameter updates.
        context (dict): Internal state storage for optimizer-specific parameters.

    """

    def __init__(self, learning_rate: float = 1e-2) -> None:
        """
        Initializes the optimizer with a learning rate.

        Args:
            learning_rate (float): The learning rate for the optimizer.

        """
        super().__init__()
        self.learning_rate: float = learning_rate
        self.context = dict[int, dict[str, int | T]]()

    def _model_init(self, layers: list[Layerable[T]]) -> None:
        """
        Initializes the optimizer with the model layers.

        Args:
            layers (list[Layerable[T]]): List of layers to be optimized.

        """
        super()._model_init()
        self.layers = layers

    def update(self, layer: Layerable[T], update: bool = True, sync: bool = True) -> None:
        """
        Updates the parameters of the given layer.

        Args:
            layer (Layerable): The layer to update.
            update (bool): Gradients where updated.
            sync (bool): Syncronize with other clients.

        Raises:
            NotImplementedError: If the method is not implemented by the subclass.

        """
        raise NotImplementedError("method update of an Optimizer's child class is not implemented")
