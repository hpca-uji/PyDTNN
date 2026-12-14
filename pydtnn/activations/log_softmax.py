"""Log activation module for PyDTNN."""

import logging

from pydtnn.activations.abstract.activation import Activation
from pydtnn.activations.softmax import Softmax
from pydtnn.utils.constants import Array

__all__ = ("LogSoftmax",)

logger = logging.getLogger(__name__)


class LogSoftmax[T: Array](Softmax[T], Activation[T]):
    """LogSoftmax activation function implementation."""
