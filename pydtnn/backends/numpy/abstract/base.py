"""Module providing the base class for NumPy-based backends in PyDTNN."""

from typing import TYPE_CHECKING

from pydtnn.abstract.base import Base
from pydtnn.libs import numpy as np

__all__ = ("BaseNumpy",)

if TYPE_CHECKING:
    import numpy as np  # noqa: TC004 (override typing)


class BaseNumpy(Base[np.ndarray]):
    """Abstract base class for all NumPy-backed components in the framework."""
