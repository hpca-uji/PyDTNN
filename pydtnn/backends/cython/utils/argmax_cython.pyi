"""Cython-accelerated argmax utility functions for PyDTNN."""

import numpy as _np

from pydtnn.backends.cython.utils.base import NDArray1, NDArray2, NDType

__all__ = ("argmax_cython",)

def argmax_cython[T: NDType](
    x: NDArray2[T],
    maxv: NDArray1[T],
    amax: NDArray1[_np.int32],
    rng: NDArray1[_np.int32],
    axis: int = 0,
) -> tuple[NDArray1[_np.int32], NDArray1[_np.int32]]:
    """
    Computes the argmax of a 2D array along a specified axis using Cython.

    Args:
        x (npDT_2Dims): A view 2 dimensional inptu's ndarray.
        maxv (npDT_1Dims): A view to a ndarray of one of the npDT's types where the max values' will be stored.
        amax (np.ndarray[tuple[int], np.int32]): view to a ndarray of type np.int32 where the arg max values' will be stored.
        rng (np.ndarray[tuple[int], np.int32]): view to a ndarray of type np.int32 where some outputs will be stored.
        axis (int): The axis where the argmax will be performed. Can be 0 or 1. Default: 0.

    Returns:
        Explicit: tuple[np.ndarray, np.ndarray]: a tuple
            formed by: [T: npDT](amax, rng) if axis is 0,
            or [T: npDT](rng, amax) if not.

        Implicit: maxv.

    """
