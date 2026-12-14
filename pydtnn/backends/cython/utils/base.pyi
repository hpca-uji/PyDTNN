"""Utility type definitions for Cython-based backends in PyDTNN."""

import numpy as _np

__all__ = (
    "NDArray1",
    "NDArray2",
    "NDArray3",
    "NDArray4",
    "NDType",
)

type NDType = _np.int8 | _np.float32 | _np.float64
type NDArray4[T: _np.number] = _np.ndarray[tuple[int, int, int, int], _np.dtype[T]]
type NDArray3[T: _np.number] = _np.ndarray[tuple[int, int, int], _np.dtype[T]]
type NDArray2[T: _np.number] = _np.ndarray[tuple[int, int], _np.dtype[T]]
type NDArray1[T: _np.number] = _np.ndarray[tuple[int], _np.dtype[T]]
