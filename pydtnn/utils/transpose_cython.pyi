"""Cython-accelerated transposition utilities for PyDTNN."""

from pydtnn.backends.cython.utils.base import _npDT, _npDT_4Dims

__all__ = (
    "transpose_0231_ijk_cython",
    "transpose_0231_ikj_cython",
    "transpose_0312_ijk_cython",
    "transpose_0312_ikj_cython",
    "transpose_1023_ijk_cython",
    "transpose_1023_jik_cython",
)

def transpose_0231_ikj_cython[T: _npDT](
    original: _npDT_4Dims[T], transposed: _npDT_4Dims[T]
) -> None:
    """
    Transposes a 4D matrix from (0,1,2,3) to (0,2,3,1).

    This is equivalent to transpose a 3D matrix 0x1x2·3 to 0x2·3x1

    Args:
        original (npDT_3Dims): The original matrix.
        transposed (npDT_3Dims): The matrix to transpose.

    Returns:
        Nothing. The output is stored in "transposed"

    """

def transpose_0231_ijk_cython[T: _npDT](
    original: _npDT_4Dims[T], transposed: _npDT_4Dims[T]
) -> None:
    """
    Transposes a 4D matrix from (0,1,2,3) to (0,2,3,1).

    This is equivalent to transpose a 3D matrix 0x1x2·3 to 0x2·3x1

    Args:
        original (npDT_3Dims): The original matrix.
        transposed (npDT_3Dims): The matrix to transpose.

    Returns:
        Nothing. The output is stored in "transposed"

    """

def transpose_0312_ikj_cython[T: _npDT](
    original: _npDT_4Dims[T], transposed: _npDT_4Dims[T]
) -> None:
    """
    Transposes a 4D matrix from (0,1,2,3) to (0,3,1,2).

    This is equivalent to transpose a 3D matrix 0x1·2x3 to 0x3x1·2

    Args:
        original (npDT_3Dims): The original matrix.
        transposed (npDT_3Dims): The matrix to transpose.

    Returns:
        Nothing. The output is stored in "transposed"

    """

def transpose_0312_ijk_cython[T: _npDT](
    original: _npDT_4Dims[T], transposed: _npDT_4Dims[T]
) -> None:
    """
    Transposes a 4D matrix from (0,1,2,3) to (0,3,1,2).

    This is equivalent to transpose a 3D matrix 0x1·2x3 to 0x3x1·2

    Args:
        original (npDT_3Dims): The original matrix.
        transposed (npDT_3Dims): The matrix to transpose.

    Returns:
        Nothing. The output is stored in "transposed"

    """

def transpose_1023_jik_cython[T: _npDT](
    original: _npDT_4Dims[T], transposed: _npDT_4Dims[T]
) -> None:
    """
    Transposes a 4D matrix from (0,1,2,3) to (1,0,2,3).

    This is equivalent to transpose a 3D matrix 0x1x2·3 to 1x0x2·3

    Args:
        original (npDT_3Dims): The original matrix.
        transposed (npDT_3Dims): The matrix to transpose.

    Returns:
        Nothing. The output is stored in "transposed"

    """

def transpose_1023_ijk_cython[T: _npDT](
    original: _npDT_4Dims[T], transposed: _npDT_4Dims[T]
) -> None:
    """
    Transposes a 4D matrix from (0,1,2,3) to (0,2,3,1).

    This is equivalent to transpose a 3D matrix 0x1x2·3 to 1x0x2·3

    Args:
        original (npDT_3Dims): The original matrix.
        transposed (npDT_3Dims): The matrix to transpose.

    Returns:
        Nothing. The output is stored in "transposed"

    """
