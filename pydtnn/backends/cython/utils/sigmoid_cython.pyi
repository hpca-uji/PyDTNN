"""Cython-accelerated sigmoid activation function implementations for PyDTNN."""

from pydtnn.backends.cython.utils.base import NDArray1, NDType

__all__ = (
    "sigmoid_bwd_cython",
    "sigmoid_fwd_cython",
)

def sigmoid_fwd_cython[T: NDType](x: NDArray1[T], y: NDArray1[T]) -> None:
    """
    Computes the forward pass of the sigmoid activation function.

    Args:
        x (npDT_1Dims): 1-dimensional input's array.
        y (npDT_1Dims): 1-dimensional array where the ouput is stored
    Returns:
        Nothing. The output is stored in "y".

    """

def sigmoid_bwd_cython[T: NDType](dy: NDArray1[T], y: NDArray1[T], dx: NDArray1[T]) -> None:
    """
    Computes the backward pass of the sigmoid activation function.

    Args:
        dy (npDT_1Dims): 1-dimensional backward input's array.
        y (npDT_1Dims): 1-dimensional forward output's array.
        dx (npDT_1Dims): 1-dimensional array where the output will be stored.

    Returns:
        Nothing. The output is stored in "dx".

    """
