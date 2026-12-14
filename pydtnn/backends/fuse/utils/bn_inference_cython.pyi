"""Cython-accelerated batch normalization inference utilities for PyDTNN."""

from pydtnn.backends.cython.utils.base import NDArray1, NDArray2, NDType

# TODO: Missing `bn_inference_nchw_cython`

__all__ = (
    "bn_inference_cython",
    "bn_relu_inference_cython",
)

def bn_inference_cython[T: NDType](
    x: NDArray2[T],
    y: NDArray2[T],
    running_mean: NDArray1[T],
    std: NDArray1[T],
    gamma: NDArray1[T],
    beta: NDArray1[T],
) -> None:
    """
    Performs batch normalization inference on 2D input data using Cython.

    Args:
        x (npDT_2Dims): The 2 dimensional input's ndarray.
        y (npDT_2Dims): The 2 dimensional outputs's ndarray.
        running_mean (npDT_1Dims): The 1 dimensions ndarray that stores the running mean.
        std (npDT_1Dims): The input's 1 dimensions thtat stores the standard deviation
        gamma (npDT_1Dims): The input's 1 dimensions ndarray the gamma's values
        beta (npDT_1Dims): The input's 1 dimensions ndarray the beta's values

    Returns:
        Nothing. The output is stored in "y".

    """

def bn_relu_inference_cython[T: NDType](
    x: NDArray2[T],
    y: NDArray2[T],
    running_mean: NDArray1[T],
    inv_std: NDArray1[T],
    gamma: NDArray1[T],
    beta: NDArray1[T],
) -> None:
    """
    Performs fused batch normalization and ReLU activation inference on 2D input data using Cython.

    Args:
        x (npDT_2Dims): The 2 dimensional input's ndarray.
        y (npDT_2Dims): The 2 dimensional output's ndarray.
        running_mean (npDT_1Dims): The 1 dimensions ndarray that stores the running mean.
        inv_std (npDT_1Dims): The input's 1 dimensions thtat stores the inverse standard deviation
        gamma (npDT_1Dims): The input's 1 dimensions ndarray the gamma's values
        beta (npDT_1Dims): The input's 1 dimensions ndarray the beta's values

    Returns:
        Nothing. The output will be stored in `y`.

    """
