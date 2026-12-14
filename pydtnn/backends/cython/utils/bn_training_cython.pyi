"""Cython-accelerated batch normalization training utilities for PyDTNN."""

from pydtnn.backends.cython.utils.base import NDArray1, NDArray2, NDType

__all__ = (
    "bn_training_bwd_cython",
    "bn_training_fwd_cython",
)

def bn_training_fwd_cython[T: NDType](
    x: NDArray2[T],
    y: NDArray2[T],
    xn: NDArray2[T],
    std: NDArray1[T],
    gamma: NDArray1[T],
    beta: NDArray1[T],
    mean: NDArray1[T],
    var: NDArray1[T],
    eps: float,
) -> None:
    """
    Performs the forward pass of batch normalization using Cython.

    Args:
        x (npDT_2Dims): The input.
        y (npDT_2Dims): 2-dimensional ndarray where the output is stored.
        xn (npDT_2Dims): 2-dimensional ndarray where the mean of x is stored.
        std (npDT_1Dims): 2-dimensional ndarray where the standard deviation of x is stored.
        gamma (npDT_1Dims): batch normalization gamma.
        beta (npDT_1Dims): batch normalization beta.
        mean (npDT_1Dims): input means.
        var (npDT_1Dims): input variances.
        eps (float): epsilon.

    Returns:
        out: Nothing. The output is stored in `y`, `xn` and `std`.

    Note:
        It's never used.

    """

def bn_training_bwd_cython[T: NDType](
    dx: NDArray2[T],
    dy: NDArray2[T],
    xn: NDArray2[T],
    std: NDArray1[T],
    gamma: NDArray1[T],
    dgamma: NDArray1[T],
    dbeta: NDArray1[T],
) -> None:
    """
    Performs the backward pass of batch normalization using Cython.

    Args:
        dx (npDT_2Dims): The 2 dimensional array that contains the gradient of the input forward's (that is the output).
        dy (npDT_2Dims): The 2 dimensional array that contains the gradient of the backward's input.
        xn (npDT_2Dims): The 2 dimensional array that contains the normalized input's value.
        std (npDT_1Dims): The 1 dimensions ndarray that stores the standard deviation
        gamma (npDT_1Dims): The input's 1 dimensions thtat stores the gamma's values
        dgamma (npDT_1Dims): The input's 1 dimensions ndarray the gradient of the gamma's values
        dbeta (npDT_1Dims): The input's 1 dimensions ndarray the  gradient of the beta's values

    Returns:
        Nothing. The output will be stored in "dx".

    """
