"""Cython-accelerated adaptive average pooling utilities for NHWC tensor layouts."""

from pydtnn.backends.cython.utils.base import NDArray4, NDType

__all__ = (
    "adaptive_avg_pooling_bwd_nhwc_cython",
    "adaptive_avg_pooling_fwd_nhwc_cython",
)

def adaptive_avg_pooling_fwd_nhwc_cython[T: NDType](x: NDArray4[T], pooled_x: NDArray4[T]) -> None:
    """
    Performs forward adaptive average pooling on NHWC input data.

    Args:
        x (npDT_4Dims): data input.
        pooled_x (npDT_4Dims): ndarray where the output will be stored.

    Returns:
        Nothing; the return is stored in "dx".

    """

def adaptive_avg_pooling_bwd_nhwc_cython[T: NDType](dx: NDArray4[T], dy: NDArray4[T]) -> None:
    """
    Performs backward adaptive average pooling on NHWC input data.

    Args:
        dx (npDT_4Dims): ndarray where the output will be stored.
        dy (npDT_4Dims): data input.

    Returns:
        Nothing; the return is stored in "dx".

    """
