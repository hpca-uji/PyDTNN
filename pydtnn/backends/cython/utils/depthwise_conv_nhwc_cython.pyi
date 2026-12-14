"""Cython-accelerated depthwise convolution utilities for NHWC data layout."""

from pydtnn.backends.cython.utils.base import NDArray3, NDArray4, NDType

__all__ = (
    "depthwise_conv_backward_nhwc_cython",
    "depthwise_conv_nhwc_cython",
)

def depthwise_conv_nhwc_cython[T: NDType](
    x: NDArray4[T],
    k: NDArray3[T],
    res: NDArray4[T],
    ho: int,
    wo: int,
    vpadding: int,
    hpadding: int,
    vstride: int,
    hstride: int,
    vdilation: int,
    hdilation: int,
) -> None:
    """
    Performs a depthwise convolution in NHWC format using Cython.

    Args:
        x (npDT_4Dims): The 4 dimensional input's ndarray.
        k (npDT_3Dims): The 3dimensions ndarray that contains the kernel.
        res (npDT_4Dims): The 4 dimensional output's ndarray. Must be filled with zeros.
        ho: (int): Output's height value.
        wo: (int): Output's width value.
        vpadding (int): vertical padding value.
        hpadding (int): horizontal padding value.
        vstride (int): vertical stride value.
        hstride (int): horizontal stride value.
        vdilation (int): vertical dilation value.
        hdilation (int): horizontal dilation value.

    Returns:
        Nothing. The value is stored in `res`.

    """

def depthwise_conv_backward_nhwc_cython[T: NDType](
    dy: NDArray4[T],
    x: NDArray4[T],
    k: NDArray3[T],
    dx: NDArray4[T],
    dw: NDArray3[T],
    vpadding: int,
    hpadding: int,
    vstride: int,
    hstride: int,
    vdilation: int,
    hdilation: int,
) -> None:
    """
    Computes the gradients for depthwise convolution in NHWC format using Cython.

    Args:
        dy (npDT_4Dims): The 4 dimensional array that contains the gradient of the backward's input.
        x (npDT_4Dims): The 4 dimensional array that contains the input forward's.
        k (npDT_3Dims): The 3 dimensional array that contains the kernel.
        dx (npDT_4Dims): The 4 dimensional array that contains the input forward's gradient. Must be filled with zeros.
        dw (npDT_3Dims): The 3 dimensional array that contains the kernel's gradient
        vpadding (int): vertical padding value.
        hpadding (int): horizontal padding value.
        vstride (int): vertical stride value.
        hstride (int): horizontal stride value.
        vdilation (int): vertical dilation value.
        hdilation (int): horizontal dilation value.

    Returns:
        Nothing. The outputs are stored in `dx` and `dw`.

    """
