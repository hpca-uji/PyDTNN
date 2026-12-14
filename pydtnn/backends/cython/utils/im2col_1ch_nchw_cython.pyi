"""Cython-accelerated image-to-column and column-to-image utilities for NCHW format."""

from pydtnn.backends.cython.utils.base import NDArray2, NDArray4, NDType

__all__ = (
    "col2im_1ch_nchw_cython",
    "im2col_1ch_nchw_cython",
)

def im2col_1ch_nchw_cython[T: NDType](
    x: NDArray4[T],
    cols: NDArray2[T],
    kh: int,
    kw: int,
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
    Perform im2col transformation for a single channel NCHW input using Cython.

    Args:
        x (npDT_4Dims): The 4 dimensional array (the image).
        cols (npDT_2Dims): The 2 dimensional array where the image as columns is stored.
        kh (int): Kernel's heigth.
        kw (int): Kernel's width.
        ho (int): Output's heigth.
        wo (int): Output's width.
        vpadding (int): vertical padding value.
        hpadding (int): horizontal padding value.
        vstride (int): vertical stride value.
        hstride (int): horizontal stride value.
        vdilation (int): vertical dilation value.
        hdilation (int): horizontal dilation value.

    Returns:
        Nothing, it is stored in `cols`.

    """

def col2im_1ch_nchw_cython[T: NDType](
    cols: NDArray2[T],
    x: NDArray4[T],
    n: int,
    h: int,
    w: int,
    c: int,
    kh: int,
    kw: int,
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
    Perform col2im transformation for a single channel NCHW output using Cython.

    Args:
        cols (npDT_2Dims): The 2 dimensional array.
        x (npDT_4Dims): The 4 dimensional array where the output image is stored.
        n (int): Batch size.
        h (int): Input height.
        w (int): Input width.
        c (int): Number of channels.
        kh (int): Kernel's heigth.
        kw (int): Kernel's width.
        ho (int): Output's heigth.
        wo (int): Output's width.
        vpadding (int): vertical padding value.
        hpadding (int): horizontal padding value.
        vstride (int): vertical stride value.
        hstride (int): horizontal stride value.
        vdilation (int): vertical dilation value.
        hdilation (int): horizontal dilation value.

    Returns:
        Nothing, it is stored in `x`.

    """
