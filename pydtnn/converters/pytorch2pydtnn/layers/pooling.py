"""Module for converting PyTorch pooling layers to PyDTNN equivalent layers."""

from typing import Any

from pydtnn.converters.pytorch2pydtnn import const, utils
from pydtnn.layers.adaptive_average_pool_2d import AdaptiveAveragePool2D
from pydtnn.layers.average_pool_2d import AveragePool2D
from pydtnn.layers.max_pool_2d import MaxPool2D

__all__ = (
    "AdaptiveAvgPool2d",
    "AvgPool2d",
    "MaxPool2d",
)

# ---- CONSTANTS ----

# PyTorch:
PYTORCH_KERNEL_SIZE = "kernel_size"  # INT or Tuple[INT, INT]
PYTORCH_STRIDE = "stride"  # INT or Tuple[INT, INT]
PYTORCH_PADDING = "padding"  # INT or Tuple[INT, INT]
PYTORCH_DILATION = "dilation"  # INT

# PyDTNN:
PYDTNN_POOL_SHAPE = "pool_shape"
PYDTNN_STRIDE = "stride"
PYDTNN_PADDING = "padding"
PYDTNN_DILATION = "dilation"


def MaxPool2d(args: dict[str, Any]) -> MaxPool2D:
    """
    Converts a PyTorch MaxPool2d layer configuration to a PyDTNN MaxPool2D layer.

    Args:
        args: Dictionary containing layer configuration arguments.

    Returns:
        An instance of pydtnn.layers.max_pool_2d.MaxPool2D.

    """
    # https://pytorch.org/docs/stable/generated/torch.nn.MaxPool2d.html#torch.nn.MaxPool2d

    # PyTorch attributes:
    # Not used: return_indices, ceil_mode
    torch_dict_keys = [PYTORCH_KERNEL_SIZE, PYTORCH_STRIDE, PYTORCH_PADDING, PYTORCH_DILATION]

    # PyDTNN attributes:
    pydtnn_dict_keys = [PYDTNN_POOL_SHAPE, PYDTNN_STRIDE, PYDTNN_PADDING, PYDTNN_DILATION]

    layer_args = utils.prepare_pydtnn_arguments(
        arguments=args[const.ARGUMENTS],
        torch_dict_keys=torch_dict_keys,
        pydtnn_dict_keys=pydtnn_dict_keys,
    )

    if PYDTNN_POOL_SHAPE in layer_args:
        pool_shape = layer_args[PYDTNN_POOL_SHAPE]
        if isinstance(pool_shape, int):
            layer_args[PYDTNN_POOL_SHAPE] = (pool_shape, pool_shape)
        # else: It must be a Tuple[int, int], so it's okay
    # else: Nothing special
    if const.SHAPE in args:
        layer_args[const.SHAPE] = args[const.SHAPE][const.SHAPE]

    return MaxPool2D(**layer_args)


def AvgPool2d(args: dict[str, Any]) -> AveragePool2D:
    """
    Converts a PyTorch AvgPool2d layer configuration to a PyDTNN AveragePool2D layer.

    Args:
        args: Dictionary containing layer configuration arguments.

    Returns:
        An instance of pydtnn.layers.average_pool_2d.AveragePool2D.

    """
    # https://pytorch.org/docs/stable/generated/torch.nn.AvgPool2d.html#torch.nn.AvgPool2d

    # PyTorch attributes:
    # Not used: ceil_mode, count_include_pad, divisor_override
    torch_dict_keys = [PYTORCH_KERNEL_SIZE, PYTORCH_STRIDE, PYTORCH_PADDING, PYTORCH_DILATION]

    # PyDTNN attributes:
    pydtnn_dict_keys = [PYDTNN_POOL_SHAPE, PYDTNN_STRIDE, PYDTNN_PADDING, PYDTNN_DILATION]

    layer_args = utils.prepare_pydtnn_arguments(
        arguments=args[const.ARGUMENTS],
        torch_dict_keys=torch_dict_keys,
        pydtnn_dict_keys=pydtnn_dict_keys,
    )

    if PYDTNN_POOL_SHAPE in layer_args:
        pool_shape = layer_args[PYDTNN_POOL_SHAPE]
        if isinstance(pool_shape, int):
            layer_args[PYDTNN_POOL_SHAPE] = (pool_shape, pool_shape)
        # else: It must be a Tuple[int, int], so it's okay

    if const.SHAPE in args:
        layer_args[const.SHAPE] = args[const.SHAPE][const.SHAPE]

    return AveragePool2D(**layer_args)


def AdaptiveAvgPool2d(args: dict[str, Any]) -> AdaptiveAveragePool2D:
    """
    Converts a PyTorch AdaptiveAvgPool2d layer configuration to a PyDTNN AdaptiveAveragePool2D layer.

    Args:
        args: Dictionary containing layer configuration arguments.

    Returns:
        An instance of pydtnn.layers.adaptive_average_pool_2d.AdaptiveAveragePool2D.

    """
    # https://pytorch.org/docs/stable/generated/torch.nn.AdaptiveAvgPool2d.html#torch.nn.AdaptiveAvgPool2d
    # from torch.nn import AdaptiveAvgPool2d

    arguments = args[const.ARGUMENTS]
    output_shape = arguments.get(const.PYTORCH_OUTPUT_SIZE, None)
    shape = args[const.SHAPE][const.SHAPE] if const.SHAPE in args else ()

    return AdaptiveAveragePool2D(output_shape=output_shape, shape=shape)
