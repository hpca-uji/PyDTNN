"""Module for converting PyTorch Dropout layers to PyDTNN Dropout layers."""

# In this file must be implemented only the translation of PyTorch Dropout
# layers to its PyDTNN equivalent.

from typing import Any

from pydtnn.converters.pytorch2pydtnn import const, utils
from pydtnn.layers.dropout import Dropout as Dropout_PyDTNN

__all__ = ("Dropout",)


def Dropout(args: dict[str, Any]) -> Dropout_PyDTNN:
    """
    Converts a PyTorch Dropout layer configuration to a PyDTNN Dropout layer.

    Args:
        args: A dictionary containing the PyTorch layer configuration.

    Returns:
        An instance of the PyDTNN Dropout layer.

    """
    # https://pytorch.org/docs/stable/generated/torch.nn.Dropout.html#torch.nn.Dropout

    # PyTorch attributes:
    # Not used: inplace: Bool
    pytorch_p = "p"
    torch_dict_keys = [pytorch_p]

    # PyDTNN attributes:
    pdytnn_rate = "rate"
    pydtnn_dict_keys = [pdytnn_rate]

    layer_args = utils.prepare_pydtnn_arguments(
        arguments=args[const.ARGUMENTS],
        torch_dict_keys=torch_dict_keys,
        pydtnn_dict_keys=pydtnn_dict_keys,
    )

    if const.SHAPE in args:
        layer_args[const.SHAPE] = args[const.SHAPE][const.SHAPE]

    return Dropout_PyDTNN(**layer_args)
