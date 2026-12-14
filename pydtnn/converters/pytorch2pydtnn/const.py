"""Common utilities and mapping functions for converting PyTorch models to PyDTNN."""

__all__ = (
    "ADD",
    "ADP_AVG_POOL",
    "ARGS_SEPARATOR",
    "ARGUMENTS",
    "CAT",
    "CONCAT",
    "EQUIVALENT_LAYERS",
    "FLATTEN",
    "LAYERS",
    "LOG_SIGMOID",
    "LOG_SOFTMAX",
    "OPERATION_VAR",
    "PARAMETERS",
    "PYTORCH_OUTPUT_SIZE",
    "RELU",
    "REMOVE_WIGHTS_DIMENSIONS",
    "SHAPE",
    "SIGMOID",
    "SOFTMAX",
    "SPECIAL_CASES",
    "TANH",
    "TRANSPOSE_WEIGHTS_LAYERS",
)

ARGUMENTS = "arguments"
SHAPE = "shape"
PARAMETERS = "parameters"
LAYERS = "layers"
EQUIVALENT_LAYERS = "equivalent_layers"
OPERATION_VAR = "operation_var"
TRANSPOSE_WEIGHTS_LAYERS = ["Linear"]  # There are layers that put the weights in the correct order. These layers doesn't do it.
REMOVE_WIGHTS_DIMENSIONS = [("Conv2d", (0))]  # Name of the layer, tuple of dimensions/axis to remove.

RELU = "relu"
ADP_AVG_POOL = "adaptive_avg_pool2d"

ADD = "add"
CONCAT = "concat"
CAT = "cat"
FLATTEN = "flatten"
TANH = "tanh"
SOFTMAX = "softmax"
SIGMOID = "sigmoid"
LOG_SIGMOID = "logsigmoid"
LOG_SOFTMAX = "log_softmax"

ARGS_SEPARATOR = ","
PYTORCH_OUTPUT_SIZE = "output_size"

SPECIAL_CASES = ["torchvision_models_googlenet_GoogLeNetOutputs"]
