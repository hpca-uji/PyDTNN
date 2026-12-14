#!/usr/bin/env python3
"""Test suite for PyDTNN layers and activation functions."""

from time import time

import numpy as np

from pydtnn.layers.abstract.layer import Layer
from pydtnn.layers.addition_block import AdditionBlock
from pydtnn.layers.batch_normalization import BatchNormalization
from pydtnn.layers.concatenation_block import ConcatenationBlock
from pydtnn.layers.conv_2d import Conv2D
from pydtnn.layers.conv_2d_depthwise import Conv2DDepthwise
from pydtnn.layers.conv_2d_pointwise import Conv2DPointwise
from pydtnn.layers.flatten import Flatten
from pydtnn.layers.identity import Identity
from pydtnn.model import Model
from pydtnn.model.base import ModelMode
from pydtnn.optimizers.abstract.optimizer import Optimizer
from pydtnn.optimizers.sgd import SGD
from pydtnn.utils import rand
from pydtnn.utils.tensor import TensorFormat
from pydtnn.utils.tensor_array import FormatType, MemoryType, TensorArray

# setting random seed
SEED = 1234
rand.seed(SEED)

N = 100
C = 3
H = 524
W = 524
FORMAT = TensorFormat.NHWC
SHAPE = (C, H, W) if FORMAT == TensorFormat.NCHW else (H, W, C)
NUM_REPETITIONS = 10

KWARGS = {
    "model_name": None,
    # "dataset": None,
    # "dataset_name": None,
    "evaluate_only": True,
    "parallel": "data",
    "tensor_format": FORMAT,  # "NCHW" # "NHWC",
    "loss_func": "negative_likelihood",
    "use_cudnn": False,  # False, #True,
    "omm": None,
    "dtype": np.dtype(np.float32),
    "tracing": False,
    "tracer_output": "",
    "batch_size": N,
}

ignore_model = Model(**KWARGS)

list_layers: list[tuple[str, Layer]] = [
    # ("AdaptiveAveragePool2D",AdaptiveAveragePool2D(output_shape=(3, 3))), # Not in older versions
    # ("AveragePool2D",AveragePool2D()),
    # ("BatchNormalization",BatchNormalization()),
    ("Conv2D_STANDARD", Conv2D()),
    ("Conv2D_DEPTHWISE", Conv2DDepthwise()),
    ("Conv2D_POINTWISE", Conv2DPointwise()),
    # ("Dropout",Dropout()),
    # ("FC",FC()),
    # ("Flatten",Flatten()),
    # ("MaxPool2D",MaxPool2D()),
    # ("BatchNormalizationRelu",BatchNormalizationRelu()),
]
list_activations: list[tuple[str, Layer]] = [
    # ("Sigmoid", Sigmoid()),
    # ("Relu", Relu()),
    # ("Relu6", Relu6()), # Not in older versions.
    # ("LeakyRelu", LeakyRelu()), # Not in older versions.
    # ("Tanh", Tanh()),
    # ("Arctanh", Arctanh()),
    # ("LogSigmoid", LogSigmoid()),
    # ("Softmax", Softmax())
]

# list_optimizers = [Adam(), Nadam(), RMSProp(), SGD()]
addition_test_layers = (
    "AdditionBlock",
    AdditionBlock([[Conv2D(), BatchNormalization()], [Conv2D()]]),
)
concatenation_test_layers = (
    "ConcatenationBlock",
    ConcatenationBlock([[Conv2D(), BatchNormalization()], [Conv2D()]]),
)

dict_test: dict[str, list[tuple[str, Layer]]] = {
    "Layers": list_layers,
    "Activations": list_activations,
}


def test_keras(_x: np.ndarray) -> None:
    """Performs a basic forward pass test on a Keras-like model structure."""

    model = Model(**KWARGS)
    model.add(Identity(SHAPE))
    model.add(Conv2D(nfilters=3))
    model.mode = ModelMode.TRAIN
    model._model_init()

    x = np.copy(_x)

    for layer in model.layers:
        x = layer.forward(x)

    print(f"x_pydtnn.max:\t{x.max()}")
    print(f"x_pydtnn.min:\t{x.min()}")

    print(f"x_pydtnn:\n{x}")


def test_layers_activations(_x: np.ndarray, opt: Optimizer) -> None:
    """Benchmarks forward, backward, and weight update passes for registered layers and activations."""
    # Testing Layers and activations:
    for test_name, test in dict_test.items():
        print(f"=====\nTesting {test_name}\n=====")
        for name, test_elem in test:
            print(f"- Testing: {name}")
            model = Model(**KWARGS)
            model.add(Identity(SHAPE))
            if name == "FC":
                model.add(Flatten())
            model.add(test_elem)
            model.mode = ModelMode.TRAIN
            model.optimizer = opt
            model._ensure_runnable()

            x = np.copy(_x)

            if KWARGS["use_gpu"]:
                x = TensorArray.asarray(
                    x,
                    tensor_format=model.tensor_format,
                    mem_type=MemoryType.GLOBAL if model.use_gpudirect else MemoryType.DEVICE,
                    fmt_type=FormatType.TENSOR,
                )

            t_forward = 0.0
            t_backward = 0.0
            t_opt = 0.0

            for i in range(NUM_REPETITIONS):
                if True:
                    # with
                    # memray.Tracker(f"./z_memray/{KWARGS['tensor_format']}/fwd/{name}_{i}.bin",
                    # native_traces=True):

                    t = time()
                    for layer in model.layers:
                        x = layer.forward(x)
                    t_forward += time() - t

                if not KWARGS["use_gpu"]:
                    x = x.copy()

                if True:
                    # with
                    # memray.Tracker(f"./z_memray/{KWARGS['tensor_format']}/bwd/{name}_{i}.bin",
                    # native_traces=True):
                    t = time()
                    for layer in reversed(model.layers):
                        x = layer.backward(x)
                    t_backward += time() - t

                if True:
                    # with
                    # memray.Tracker(f"./z_memray/{KWARGS['tensor_format']}/opt/{name}_{opt.name}_{i}.bin",
                    # native_traces=True):
                    t = time()
                    for layer in reversed(model.layers):
                        layer.update_weights(opt)
                    t_opt += time() - t

            print(f"Forward time mean: {t_forward / NUM_REPETITIONS:2f} s")
            print(f"Backward time mean: {t_backward / NUM_REPETITIONS:2f} s")
            print(f"Optimizer time mean: {t_opt / NUM_REPETITIONS:2f} s")

            print("------------")


def test_add_concat(_x: np.ndarray, opt: Optimizer) -> None:
    """Benchmarks forward, backward, and weight update passes for Addition and Concatenation blocks."""
    # Testing Addition and Concatenation layers
    for test, layer in [addition_test_layers, concatenation_test_layers]:
        print(f"=====\nTesting the: {test}\n=====")
        model = Model(**KWARGS)
        model.add(Identity(SHAPE))
        model.add(layer)
        model.mode = ModelMode.TRAIN
        model._model_init()
        opt._model_init(model.get_all_layers(model.layers))

        x = np.copy(_x)
        t_forward = 0
        t_backward = 0
        t_opt = 0

        if KWARGS["use_gpu"]:
            x = TensorArray.asarray(
                x,
                tensor_format=model.tensor_format,
                mem_type=MemoryType.GLOBAL if model.use_gpudirect else MemoryType.DEVICE,
                fmt_type=FormatType.TENSOR,
            )

        for _ in range(NUM_REPETITIONS):
            if True:
                # with
                # memray.Tracker(f"./z_memray/{KWARGS['tensor_format']}/fwd/{test}_{i}.bin",
                # native_traces=True):

                t = time()
                for layer in model.layers:
                    x = layer.forward(x)
                t_forward += time() - t

            if not KWARGS["use_gpu"]:
                x = x.copy()

            if True:
                # with
                # memray.Tracker(f"./z_memray/{KWARGS['tensor_format']}/bwd/{test}_{i}.bin",
                # native_traces=True):
                t = time()
                for layer in reversed(model.layers):
                    x = layer.backward(x)
                t_backward += time() - t
            if True:
                # with
                # memray.Tracker(f"./z_memray/{KWARGS['tensor_format']}/opt/{test}_{opt.name}_{i}.bin",
                # native_traces=True, ):
                t = time()
                for layer in reversed(model.layers):
                    layer.update_weights(opt)
                t_opt += time() - t

        print(f"Forward time: {t_forward / NUM_REPETITIONS:2f} s")
        print(f"Backward time: {t_backward / NUM_REPETITIONS:2f} s")
        print(f"Optimizer time: {t_opt / NUM_REPETITIONS:2f} s")

        print("------------")


def main() -> None:
    """Entry point for executing layer and activation performance tests."""
    shape = (N, *SHAPE)
    dtype: np.dtype = KWARGS["dtype"]  # pyright: ignore[reportAssignmentType]
    quarter_elements = np.prod(shape) / 4
    _x_p: np.ndarray = np.arange(np.ceil(quarter_elements), dtype=dtype)
    _x_n: np.ndarray = np.arange(np.ceil(quarter_elements), dtype=dtype) * 1
    _x_p_ir: np.ndarray = np.arange(np.floor(quarter_elements), dtype=dtype) / 3
    _x_n_ir: np.ndarray = np.arange(np.floor(quarter_elements), dtype=dtype) * (1 / 3)
    _x = np.concatenate([_x_p, _x_n, _x_p_ir, _x_n_ir], dtype=dtype).reshape(shape)
    opt = SGD()

    print(f"dataset shape: {_x.shape}")
    # test_keras(_x)
    # test_torch(_x)
    test_layers_activations(_x, opt)
    # test_add_concat(_x, opt)


if __name__ == "__main__":
    main()
