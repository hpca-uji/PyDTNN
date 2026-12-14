"""DenseNet implementation for CIFAR-10 dataset."""

from collections.abc import Sequence

from pydtnn.abstract.layerable import Layerable
from pydtnn.activations.log_softmax import LogSoftmax
from pydtnn.activations.relu import Relu
from pydtnn.layers.average_pool_2d import AveragePool2D
from pydtnn.layers.batch_normalization import BatchNormalization
from pydtnn.layers.concatenation_block import ConcatenationBlock
from pydtnn.layers.conv_2d import Conv2D
from pydtnn.layers.fc import FC
from pydtnn.layers.flatten import Flatten
from pydtnn.layers.identity import Identity
from pydtnn.utils.constants import ArrayShape
from pydtnn.utils.initializers import he_uniform

__all__ = ("densenet121k12_cifar10",)


def densenet121k12_cifar10(
    input_shape: ArrayShape, output_shape: ArrayShape
) -> Sequence[Layerable]:
    """
    Constructs a DenseNet architecture tailored for the CIFAR-10 dataset.

    Args:
        input_shape: The shape of the input data (channels, height, width).
        output_shape: The shape of the output layer.

    Returns:
        A sequence of layers forming the DenseNet model.

    """
    model = list[Layerable]()
    _ = model.append

    _(Identity(shape=input_shape))

    blocks, growth_rate = [6, 12, 24, 16], 12

    reduction = 0.5
    num_planes = 2 * growth_rate

    _(
        Conv2D(
            nfilters=num_planes,
            filter_shape=(3, 3),
            padding=1,
            use_bias=False,
            weights_initializer=he_uniform,
        )
    )

    for i, nblocks in enumerate(blocks):
        for j in range(nblocks):
            _(
                ConcatenationBlock(
                    [
                        [
                            BatchNormalization(),
                            Relu(),
                            Conv2D(
                                nfilters=4 * growth_rate,
                                filter_shape=(1, 1),
                                use_bias=False,
                                weights_initializer=he_uniform,
                            ),
                            BatchNormalization(),
                            Relu(),
                            Conv2D(
                                nfilters=growth_rate,
                                filter_shape=(3, 3),
                                padding=1,
                                use_bias=False,
                                weights_initializer=he_uniform,
                            ),
                        ],
                        [],
                    ]
                )
            )

        num_planes += nblocks * growth_rate

        if i < len(blocks) - 1:
            num_planes = int(num_planes * reduction)
            _(BatchNormalization())
            _(Relu())
            _(
                Conv2D(
                    nfilters=num_planes,
                    filter_shape=(1, 1),
                    use_bias=False,
                    weights_initializer=he_uniform,
                )
            )
            _(AveragePool2D(pool_shape=(2, 2), stride=2))

    _(BatchNormalization())
    _(Relu())
    _(AveragePool2D(pool_shape=(4, 4)))
    _(Flatten())
    _(FC(shape=output_shape, activation=LogSoftmax))

    return model
