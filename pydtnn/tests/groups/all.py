"""
Collection of test cases for the PyDTNN framework.

This module aggregates various test suites for layers, fused operations,
models, and specific library implementations to facilitate centralized
test execution.
"""

import logging

__all__ = (
    "BatchNormalizationReluTestCase",
    "Conv2DBatchNormalizationReluTestCase",
    "Conv2DBatchNormalizationTestCase",
    "Conv2DConvGemmTestCase",
    "Conv2DReluTestCase",
    "ConvDirectTestCase",
    "ConvGemmTestCase",
    "ConvWinogradTestCase",
    "ModelConvGemmTestCase",
    "ModelDTypeTestCase",
    "ModelGpuTestCase",
    "ModelTensorTestCase",
    "PytorchLayerTestCase",
    "PytorchModelTestCase",
)


logger = logging.getLogger(__name__)


# Torch
try:
    from pydtnn.tests.pytorch_layer import PytorchLayerTestCase
    from pydtnn.tests.pytorch_model import PytorchModelTestCase
except Exception as exc:
    logger.warning("PyTorch not available, skiping tests!", exc_info=exc)

# Fused
from pydtnn.tests.batch_normalization_relu import BatchNormalizationReluTestCase  # isort:skip  # noqa: E402
from pydtnn.tests.conv_2d_relu import Conv2DReluTestCase  # isort:skip  # noqa: E402
from pydtnn.tests.conv_2d_batch_normalization import Conv2DBatchNormalizationTestCase  # isort:skip  # noqa: E402
from pydtnn.tests.conv_2d_batch_normalization_relu import Conv2DBatchNormalizationReluTestCase  # isort:skip  # noqa: E402

# Models
from pydtnn.tests.model_dtype import ModelDTypeTestCase  # isort:skip  # noqa: E402
from pydtnn.tests.model_tensor import ModelTensorTestCase  # isort:skip  # noqa: E402

try:
    from pydtnn.tests.model_gpu import ModelGpuTestCase  # isort:skip
except Exception as exc:
    logger.warning("GPU not available, skiping tests!", exc_info=exc)

# Libraries
try:
    from pydtnn.tests.conv_2d_conv_gemm import Conv2DConvGemmTestCase
    from pydtnn.tests.conv_gemm import ConvGemmTestCase
    from pydtnn.tests.model_conv_gemm import ModelConvGemmTestCase
except Exception as exc:
    logger.warning("ConvGemm not available, skiping tests!", exc_info=exc)

try:
    from pydtnn.tests.conv_winograd import ConvWinogradTestCase
except Exception as exc:
    logger.warning("ConvWinograd not available, skiping tests!", exc_info=exc)

try:
    from pydtnn.tests.conv_direct import ConvDirectTestCase
except Exception as exc:
    logger.warning("ConvDirect not available, skiping tests!", exc_info=exc)
