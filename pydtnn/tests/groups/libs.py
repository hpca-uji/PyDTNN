"""Library test group"""

import logging

__all__ = (
    "Conv2DConvGemmTestCase",
    "ConvDirectTestCase",
    "ConvGemmTestCase",
    "ConvWinogradTestCase",
    "ModelConvGemmTestCase",
)

logger = logging.getLogger(__name__)


# ConvGemm
try:
    from pydtnn.tests.conv_2d_conv_gemm import Conv2DConvGemmTestCase
    from pydtnn.tests.conv_gemm import ConvGemmTestCase
    from pydtnn.tests.model_conv_gemm import ModelConvGemmTestCase
except Exception as exc:
    logger.warning("ConvGemm not available, skiping tests!", exc_info=exc)

# ConvWinograd
try:
    from pydtnn.tests.conv_winograd import ConvWinogradTestCase
except Exception as exc:
    logger.warning("ConvWinograd not available, skiping tests!", exc_info=exc)

# ConvDirect
try:
    from pydtnn.tests.conv_direct import ConvDirectTestCase
except Exception as exc:
    logger.warning("ConvDirect not available, skiping tests!", exc_info=exc)
