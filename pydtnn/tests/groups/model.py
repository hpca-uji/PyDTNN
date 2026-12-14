"""Model test group"""

import logging

__all__ = ("ModelDTypeTestCase", "ModelGpuTestCase", "ModelTensorTestCase")

logger = logging.getLogger(__name__)

from pydtnn.tests.model_dtype import ModelDTypeTestCase  # isort:skip  # noqa: E402
from pydtnn.tests.model_tensor import ModelTensorTestCase  # isort:skip  # noqa: E402

try:
    from pydtnn.tests.model_gpu import ModelGpuTestCase
except Exception as exc:
    logger.warning("GPU not available, skiping tests!", exc_info=exc)
