"""Module providing the NumPy backend implementation for 2D convolution layers."""

import logging
from typing import TYPE_CHECKING, Any

from pydtnn.backends.numpy.layers.abstract.layer import LayerNumpy
from pydtnn.layers.abstract.conv_2d import AbstractConv2D
from pydtnn.libs import numpy as np
from pydtnn.utils.constants import ArrayShape, Parameters
from pydtnn.utils.performance_models import im2col_time, matmul_time
from pydtnn.utils.tensor import TensorFormat

__all__ = ("AbstractConv2DNumpy",)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import numpy as np  # noqa: TC004 (override typing)


class AbstractConv2DNumpy(AbstractConv2D[np.ndarray], LayerNumpy):
    """Abstract base class for 2D convolution layers using the NumPy backend."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Initialize the AbstractConv2DNumpy layer."""
        super().__init__(*args, **kwargs)
        # More parameters initialized in initialize()
        self.biases = None  # pyright: ignore[reportAttributeAccessIssue]
        self.weights = None  # pyright: ignore[reportAttributeAccessIssue]
        self.fwd_time = None  # pyright: ignore[reportAttributeAccessIssue]
        self.bwd_time = None  # pyright: ignore[reportAttributeAccessIssue]

    def _model_init(self, prev_shape: ArrayShape, x: np.ndarray) -> None:
        """Initialize model parameters, memory buffers, and performance models."""
        super()._model_init(prev_shape, x)

        self.weights = np.asarray(
            self.weights_initializer(self.weights_shape, self.model.param_dtype, self.model.random),
            order="C",
        )

        self.memory_used += self.weights.nbytes

        if not self.model.evaluate_only:
            self.dw = np.zeros(self.weights.shape, dtype=self.model.param_dtype, order="C")
            self.memory_used += self.dw.nbytes

        if self.use_bias:
            bias_shape = (self.co,)  # NOTE: Is the same shape in every variant and grouping
            self.biases = np.asarray(
                self.biases_initializer(bias_shape, self.model.param_dtype, self.model.random),
                order="C",
            )
            self.memory_used += self.biases.nbytes

            if not self.model.evaluate_only:
                self.db = np.zeros(shape=bias_shape, dtype=self.model.param_dtype, order="C")
                self.memory_used += self.db.nbytes

        # Performance models
        self.fwd_time = im2col_time(
            m=(self.ci * self.kh * self.kw),
            n=(self.model.batch_size * self.ho * self.wo),
            cpu_speed=self.model.cpu_speed,
            memory_bw=self.model.memory_bw,
            dtype=self.model.dtype,
        ) + matmul_time(
            m=self.co,
            n=(self.model.batch_size * self.ho * self.wo),
            k=(self.ci * self.kh * self.kw),
            cpu_speed=self.model.cpu_speed,
            memory_bw=self.model.memory_bw,
            dtype=self.model.dtype,
        )
        self.bwd_time = matmul_time(
            m=self.co,
            n=(self.ci * self.kh * self.kw),
            k=(self.model.batch_size * self.ho * self.wo),
            cpu_speed=self.model.cpu_speed,
            memory_bw=self.model.memory_bw,
            dtype=self.model.dtype,
        )
        self.bwd_time += matmul_time(
            m=(self.ci * self.kh * self.kw),
            n=(self.model.batch_size * self.ho * self.wo),
            k=self.co,
            cpu_speed=self.model.cpu_speed,
            memory_bw=self.model.memory_bw,
            dtype=self.model.dtype,
        )

    def col2im_alt(self, x: np.ndarray, x_rows: np.ndarray) -> np.ndarray:
        """Alternative implementation of column-to-image transformation."""
        # TEST IMPLEMENTATION
        x = np.pad(
            x,
            ((0, 0), (0, 0), (self.hpadding, self.hpadding), (self.wpadding, self.wpadding)),
            mode="constant",
        )
        cols = list[np.ndarray]()

        for kh in range(self.kh):
            for kw in range(self.kw):
                h_start = kh * self.hdilation
                w_start = kw * self.wdilation
                h_end = h_start + self.hstride * self.ho
                w_end = w_start + self.wstride * self.wo

                col = x[:, :, h_start : h_end : self.hstride, w_start : w_end : self.wstride]
                cols.append(col)
        return np.stack(cols, axis=2).reshape(x_rows.shape)

    def im2row(self, x: np.ndarray, x_rows: np.ndarray) -> None:
        """Transform image to row format."""
        n, _, _, _ = x.shape
        for nn in range(n):
            for xx in range(self.ho):
                for yy in range(self.wo):
                    row = (nn * self.ho + xx) * self.wo + yy
                    for ii in range(self.kh):
                        x_x = self.hstride * xx + self.hdilation * ii - self.hpadding
                        for jj in range(self.kw):
                            x_y = self.wstride * yy + self.wdilation * jj - self.wpadding
                            for cc in range(self.ci):
                                col = (cc * self.kh + ii) * self.kw + jj
                                if (0 <= x_x < self.hi) and (0 <= x_y < self.wi):
                                    x_rows[row, col] = x[nn, x_x, x_y, cc]
                                else:
                                    x_rows[row, col] = 0.0

    def row2im(self, x_rows: np.ndarray, dx: np.ndarray) -> None:
        """Transform row format back to image."""
        n, _, _, _ = dx.shape
        for nn in range(n):
            for xx in range(self.ho):
                for yy in range(self.wo):
                    row = (nn * self.ho + xx) * self.wo + yy
                    for cc in range(self.ci):
                        for ii in range(self.kh):
                            x_x = self.hstride * xx + self.hdilation * ii - self.hpadding
                            if 0 <= x_x < self.hi:
                                for jj in range(self.kw):
                                    x_y = self.wstride * yy + self.wdilation * jj - self.wpadding
                                    if 0 <= x_y < self.wi:
                                        col = (cc * self.kh + ii) * self.kw + jj
                                        dx[nn, x_x, x_y, cc] += x_rows[row, col]

    def im2col(self, x: np.ndarray, x_cols: np.ndarray) -> None:
        """Transform image to column format."""
        n, _, _, _ = x.shape

        for nn in range(n):
            for cc in range(self.ci):
                for ii in range(self.kh):
                    for jj in range(self.kw):
                        row = (cc * self.kh + ii) * self.kw + jj
                        for xx in range(self.ho):
                            x_x = self.hstride * xx + self.hdilation * ii - self.hpadding
                            for yy in range(self.wo):
                                x_y = self.wstride * yy + self.wdilation * jj - self.wpadding
                                col = (nn * self.ho + xx) * self.wo + yy
                                if (0 <= x_x < self.hi) and (0 <= x_y < self.wi):
                                    x_cols[row, col] = x[nn, cc, x_x, x_y]
                                else:
                                    x_cols[row, col] = 0.0

    def col2im(self, x_cols: np.ndarray, dx: np.ndarray) -> None:
        """Transform column format back to image."""
        n, _, _, _ = dx.shape
        for cc in range(self.ci):
            for ii in range(self.kh):
                for jj in range(self.kw):
                    row = (cc * self.kh + ii) * self.kw + jj
                    for nn in range(n):
                        for xx in range(self.ho):
                            x_x = self.hstride * xx + self.hdilation * ii - self.hpadding
                            if 0 <= x_x < self.hi:
                                for yy in range(self.wo):
                                    x_y = self.wstride * yy + self.wdilation * jj - self.wpadding
                                    col = (nn * self.ho + xx) * self.wo + yy
                                    if 0 <= x_y < self.wi:
                                        dx[nn, cc, x_x, x_y] = x_cols[row, col]

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Perform forward pass."""
        raise NotImplementedError("Use a real forward variant!")

    def backward(self, dy: np.ndarray) -> np.ndarray:
        """Perform backward pass."""
        raise NotImplementedError("Use a real backwards variant!")

    def print_in_convdirect_format(self) -> None:
        """Log layer configuration in convdirect format."""
        if self.wstride != 1 or self.hstride != 1:
            return
        # #l kn wo ho t kh kw ci wi hi"
        ci, hi, wi = self.model.decode_shape(self.prev_shape)
        logger.info(
            "\t".join(
                map(
                    str,
                    [
                        self.id,
                        self.co,
                        self.wo,
                        self.ho,
                        self.model.batch_size,
                        self.kh,
                        self.kw,
                        ci,
                        wi,
                        hi,
                    ],
                )
            )
        )

    def _export_weights_dw(self, key: str) -> Any:
        """Export weights or gradients of weights."""
        # NOTE: Every variant must implement their version of this method.
        # super()._export_prop(key)
        msg = "This is a fake function. It must be overrided by the child classes."
        raise NotImplementedError(f"Conv2DNumpy export: {msg}")

    def _export_biases_db(self, key: str) -> Any:
        """Export biases or gradients of biases."""
        value = getattr(self, key)
        cpu_ary = value

        match self.model.tensor_format:
            case TensorFormat.NHWC:
                return np.asarray(cpu_ary, dtype=np.float64, order="C", copy=True)
            case TensorFormat.NCHW:
                return np.asarray(cpu_ary, dtype=np.float64, order="C", copy=True)
            case tensor_format:
                raise TypeError(f"Unsupported tensor format ({tensor_format})")

    def _export_prop(self, key: str) -> Any:
        """Export a property by key."""
        match key:
            case Parameters.WEIGHTS | Parameters.DW:
                return self._export_weights_dw(key)
            case Parameters.BIASES | Parameters.DB:
                return self._export_biases_db(key)
            case _:
                return super()._export_prop(key)

    def _import_biases_db(self, key: str, value: Any) -> None:
        """Import biases or gradients of biases."""
        attribute = getattr(self, key)

        match self.model.tensor_format:
            case TensorFormat.NHWC:
                cpu_ary = value
                attribute[:] = cpu_ary
                return
            case TensorFormat.NCHW:
                cpu_ary = value
                attribute[:] = cpu_ary
                return
            case tensor_format:
                raise TypeError(f"Unsupported tensor format ({tensor_format})")

    def _import_weights_dw(self, key: str, value: Any) -> None:
        """Import weights or gradients of weights."""
        # NOTE: Every variant must implement their version of this method.
        # super()._export_prop(key)
        msg = "This is a fake function. It must be overrided by the child classes"
        raise NotImplementedError(f"Conv2DNumpy import: {msg}")

    def _import_prop(self, key: str, value: np.ndarray) -> None:
        """Import a property by key."""
        match key:
            case Parameters.WEIGHTS | Parameters.DW:
                return self._import_weights_dw(key, value)
            case Parameters.BIASES | Parameters.DB:
                return self._import_biases_db(key, value)
            case _:
                return super()._import_prop(key, value)
