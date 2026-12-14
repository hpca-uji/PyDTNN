"""Message Passing Interface"""

import os

__all__ = (
    "proto",
)

proto = proto if (proto := os.environ.get("PYMPI_PROTO")) else None
