"""Optional observability adapters (OpenTelemetry and Langfuse)."""

from .langfuse import create_langfuse_hooks
from .otel import create_otel_hooks

__all__ = ["create_langfuse_hooks", "create_otel_hooks"]
