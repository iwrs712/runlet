"""The model client port: one streaming chat-completions call per round."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, Protocol


class ModelClient(Protocol):
    def stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        model: str | None = None,
        system_prompt: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]: ...


__all__ = ["ModelClient"]
