"""Lifecycle hooks and hook composition (domain-level extension contracts)."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any


@dataclass
class Hooks:
    """Optional callbacks for the embedding application (billing, metrics, UI)."""

    on_turn_start: Callable[..., Awaitable[Any]] | None = None
    on_model_call: Callable[..., Awaitable[Any]] | None = None
    on_tool_start: Callable[..., Awaitable[Any]] | None = None
    on_tool_end: Callable[..., Awaitable[Any]] | None = None
    on_turn_end: Callable[..., Awaitable[Any]] | None = None
    on_shutdown: Callable[..., Awaitable[Any]] | None = None


_HOOK_NAMES = (
    "on_turn_start",
    "on_model_call",
    "on_tool_start",
    "on_tool_end",
    "on_turn_end",
    "on_shutdown",
)


def combine_hooks(*hooks: Hooks | None) -> Hooks:
    """Fan one event out to several Hooks objects, isolating failing callbacks."""

    logger = logging.getLogger(__name__)

    def chain(name: str) -> Callable[..., Awaitable[Any]] | None:
        callbacks = [
            callback
            for hook in hooks
            if hook is not None
            for callback in (getattr(hook, name, None),)
            if callback is not None
        ]
        if not callbacks:
            return None

        async def run(**kwargs: Any) -> None:
            for callback in callbacks:
                try:
                    await callback(**kwargs)
                except Exception:  # noqa: BLE001 - observability never fails a turn
                    logger.warning("hook %s failed", name, exc_info=True)

        return run

    return Hooks(**{name: chain(name) for name in _HOOK_NAMES})


