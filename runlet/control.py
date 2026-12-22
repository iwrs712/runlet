"""Control-flow signals shared by the loop and its tool boundaries."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any


class ControlFlow(Exception):
    """Unwinds a turn through every tool boundary. Never a tool result."""


class TurnCancelled(ControlFlow):
    """The turn was cancelled while a tool or model call was running."""


class Suspended(ControlFlow):
    """A tool is waiting for the human and carries the question payload."""

    payload: dict[str, Any]

    def __init__(self, payload: Mapping[str, Any]) -> None:
        super().__init__(str(payload.get("kind") or "suspended"))
        self.payload = dict(payload)


_resume: ContextVar[tuple[str, Any] | None] = ContextVar("runlet_resume", default=None)


def suspend(call_id: str | None, payload: Mapping[str, Any]) -> Any:
    """Return the resumed value for this call, or park the turn."""

    bound = _resume.get()
    if bound is not None and call_id and bound[0] == call_id:
        return bound[1]
    raise Suspended({**payload, "tool_call_id": call_id})


@contextmanager
def resuming(call_id: str, value: Any) -> Iterator[None]:
    token = _resume.set((call_id, value))
    try:
        yield
    finally:
        _resume.reset(token)


__all__ = ["ControlFlow", "Suspended", "TurnCancelled", "resuming", "suspend"]
