"""Tool and executor contracts (domain layer, no I/O)."""

from __future__ import annotations

import copy
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

EventCallback = Callable[[dict[str, Any]], Awaitable[None]]


class ConversationState(Protocol):
    """Small key/value slice of durable conversation metadata for tools."""

    async def get(self, conversation_id: str, key: str, default: Any = None) -> Any: ...

    async def set(self, conversation_id: str, key: str, value: Any) -> None: ...


@dataclass(frozen=True)
class ToolCall:
    """A validated model request to execute one visible tool."""

    id: str
    name: str
    arguments: Mapping[str, Any]


@dataclass
class ToolContext:
    """Identity and cancellation boundary passed to every provider call."""

    conversation_id: str
    turn_id: str = ""
    working_dir: str = "/workspace"
    tool_call_id: str | None = None
    signal: Any | None = None
    #: The conversation's sandbox, attached once preparation finished.
    sandbox: Any | None = None
    #: Durable per-conversation state for tools such as todo.
    state: ConversationState | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def is_cancelled(self) -> bool:
        signal = self.signal
        return bool(signal is not None and callable(getattr(signal, "is_set", None)) and signal.is_set())

    def with_call(self, tool_call_id: str | None) -> "ToolContext":
        return replace(self, tool_call_id=tool_call_id)


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """Provider-neutral tool descriptor."""

    name: str
    description: str
    input_schema: Mapping[str, Any]
    provider: str = "core"
    read_only: bool = False
    strict: bool = True
    #: Park the turn for human approval before this tool runs. The approval is
    #: a ``question`` event with ``kind = "approval"`` and resumes through the
    #: normal suspension snapshot.
    requires_confirmation: bool = False
    #: Optional note shown to the human in the approval card.
    confirmation_note: str | None = None

    def as_openai(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": copy.deepcopy(dict(self.input_schema)),
                "strict": self.strict,
            },
        }


@dataclass(frozen=True, slots=True)
class ToolResult:
    """Structured result returned to the agent loop."""

    content: str | list[dict[str, Any]]
    details: Mapping[str, Any] = field(default_factory=dict)
    is_error: bool = False
    error_type: str | None = None
    defer_completion: bool = False

    def as_dict(self) -> dict[str, Any]:
        content: str | list[dict[str, Any]] = self.content
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        return {
            "content": content,
            "details": copy.deepcopy(dict(self.details)),
            **({"is_error": True} if self.is_error else {}),
            **({"error_type": self.error_type} if self.error_type else {}),
        }

    def as_model_message(self) -> str:
        """The tool message the model reads: its text, plus the error contract."""

        content = self.content
        if isinstance(content, str):
            text = content
        else:
            text = "".join(
                str(item.get("text") or "")
                for item in content
                if isinstance(item, Mapping) and str(item.get("type") or "text") == "text"
            )
        payload: dict[str, Any] = {"content": text}
        if self.is_error:
            payload["is_error"] = True
            payload["error_type"] = self.error_type or "tool_error"
        return json.dumps(payload, ensure_ascii=False)


class ToolProvider(Protocol):
    provider_id: str

    async def definitions(self, context: ToolContext) -> Sequence[ToolDefinition]: ...

    async def execute(self, name: str, arguments: Mapping[str, Any], context: ToolContext) -> ToolResult: ...

    async def close(self) -> None: ...


class BaseToolProvider:
    """Convenience base for providers with no shutdown work."""

    provider_id = "provider"

    async def close(self) -> None:
        return None

    async def continuation_required(self, _context: ToolContext) -> bool:
        """Whether the loop must request another model decision."""

        return False


class ToolExecutor(Protocol):
    """The boundary the tool loop drives; implemented by the tools layer."""

    @property
    def definitions(self) -> Sequence[ToolDefinition]: ...

    async def invoke(self, call: ToolCall) -> str: ...

    async def reject(self, call: ToolCall, *, reason: str) -> str: ...

    @property
    def stop_requested(self) -> bool: ...


__all__ = [
    "BaseToolProvider",
    "ConversationState",
    "EventCallback",
    "ToolCall",
    "ToolContext",
    "ToolDefinition",
    "ToolExecutor",
    "ToolProvider",
    "ToolResult",
]
