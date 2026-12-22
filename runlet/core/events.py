"""The kernel's event vocabulary: durable transcript events and live frames.

Every event has one envelope, ``{seq, turn_id, kind, role, at, data}``. Durable
events are rows in the conversation's log and carry a ``seq`` (the SSE id and
the reconnect cursor); live frames go only to current subscribers and carry
none. A live tail is allowed to be lossy: the durable ``message``/``tool``
events that follow say the same thing in full, and a dropped durable frame is
recovered by the stream's sequence-gap catch-up.

The vocabulary is extensible: pass a :class:`Vocabulary` with extra durable or
live kinds to the kernel to carry application events beside the core ones.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

# -- Durable kinds ---------------------------------------------------------

TURN_STARTED = "turn.started"
MESSAGE = "message"
TOOL = "tool"
STEER = "steer"
QUESTION = "question"
TURN_ENDED = "turn.ended"
COMPACTION = "compaction"

CORE_DURABLE_KINDS = frozenset({
    TURN_STARTED, MESSAGE, TOOL, STEER, QUESTION, TURN_ENDED, COMPACTION,
})

# -- Live kinds ------------------------------------------------------------

DELTA_TEXT = "delta.text"
DELTA_REASONING = "delta.reasoning"
TOOL_STARTED = "tool.started"
NOTICE = "notice"
STATE = "state"

CORE_LIVE_KINDS = frozenset({DELTA_TEXT, DELTA_REASONING, TOOL_STARTED, NOTICE, STATE})

# -- Tool statuses ---------------------------------------------------------

TOOL_RUNNING = "running"
TOOL_OK = "ok"
TOOL_ERROR = "error"
TOOL_REJECTED = "rejected"
TOOL_STATUSES = (TOOL_RUNNING, TOOL_OK, TOOL_ERROR, TOOL_REJECTED)

# -- Outcomes and failure reasons -----------------------------------------

COMPLETED = "completed"
AWAITING_INPUT = "awaiting_input"
FAILED = "failed"
CANCELLED = "cancelled"
INTERRUPTED = "interrupted"
OUTCOMES = (COMPLETED, AWAITING_INPUT, FAILED, CANCELLED, INTERRUPTED)

MODEL_UNAVAILABLE = "model_unavailable"
REPEATED_TOOL_FAILURE = "repeated_tool_failure"
WORKSPACE_UNAVAILABLE = "workspace_unavailable"
TYPE_CHECK_FAILED = "type_check_failed"
UNFINISHED_WORK = "unfinished_work"
INTERNAL = "internal"
FAILURE_REASONS = (
    MODEL_UNAVAILABLE,
    REPEATED_TOOL_FAILURE,
    WORKSPACE_UNAVAILABLE,
    TYPE_CHECK_FAILED,
    UNFINISHED_WORK,
    INTERNAL,
)

# -- Roles -----------------------------------------------------------------

USER = "user"
ASSISTANT = "assistant"
SYSTEM = "system"

#: Tool call ids whose arguments were unusable are retried by the model and
#: never enter the durable transcript; they are logged, not recorded.
ARGUMENT_ERROR_TYPES = frozenset({"schema_validation_error", "unknown_tool", "invalid_json"})


@dataclass(frozen=True)
class Vocabulary:
    """Which kinds this kernel accepts as durable and which as live."""

    durable: frozenset[str] = CORE_DURABLE_KINDS
    live: frozenset[str] = CORE_LIVE_KINDS

    def extended(self, *, durable: Iterable[str] = (), live: Iterable[str] = ()) -> "Vocabulary":
        return Vocabulary(
            durable=self.durable | frozenset(durable),
            live=self.live | frozenset(live),
        )


@dataclass(frozen=True)
class Event:
    """One event in the canonical envelope."""

    kind: str
    turn_id: str = ""
    role: str = SYSTEM
    data: Mapping[str, Any] = field(default_factory=dict)
    seq: int | None = None
    at: str | None = None
    id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "turn_id": self.turn_id or None,
            "kind": self.kind,
            "role": self.role,
            "at": self.at,
            "data": dict(self.data),
        }


def live_output(
    turn_id: str | None,
    kind: str,
    data: Mapping[str, Any] | None = None,
    *,
    role: str | None = None,
) -> dict[str, Any]:
    """A live frame's envelope: the same shape as a durable event, no ``seq``."""

    return {
        "seq": None,
        "turn_id": turn_id or None,
        "kind": kind,
        "role": role,
        "at": None,
        "data": dict(data or {}),
    }


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sse_frame(event: Mapping[str, Any]) -> str:
    """One SSE frame. Only a durable event has an ``id``, so only it moves the cursor."""

    body = f"event: {event['kind']}\ndata: {_json(event)}\n\n"
    seq = event.get("seq")
    return f"id: {seq}\n{body}" if seq else body


def json_safe(value: Any) -> Any:
    """A JSON-round-tripped copy: whatever is stored can always be read back."""

    import json

    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def _json(value: Any) -> str:
    import json

    return json.dumps(value, ensure_ascii=False, default=str)


__all__ = [
    "ARGUMENT_ERROR_TYPES",
    "AWAITING_INPUT",
    "CANCELLED",
    "COMPACTION",
    "COMPLETED",
    "CORE_DURABLE_KINDS",
    "CORE_LIVE_KINDS",
    "DELTA_REASONING",
    "DELTA_TEXT",
    "Event",
    "FAILED",
    "FAILURE_REASONS",
    "INTERNAL",
    "INTERRUPTED",
    "MESSAGE",
    "MODEL_UNAVAILABLE",
    "NOTICE",
    "OUTCOMES",
    "QUESTION",
    "REPEATED_TOOL_FAILURE",
    "STATE",
    "STEER",
    "SYSTEM",
    "TOOL",
    "TOOL_ERROR",
    "TOOL_OK",
    "TOOL_REJECTED",
    "TOOL_RUNNING",
    "TOOL_STARTED",
    "TURN_ENDED",
    "TURN_STARTED",
    "TYPE_CHECK_FAILED",
    "UNFINISHED_WORK",
    "USER",
    "Vocabulary",
    "WORKSPACE_UNAVAILABLE",
    "json_safe",
    "live_output",
    "now_iso",
    "sse_frame",
]
