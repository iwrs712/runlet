"""Safety fuses for a loop that cannot make progress.

These are not budgets: a turn ends when the model stops asking for tools. The
round count is a fuse far above any real turn, the continuation nudges bound a
model that keeps narrating without acting, and a repeated identical tool
failure is reminded once and then fused.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from .messages import tool_result_payload
from .tools import ToolCall

#: Model rounds one loop may run before it raises instead of looping forever.
SAFETY_ROUNDS = 1_024

#: Bound reminders without interrupting a model that keeps calling tools.
MAX_CONTINUATION_NUDGES = 3


class LoopLimitExceeded(RuntimeError):
    """A pathological loop hit the safety fuse."""

    def __init__(self, rounds: int) -> None:
        super().__init__(f"the tool loop ran {rounds} model rounds without settling")
        self.rounds = rounds


def check_model_round(rounds: int) -> None:
    if rounds > SAFETY_ROUNDS:
        raise LoopLimitExceeded(rounds)


def next_continuation_nudge(used: int) -> int | None:
    return used + 1 if used < MAX_CONTINUATION_NUDGES else None


def failure_fingerprint(call: ToolCall, content: str) -> tuple[str, str, str] | None:
    """The identity of one failed tool result: tool, arguments, error type, message."""

    payload = tool_result_payload(content)
    if not payload or payload.get("is_error") is not True:
        return None
    error_type = str(payload.get("error_type") or "tool_error")
    raw = payload.get("content")
    if raw is None:
        validation = payload.get("validation_errors")
        raw = payload.get("error") or (
            json.dumps(validation, sort_keys=True, ensure_ascii=False, default=str)
            if validation
            else ""
        )
    if isinstance(raw, list):
        text = " ".join(
            str(item.get("text", "")) for item in raw if isinstance(item, Mapping)
        )
    else:
        text = str(raw or "")
    material = json.dumps(
        {
            "tool": call.name,
            "arguments": call.arguments,
            "error_type": error_type,
            "message": " ".join(text.split())[:256],
        },
        sort_keys=True,
        ensure_ascii=False,
        default=str,
        separators=(",", ":"),
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest(), call.name, error_type


def note_tool_result(
    streak: Mapping[str, Any] | None, call: ToolCall, content: str
) -> dict[str, Any] | None:
    """Advance the consecutive-failure streak with one tool result.

    Returns ``None`` when the result is not a failure (any success breaks the
    run). A different failing call starts a fresh run; the same fingerprint
    extends it and keeps the ``reminded`` marks the loop put on it.
    """

    current = failure_fingerprint(call, content)
    if current is None:
        return None
    digest, tool_name, error_type = current
    if streak and streak.get("fingerprint") == digest:
        updated = dict(streak)
        updated["count"] = int(streak.get("count") or 0) + 1
        return updated
    return {
        "fingerprint": digest,
        "tool_name": tool_name,
        "error_type": error_type,
        "count": 1,
        "reminded": False,
    }


__all__ = [
    "LoopLimitExceeded",
    "MAX_CONTINUATION_NUDGES",
    "SAFETY_ROUNDS",
    "check_model_round",
    "failure_fingerprint",
    "next_continuation_nudge",
    "note_tool_result",
]
