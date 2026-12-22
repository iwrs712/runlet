"""Recovery helpers: rebuild a crashed turn from checkpoints and durable events."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from ..core import events as ev
from ..core.messages import message_dict, visible_text
from ..ports.bus import EventBus
from ..ports.storage import Store

_INTERRUPTED_TOOL_TEXT = (
    "Tool execution was interrupted by a runtime restart; its outcome is unknown. "
    "Check the workspace before retrying."
)


def tool_message_content(output: Any, *, error: bool, error_type: str | None) -> str:
    """The model-visible tool message for a recovered tool event."""

    content = output.get("content") if isinstance(output, Mapping) else output
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        text = "".join(str(part.get("text") or "") for part in content if isinstance(part, Mapping))
    elif content is None:
        text = ""
    else:
        text = json.dumps(content, ensure_ascii=False, default=str)
    if len(text.encode("utf-8")) > 10_000:
        raw = text.encode("utf-8")
        text = (
            raw[:5_000].decode("utf-8", errors="ignore")
            + "… truncated …"
            + raw[-5_000:].decode("utf-8", errors="ignore")
        )
    payload: dict[str, Any] = {"content": text}
    if error:
        payload["is_error"] = True
        payload["error_type"] = error_type or "tool_error"
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


async def recover_turn_tools(
    store: Store, bus: EventBus, conversation_id: str, turn_id: str
) -> dict[str, str]:
    """Close interrupted tool calls durably and rebuild the loop's done map.

    A call with a terminal ``tool`` event is restored from it; a call with a
    ``running`` event and no terminal is closed as ``tool_interrupted`` and
    never re-run (at-most-once for side effects). Calls that never started are
    left out of the map so the loop executes them on resume.
    """

    events: list[ev.Event] = []
    cursor = 0
    while True:
        page = await store.list_events(
            conversation_id, after=cursor, turn_id=turn_id, kinds=[ev.TOOL], limit=500
        )
        if not page:
            break
        events.extend(page)
        cursor = page[-1].seq or cursor
        if len(page) < 500:
            break
    by_call: dict[str, list[ev.Event]] = {}
    for item in events:
        call_id = str(item.data.get("call_id") or "")
        if call_id:
            by_call.setdefault(call_id, []).append(item)
    done: dict[str, str] = {}
    for call_id, items in by_call.items():
        latest = items[-1]
        status = str(latest.data.get("status") or "")
        if status == ev.TOOL_RUNNING:
            output = {
                "content": _INTERRUPTED_TOOL_TEXT,
                "is_error": True,
                "error_type": "tool_interrupted",
            }
            closing = await store.append_event(
                conversation_id,
                ev.TOOL,
                turn_id=turn_id,
                role=ev.ASSISTANT,
                data={
                    "call_id": call_id,
                    "name": str(latest.data.get("name") or ""),
                    "input": latest.data.get("input"),
                    "output": output,
                    "status": ev.TOOL_ERROR,
                    "duration_ms": 0,
                },
            )
            await bus.publish(conversation_id, closing.to_dict())
            done[call_id] = tool_message_content(
                output, error=True, error_type="tool_interrupted"
            )
        else:
            output = latest.data.get("output")
            is_error = status in {ev.TOOL_ERROR, ev.TOOL_REJECTED} or (
                isinstance(output, Mapping) and output.get("is_error") is True
            )
            error_type = (
                str(output.get("error_type"))
                if isinstance(output, Mapping) and output.get("error_type")
                else None
            )
            done[call_id] = tool_message_content(
                output, error=is_error, error_type=error_type
            )
    return done


async def ensure_recovered_message(
    store: Store,
    bus: EventBus,
    conversation_id: str,
    turn_id: str,
    state: Mapping[str, Any],
) -> None:
    """Make sure the assistant message a checkpoint ended on is in the log."""

    messages = [message_dict(item) for item in state.get("messages") or []]
    last_assistant = None
    for message in reversed(messages):
        if message.get("role") == "assistant":
            last_assistant = message
            break
    if last_assistant is None:
        return
    content = visible_text(str(last_assistant.get("content") or ""))
    if not content:
        return
    existing = await store.list_events(
        conversation_id, turn_id=turn_id, kinds=[ev.MESSAGE], limit=500
    )
    if any(str(item.data.get("text") or "") == content for item in existing):
        return
    event = await store.append_event(
        conversation_id,
        ev.MESSAGE,
        turn_id=turn_id,
        role=ev.ASSISTANT,
        data={
            "text": content,
            "reasoning": None,
            "final": not bool(last_assistant.get("tool_calls")),
        },
    )
    await bus.publish(conversation_id, event.to_dict())


__all__ = ["ensure_recovered_message", "recover_turn_tools", "tool_message_content"]
