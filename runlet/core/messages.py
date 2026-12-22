"""Decode the model and tool message envelopes shared by the loop and its guards."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from .events import ARGUMENT_ERROR_TYPES
from .tools import ToolCall


def message_dict(message: Any) -> dict[str, Any]:
    if isinstance(message, Mapping):
        return dict(message)
    return {"role": "assistant", "content": str(message)}


def parse_tool_call(call: Mapping[str, Any], index: int) -> tuple[ToolCall, str]:
    function = call.get("function") if isinstance(call.get("function"), Mapping) else call
    name = str(function.get("name") or "unknown_tool")
    raw_arguments = function.get("arguments", {})
    arguments: Any
    if isinstance(raw_arguments, str):
        try:
            arguments = json.loads(raw_arguments)
        except json.JSONDecodeError:
            arguments = {}
    else:
        arguments = raw_arguments if isinstance(raw_arguments, Mapping) else {}
    if not isinstance(arguments, Mapping):
        arguments = {}
    call_id = str(call.get("id") or f"call-{index}")
    return ToolCall(id=call_id, name=name, arguments=arguments), name


def tool_result_payload(content: str) -> Mapping[str, Any] | None:
    """Decode the executor's stable JSON result without retaining raw output."""

    try:
        payload = json.loads(content)
    except (TypeError, ValueError):
        return None
    return payload if isinstance(payload, Mapping) else None


def is_argument_error_content(content: str) -> bool:
    payload = tool_result_payload(content)
    if not payload or payload.get("is_error") is not True:
        return False
    return str(payload.get("error_type") or "") in ARGUMENT_ERROR_TYPES


def visible_text(text: str) -> str:
    """Strip protocol markers a model may leak into visible text."""

    return text.strip()


__all__ = [
    "ARGUMENT_ERROR_TYPES",
    "is_argument_error_content",
    "message_dict",
    "parse_tool_call",
    "tool_result_payload",
    "visible_text",
]
