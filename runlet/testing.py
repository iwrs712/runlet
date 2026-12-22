"""Test helpers: a scripted model client and a turn-wait helper.

Nothing here touches the network, so examples and downstream test suites can
exercise the whole kernel (admission, loop, sandbox, events, SSE, recovery)
deterministically.
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
from collections.abc import Callable, Sequence
from typing import Any

from .core import events as ev

Response = dict[str, Any] | Callable[[list[dict[str, Any]], list[dict[str, Any]]], Any] | BaseException


class ScriptedModel:
    """A model client that answers from a scripted list.

    Each item is a dict ``{"content": str, "reasoning": str,
    "tool_calls": [{"id", "name", "arguments"}], "usage": {...}}``, a callable
    receiving ``(messages, tools)`` (may be async), or an exception to raise.
    An item with ``{"error": Exception}`` raises that exception between attempts.
    """

    def __init__(self, responses: Sequence[Response] | None = None) -> None:
        self.responses: list[Response] = list(responses or [])
        self.calls: list[dict[str, Any]] = []

    def push(self, *responses: Response) -> None:
        self.responses.extend(responses)

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        model: str | None = None,
        system_prompt: str | None = None,
    ):
        self.calls.append(
            {
                "messages": copy.deepcopy(messages),
                "tools": copy.deepcopy(tools),
                "model": model,
                "system_prompt": system_prompt,
            }
        )
        if not self.responses:
            raise AssertionError("ScriptedModel ran out of scripted responses")
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            item = item(messages, tools)
            if inspect.isawaitable(item):
                item = await item
        if isinstance(item, dict) and isinstance(item.get("error"), BaseException):
            raise item["error"]
        if not isinstance(item, dict):
            raise TypeError(f"a scripted response must be a dict or callable, got {item!r}")

        content = str(item.get("content") or "")
        reasoning = str(item.get("reasoning") or "")
        chunks = item.get("chunks")
        if isinstance(chunks, list) and chunks:
            for chunk in chunks:
                yield {"type": "text_delta", "content": str(chunk)}
        elif content and item.get("stream_text", True):
            yield {"type": "text_delta", "content": content}
        if reasoning:
            yield {"type": "reasoning_delta", "content": reasoning}
        calls: list[dict[str, Any]] = []
        for index, call in enumerate(item.get("tool_calls") or []):
            if not isinstance(call, dict):
                continue
            arguments = call.get("arguments", {})
            if not isinstance(arguments, str):
                arguments = json.dumps(arguments, ensure_ascii=False)
            calls.append(
                {
                    "id": str(call.get("id") or f"call-{index}"),
                    "type": "function",
                    "function": {"name": str(call.get("name") or ""), "arguments": arguments},
                }
            )
        message: dict[str, Any] = {"role": "assistant", "content": content}
        if calls:
            message["tool_calls"] = calls
        usage = item.get("usage")
        if not isinstance(usage, dict):
            usage = {"input_tokens": 10, "output_tokens": 5}
        yield {
            "type": "done",
            "message": message,
            "usage": dict(usage),
            "model": str(item.get("model") or "scripted-model"),
        }

    async def aclose(self) -> None:
        return None


async def wait_for_turn(
    kernel: Any,
    conversation_id: str,
    *,
    timeout: float = 10.0,
    poll: float = 0.01,
) -> list[dict[str, Any]]:
    """Wait until the conversation is idle (not running) and return its events."""

    deadline = asyncio.get_running_loop().time() + timeout
    last_events: list[dict[str, Any]] = []
    while True:
        conversation = await kernel.get_conversation(conversation_id)
        events = await kernel.get_events(conversation_id)
        last_events = events
        if conversation is not None and conversation["state"] != "running":
            if any(
                item.get("kind") == ev.TURN_ENDED for item in events
            ):
                return events
        if asyncio.get_running_loop().time() > deadline:
            raise TimeoutError(
                f"turn did not settle in {timeout}s; state={conversation and conversation['state']!r}, "
                f"events={[item.get('kind') for item in last_events]}"
            )
        await asyncio.sleep(poll)


async def wait_for_state(
    kernel: Any,
    conversation_id: str,
    state: str,
    *,
    timeout: float = 10.0,
    poll: float = 0.01,
) -> dict[str, Any]:
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        conversation = await kernel.get_conversation(conversation_id)
        if conversation is not None and conversation["state"] == state:
            return conversation
        if asyncio.get_running_loop().time() > deadline:
            raise TimeoutError(f"conversation never reached state {state!r}")
        await asyncio.sleep(poll)


def events_of_kind(events: Sequence[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    return [item for item in events if item.get("kind") == kind]


__all__ = ["ScriptedModel", "events_of_kind", "wait_for_state", "wait_for_turn"]
