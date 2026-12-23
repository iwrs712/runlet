"""Tool execution and the durable ``tool`` events it reports.

A tool call is recorded durably under one ``call_id``: ``tool`` with
``status = running`` when it starts, and ``tool`` with its terminal status when
it ends. A call whose arguments fail schema validation is a retry, not a step of
the task: it is logged and returned to the model, but never written to the
durable transcript, so neither the rest of this turn nor a later turn sees it.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from ..core import events as ev
from ..core.control import ControlFlow, suspend
from ..core.messages import ARGUMENT_ERROR_TYPES
from ..core.tools import ToolCall, ToolContext, ToolDefinition, ToolResult
from .registry import ToolRegistry

logger = logging.getLogger(__name__)

_APPROVE_WORDS = frozenset({
    "yes", "y", "true", "1", "approve", "approved", "allow", "allowed",
    "ok", "proceed", "confirm", "confirmed", "accept", "accepted",
})
_REJECT_WORDS = frozenset({
    "no", "n", "false", "0", "reject", "rejected", "deny", "denied",
    "cancel", "cancelled", "canceled", "stop", "decline", "declined",
})


def approval_decision(answer: Any) -> bool | None:
    """Interpret a human approval answer as True (approve), False (reject), or None."""

    if isinstance(answer, bool):
        return answer
    if isinstance(answer, Mapping):
        for key in ("approved", "approve", "decision", "value", "answer", "confirm", "result"):
            if key in answer:
                return approval_decision(answer[key])
        return None
    if isinstance(answer, (list, tuple)) and len(answer) == 1:
        return approval_decision(answer[0])
    if isinstance(answer, str):
        lowered = answer.strip().lower()
        if lowered in _APPROVE_WORDS:
            return True
        if lowered in _REJECT_WORDS:
            return False
    return None

EventEmitter = Callable[..., Awaitable[None]]
FailureObserver = Callable[[dict[str, Any]], None]
HookCallback = Callable[..., Awaitable[None]]


class RegistryToolExecutor:
    """Execute registry calls and report each one as the turn's events."""

    def __init__(
        self,
        *,
        registry: ToolRegistry,
        context: ToolContext,
        emit: EventEmitter,
        ensure_active: Callable[[], None],
        before_tool: Callable[[], Awaitable[None]] | None = None,
        finish_check_command: str | None = None,
        stats: dict[str, Any] | None = None,
        on_failure: FailureObserver | None = None,
        on_tool_start: HookCallback | None = None,
        on_tool_end: HookCallback | None = None,
    ) -> None:
        self._registry = registry
        self._context = context
        self._emit = emit
        self._ensure_active = ensure_active
        self.before_tool = before_tool
        self.finish_check_command = finish_check_command
        self.stats = stats if stats is not None else {}
        self.stats.setdefault("workspace_mutated", False)
        self.stats.setdefault("tool_calls", 0)
        self.stats.setdefault("tool_ms", 0.0)
        self._on_failure = on_failure
        self._on_tool_start = on_tool_start
        self._on_tool_end = on_tool_end
        self._prefetched: dict[str, str] = {}

    @property
    def definitions(self) -> Sequence[ToolDefinition]:
        return self._registry.snapshot_definitions

    @property
    def stop_requested(self) -> bool:
        return False

    @property
    def workspace_mutated(self) -> bool:
        return bool(self.stats.get("workspace_mutated"))

    def note_workspace_mutated(self) -> None:
        self.stats["workspace_mutated"] = True

    def prefetch(self, call_id: str, content: str) -> None:
        self._prefetched[call_id] = content

    def take_prefetched(self) -> dict[str, str]:
        result = dict(self._prefetched)
        self._prefetched.clear()
        return result

    def clear_prefetched(self) -> None:
        self._prefetched.clear()

    async def _hook(self, callback: HookCallback | None, **kwargs: Any) -> None:
        if callback is None:
            return
        try:
            await callback(**kwargs)
        except Exception:  # noqa: BLE001 - hooks never fail a tool call
            logger.warning("tool hook failed", exc_info=True)

    async def _record(
        self,
        *,
        call_id: str,
        name: str,
        arguments: Any,
        output: Any,
        status: str,
        duration_ms: int = 0,
    ) -> None:
        await self._emit(
            ev.TOOL,
            call_id=call_id,
            name=name,
            input=arguments,
            output=output,
            status=status,
            duration_ms=duration_ms,
        )

    def _notify_failure(self, name: str, error_type: str | None, message: Any) -> None:
        if self._on_failure is not None:
            self._on_failure(
                {
                    "tool": name,
                    "error_type": error_type,
                    "message": message if isinstance(message, str) else str(message),
                }
            )

    async def _approval_gate(
        self,
        call: ToolCall,
        validated: Mapping[str, Any],
        definition: ToolDefinition,
        hook_base: Mapping[str, Any],
    ) -> ToolResult | None:
        """Park the turn for human approval; return a rejection result, or None to proceed."""

        payload = {
            "kind": "approval",
            "tool_call_id": call.id,
            "tool_name": call.name,
            "arguments": dict(validated),
            "note": definition.confirmation_note
            or f"Approve running tool {call.name} with these arguments?",
            "approve_label": "Approve",
            "reject_label": "Reject",
        }
        answer = suspend(call.id, payload)
        decision = approval_decision(answer)
        if decision is True:
            return None
        error_type = "approval_denied" if decision is False else "approval_invalid"
        message = (
            "The user rejected this tool call."
            if decision is False
            else "The approval answer could not be interpreted; expected approve or reject."
        )
        result = ToolResult(
            content=message,
            details={"tool_name": call.name, "arguments": dict(validated), "approved": False},
            is_error=True,
            error_type=error_type,
        )
        await self._hook(
            self._on_tool_start,
            arguments=dict(validated),
            **hook_base,
        )
        await self._hook(
            self._on_tool_end,
            status=ev.TOOL_REJECTED,
            duration_ms=0,
            error_type=error_type,
            output=result.as_dict(),
            arguments=dict(validated),
            **hook_base,
        )
        self._notify_failure(call.name, error_type, message)
        await self._record(
            call_id=call.id,
            name=call.name,
            arguments=dict(validated),
            output={"reason": error_type, "message": message},
            status=ev.TOOL_REJECTED,
        )
        return result

    async def invoke(self, call: ToolCall) -> str:
        self._ensure_active()
        arguments = dict(call.arguments)
        call_id = call.id
        definition = next(
            (item for item in self._registry.snapshot_definitions if item.name == call.name), None
        )
        read_only = bool(definition.read_only) if definition is not None else False
        if definition is None or not definition.read_only:
            self.stats["workspace_mutated"] = True
        validated, validation_error = self._registry.validate(call.name, arguments)
        if validation_error is not None:
            error_type = str(validation_error.get("error_type") or "schema_validation_error")
            self._notify_failure(
                call.name,
                error_type,
                validation_error.get("error") or "Invalid tool arguments",
            )
            if error_type in ARGUMENT_ERROR_TYPES:
                logger.warning(
                    "rejected invalid tool call tool=%s error_type=%s errors=%s",
                    call.name,
                    error_type,
                    json.dumps(validation_error.get("validation_errors") or [], ensure_ascii=False),
                    extra={
                        "conversation_id": self._context.conversation_id,
                        "turn_id": self._context.turn_id,
                        "call_id": call_id,
                    },
                )
            else:
                await self._record(
                    call_id=call_id,
                    name=call.name,
                    arguments=arguments,
                    output={
                        "reason": "invalid_tool_arguments",
                        "validation_errors": validation_error.get("validation_errors", []),
                    },
                    status=ev.TOOL_REJECTED,
                )
            return json.dumps(validation_error, ensure_ascii=False)

        hook_base = {
            "conversation_id": self._context.conversation_id,
            "turn_id": self._context.turn_id,
            "call_id": call_id,
            "name": call.name,
            "read_only": read_only,
        }
        if definition is not None and definition.requires_confirmation:
            rejection = await self._approval_gate(call, validated or {}, definition, hook_base)
            if rejection is not None:
                return rejection.as_model_message()

        if self.before_tool is not None:
            await self.before_tool()
        await self._hook(self._on_tool_start, arguments=validated or arguments, **hook_base)
        await self._emit(
            ev.TOOL,
            call_id=call_id,
            name=call.name,
            input=validated,
            status=ev.TOOL_RUNNING,
        )
        tool_started = time.perf_counter()
        try:
            result = await self._registry.call(
                call.name, validated or {}, self._context.with_call(call_id)
            )
        except ControlFlow:
            # A suspending tool parks the turn; the loop re-raises the control
            # flow, so the ``tool`` event is completed when it resumes.
            self._record_tool_time(tool_started)
            await self._hook(
                self._on_tool_end,
                status=ev.TOOL_ERROR,
                duration_ms=max(0, round((time.perf_counter() - tool_started) * 1000)),
                error_type="suspended",
                output=None,
                arguments=validated or arguments,
                **hook_base,
            )
            raise
        except Exception as exc:
            self._record_tool_time(tool_started)
            await self._hook(
                self._on_tool_end,
                status=ev.TOOL_ERROR,
                duration_ms=max(0, round((time.perf_counter() - tool_started) * 1000)),
                error_type=type(exc).__name__,
                output=str(exc),
                arguments=validated or arguments,
                **hook_base,
            )
            raise
        duration_ms = max(0, round((time.perf_counter() - tool_started) * 1000))
        self._record_tool_time(tool_started)
        if result.defer_completion and not result.is_error:
            await self._hook(
                self._on_tool_end,
                status=ev.TOOL_OK,
                duration_ms=duration_ms,
                error_type=None,
                output=result.as_dict(),
                arguments=validated or arguments,
                **hook_base,
            )
            return result.as_model_message()
        result_dict = result.as_dict()
        if result.is_error:
            self._notify_failure(
                call.name,
                result_dict.get("error_type"),
                result_dict.get("content") or result_dict.get("error") or "Tool failed",
            )
        await self._record(
            call_id=call_id,
            name=call.name,
            arguments=validated,
            output=result_dict,
            status=ev.TOOL_ERROR if result.is_error else ev.TOOL_OK,
            duration_ms=duration_ms,
        )
        await self._hook(
            self._on_tool_end,
            status=ev.TOOL_ERROR if result.is_error else ev.TOOL_OK,
            duration_ms=duration_ms,
            error_type=result_dict.get("error_type"),
            output=result_dict,
            arguments=validated or arguments,
            **hook_base,
        )
        return result.as_model_message()

    def _record_tool_time(self, started: float) -> None:
        elapsed = max(0.0, time.perf_counter() - started)
        self.stats["tool_ms"] = float(self.stats.get("tool_ms") or 0.0) + elapsed * 1000.0
        self.stats["tool_calls"] = int(self.stats.get("tool_calls") or 0) + 1

    async def reject(self, call: ToolCall, *, reason: str) -> str:
        self._ensure_active()
        result = ToolResult(
            content=f"Tool call was not executed: {reason}",
            details={"tool_name": call.name, "reason": reason},
            is_error=True,
            error_type="tool_call_rejected",
        )
        await self._record(
            call_id=call.id,
            name=call.name,
            arguments=dict(call.arguments),
            output={"reason": reason},
            status=ev.TOOL_REJECTED,
        )
        return result.as_model_message()


__all__ = ["RegistryToolExecutor", "approval_decision"]
