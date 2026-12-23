"""The tool loop: a plain state machine instead of a graph.

One model/tool ReAct loop per turn. The four steps are ``before_model``,
``model``, ``tools`` and ``guard``. A tool that needs the human raises
``Suspended``; the loop turns it into a :class:`LoopSnapshot` the runner stores
with the turn's ending, and resumes only that call when the human answers.

The loop is durable by checkpointing: after every model round and every tool
round it calls the ``checkpoint(state, phase)`` callback. A crashed turn is
resumed from the last checkpoint and the durable tool events (see
``Runlet.recover_stale``). Checkpoints store the model-visible messages
and the loop's guard state, never request-scoped values.
"""

from __future__ import annotations

import asyncio
import copy
import json
import re
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, TypedDict

from .control import ControlFlow, Suspended, resuming
from .guardrails import (
    LoopLimitExceeded,
    check_model_round,
    next_continuation_nudge,
    note_tool_result,
)
from .messages import (
    is_argument_error_content,
    message_dict,
    parse_tool_call,
    tool_result_payload,
)
from .tools import ToolCall, ToolExecutor

_END = "__end__"

#: A coding turn gets one repair round after a failed type check.
MAX_FINISH_CHECKS = 2


class AgentLoopState(TypedDict, total=False):
    messages: list[dict[str, Any]]
    continue_required: bool
    stop_requested: bool
    finish_reason: str
    task_completed: bool
    finish_diagnostic: dict[str, Any]
    usage: dict[str, Any]
    workspace_mutated: bool
    continuation_nudges: int
    finish_checks: int
    transient_tool_calls: list[str]
    tool_failure_streak: dict[str, Any] | None


ModelStep = Callable[[AgentLoopState], Awaitable[AgentLoopState]]
CheckpointFn = Callable[[dict[str, Any], str], Awaitable[None]]


@dataclass(frozen=True)
class BeforeModelResult:
    """What one ``BeforeModel`` hook contributes to its model request."""

    messages: Sequence[Mapping[str, Any]] | None = None
    instruction: str | None = None
    state: Mapping[str, Any] = field(default_factory=dict)
    stop_reason: str | None = None
    stop_detail: Mapping[str, Any] = field(default_factory=dict)


BeforeModel = Callable[[AgentLoopState], Awaitable[BeforeModelResult | None]]


@dataclass(frozen=True)
class LoopSnapshot:
    """Everything a parked loop needs to continue. JSON round-trippable."""

    state: dict[str, Any]
    #: Tool results this round already produced, keyed by call id.
    done: dict[str, str]
    #: The call the turn parked on.
    pending: str
    #: The ``Suspended`` payload: kind, questions, ...
    payload: dict[str, Any]
    version: int = 1

    def to_json(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "state": copy.deepcopy(self.state),
            "done": dict(self.done),
            "pending": self.pending,
            "payload": copy.deepcopy(self.payload),
        }

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> "LoopSnapshot":
        if not isinstance(value, Mapping):
            raise ValueError("a suspension must be an object")
        version = int(value.get("version") or 0)
        if version != 1:
            raise ValueError(f"unsupported suspension version: {version!r}")
        state = value.get("state")
        done = value.get("done")
        payload = value.get("payload")
        pending = str(value.get("pending") or "")
        if not isinstance(state, Mapping) or not pending:
            raise ValueError("a suspension is missing its loop state")
        return cls(
            state=copy.deepcopy(dict(state)),
            done={str(key): str(text) for key, text in dict(done or {}).items()},
            pending=pending,
            payload=copy.deepcopy(dict(payload or {})),
        )


@dataclass(frozen=True)
class Resume:
    snapshot: LoopSnapshot
    value: Any


class LoopSuspended(ControlFlow):
    """The loop parked on a tool that needs the human."""

    def __init__(self, snapshot: LoopSnapshot) -> None:
        super().__init__("turn suspended")
        self.snapshot = snapshot


@dataclass
class _Ctx:
    model_step: ModelStep
    tool_executor: ToolExecutor
    cancel_event: Any
    repeated_failure_limit: int
    before_model: BeforeModel | None
    checkpoint: CheckpointFn | None


def _cancelled(cancel_event: Any) -> bool:
    return bool(getattr(cancel_event, "is_set", lambda: False)())


def _fallback_failure(call: ToolCall, exc: Exception) -> str:
    return json.dumps(
        {
            "content": str(exc) or type(exc).__name__,
            "is_error": True,
            "error_type": "tool_execution_error",
        },
        ensure_ascii=False,
    )


def _tool_text(content: str) -> str:
    payload = tool_result_payload(content)
    if payload is not None and isinstance(payload.get("content"), str):
        return payload["content"]
    return content


def bash_exit_code(content: str) -> int | None:
    """The exit code the bash tool renders as its first line."""

    text = _tool_text(content).lstrip()
    first = text.splitlines()[0] if text else ""
    match = re.match(r"exit_code:\s*(-?\d+)", first)
    return int(match.group(1)) if match else None


def _persistable(state: Mapping[str, Any]) -> dict[str, Any]:
    excluded = {
        "model_context",
        "finish_reason",
        "finish_diagnostic",
        "task_completed",
        "repeat_failure_reminder",
    }
    return {
        key: copy.deepcopy(value)
        for key, value in state.items()
        if key not in excluded and _jsonable(value)
    }


def _jsonable(value: Any) -> bool:
    try:
        json.dumps(value, ensure_ascii=False)
        return True
    except (TypeError, ValueError):
        return False


def _tool_message(call: ToolCall, content: str) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call.id, "name": call.name, "content": content}


def _prune_calls(state: dict[str, Any], ids: set[str]) -> None:
    """Drop argument-invalid calls and their error results from the messages."""

    if not ids:
        return
    kept_messages: list[dict[str, Any]] = []
    for message in state.get("messages") or []:
        msg = message_dict(message)
        if msg.get("role") == "tool":
            if str(msg.get("tool_call_id") or "") in ids:
                continue
            kept_messages.append(msg)
            continue
        calls = msg.get("tool_calls")
        if isinstance(calls, list) and calls:
            kept_calls = [
                call
                for call in calls
                if not (isinstance(call, Mapping) and str(call.get("id") or "") in ids)
            ]
            if len(kept_calls) != len(calls):
                if not kept_calls and not str(msg.get("content") or "").strip():
                    continue
                msg = {**msg}
                if kept_calls:
                    msg["tool_calls"] = kept_calls
                else:
                    msg.pop("tool_calls", None)
        kept_messages.append(msg)
    state["messages"] = kept_messages


class ToolLoop:
    """Run one model/tool loop until it settles, stops, or parks."""

    def __init__(
        self,
        *,
        mutating_tools: frozenset[str] = frozenset({"write", "edit", "bash"}),
        exit_code_of: Callable[[str], int | None] = bash_exit_code,
        concurrent: bool = True,
    ) -> None:
        self._mutating_tools = mutating_tools
        self._exit_code_of = exit_code_of
        self._concurrent = bool(concurrent)

    async def run(
        self,
        *,
        initial_messages: Sequence[Mapping[str, Any]] | None = None,
        model_step: ModelStep,
        tool_executor: ToolExecutor,
        cancel_event: Any,
        repeated_failure_limit: int = 3,
        before_model: BeforeModel | None = None,
        resume: Resume | None = None,
        initial_state: Mapping[str, Any] | None = None,
        start_step: str | None = None,
        done: Mapping[str, str] | None = None,
        checkpoint: CheckpointFn | None = None,
    ) -> AgentLoopState:
        ctx = _Ctx(
            model_step=model_step,
            tool_executor=tool_executor,
            cancel_event=cancel_event,
            repeated_failure_limit=max(1, int(repeated_failure_limit)),
            before_model=before_model,
            checkpoint=checkpoint,
        )
        if resume is not None:
            state = copy.deepcopy(resume.snapshot.state)
            with resuming(resume.snapshot.pending, resume.value):
                step = await self._tools(
                    state,
                    ctx,
                    done=dict(resume.snapshot.done),
                    require=resume.snapshot.pending,
                )
        elif initial_state is not None:
            state = copy.deepcopy(dict(initial_state))
            state.setdefault("messages", [])
            state.setdefault("stop_requested", False)
            state.setdefault("transient_tool_calls", [])
            state.setdefault("tool_failure_streak", None)
            step = start_step or "before_model"
            if step == "tools":
                step = await self._tools(state, ctx, done=done or {})
            elif step not in {"before_model", "guard"}:
                step = "before_model"
        else:
            state = {
                "messages": [message_dict(message) for message in (initial_messages or [])],
                "stop_requested": False,
                "transient_tool_calls": [],
                "tool_failure_streak": None,
            }
            step = "before_model"
            await self._checkpoint(state, ctx, "before_model")

        rounds = 0
        while step != _END:
            if step == "model":
                rounds += 1
                check_model_round(rounds)
                step = await self._model(state, ctx)
            elif step == "before_model":
                step = await self._before_model(state, ctx)
            elif step == "tools":
                step = await self._tools(state, ctx)
            elif step == "guard":
                step = await self._guard(state, ctx)
            else:
                raise RuntimeError(f"unknown loop step: {step!r}")
        if state.get("transient_tool_calls"):
            _prune_calls(state, set(state["transient_tool_calls"]))
            state["transient_tool_calls"] = []
        state.pop("model_context", None)
        return state  # type: ignore[return-value]

    async def _checkpoint(self, state: Mapping[str, Any], ctx: _Ctx, phase: str) -> None:
        if ctx.checkpoint is not None:
            await ctx.checkpoint(_persistable(state), phase)

    async def _before_model(self, state: dict[str, Any], ctx: _Ctx) -> str:
        hook = ctx.before_model
        if hook is None:
            state["model_context"] = {}
            state.pop("repeat_failure_reminder", None)
            return "model"
        patch = await hook(dict(state))
        state.pop("repeat_failure_reminder", None)
        if patch is None:
            state["model_context"] = {}
            return "model"
        if patch.state:
            state.update(dict(patch.state))
        model_context: dict[str, Any] = {}
        if patch.messages is not None:
            model_context["messages"] = [message_dict(message) for message in patch.messages]
        if patch.instruction:
            model_context["model_instruction"] = patch.instruction
        state["model_context"] = model_context
        if patch.stop_reason:
            state["finish_reason"] = patch.stop_reason
            state["finish_diagnostic"] = dict(patch.stop_detail)
            return _END
        return "model"

    async def _model(self, state: dict[str, Any], ctx: _Ctx) -> str:
        model_state = dict(state)
        model_state["messages"] = [message_dict(message) for message in state.get("messages", [])]
        model_context = state.pop("model_context", None)
        if isinstance(model_context, Mapping):
            model_state.update(model_context)
        result = dict(await ctx.model_step(model_state) or {})
        messages = [message_dict(message) for message in (result.pop("messages", None) or [])]
        context = result.pop("context", None)
        if context is not None:
            base = [message_dict(message) for message in context]
            state["messages"] = [*base, *messages]
        else:
            state["messages"] = [*(state.get("messages") or []), *messages]
        for key, value in result.items():
            if key == "model_context":
                continue
            state[key] = value
        route = self._route_after_model(state, ctx)
        last = state["messages"][-1] if state.get("messages") else None
        has_calls = last is not None and bool(message_dict(last).get("tool_calls"))
        await self._checkpoint(state, ctx, "tools" if has_calls else "guard")
        return route

    def _route_after_model(self, state: Mapping[str, Any], ctx: _Ctx) -> str:
        if _cancelled(ctx.cancel_event):
            return _END
        if state.get("stop_requested"):
            return _END
        messages = state.get("messages") or []
        last = messages[-1] if messages else None
        if last is not None and message_dict(last).get("tool_calls"):
            return "tools"
        return "guard"

    async def _invoke_tool(self, call: ToolCall, tool_executor: ToolExecutor) -> str:
        try:
            content = await tool_executor.invoke(call)
        except ControlFlow:
            raise
        except Exception as exc:  # a tool failure is a result, not a crash
            content = _fallback_failure(call, exc)
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False, default=str)
        return content

    async def _reject_tool(self, call: ToolCall, tool_executor: ToolExecutor, *, reason: str) -> str:
        content = await tool_executor.reject(call, reason=reason)
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False, default=str)
        return content

    async def _tools(
        self,
        state: dict[str, Any],
        ctx: _Ctx,
        *,
        done: Mapping[str, str] | None = None,
        require: str | None = None,
    ) -> str:
        messages = list(state.get("messages") or [])
        if not messages:
            return _END
        last = message_dict(messages[-1])
        raw_calls = last.get("tool_calls")
        calls = raw_calls if isinstance(raw_calls, list) else []
        if not calls:
            return _END

        parsed = [
            parse_tool_call(call, index)
            for index, call in enumerate(calls)
            if isinstance(call, Mapping)
        ]
        if require is not None and require not in {call.id for call, _ in parsed}:
            raise RuntimeError("resume did not reach the pending call")

        prior = dict(done or {})
        take_prefetched = getattr(ctx.tool_executor, "take_prefetched", None)
        if callable(take_prefetched):
            prior = {**take_prefetched(), **prior}
        definitions = {definition.name: definition for definition in ctx.tool_executor.definitions}
        mutated = any(name in self._mutating_tools for _, name in parsed)

        tool_messages: list[dict[str, Any]] = []
        results: dict[str, str] = {}
        position = 0
        try:
            while position < len(parsed):
                call, name = parsed[position]
                if call.id in prior:
                    tool_messages.append(_tool_message(call, prior[call.id]))
                    position += 1
                    continue
                definition = definitions.get(name)
                if (
                    not self._concurrent
                    or definition is None
                    or not definition.read_only
                    or definition.requires_confirmation
                ):
                    content = await self._invoke_tool(call, ctx.tool_executor)
                    results[call.id] = content
                    tool_messages.append(_tool_message(call, content))
                    position += 1
                    continue
                group: list[ToolCall] = []
                while position < len(parsed):
                    next_call, next_name = parsed[position]
                    if next_call.id in prior:
                        break
                    next_definition = definitions.get(next_name)
                    if (
                        next_definition is None
                        or not next_definition.read_only
                        or next_definition.requires_confirmation
                    ):
                        break
                    group.append(next_call)
                    position += 1
                try:
                    contents = await asyncio.gather(
                        *(self._invoke_tool(item, ctx.tool_executor) for item in group)
                    )
                except Suspended:
                    raise RuntimeError("a read-only tool suspended the turn") from None
                for item, content in zip(group, contents):
                    results[item.id] = content
                    tool_messages.append(_tool_message(item, content))
        except Suspended as parked:
            payload = dict(parked.payload)
            call_id = str(payload.get("tool_call_id") or "")
            if not call_id:
                raise RuntimeError("a suspension carried no tool call id") from None
            raise LoopSuspended(
                LoopSnapshot(
                    state=_persistable(state),
                    done={**prior, **results},
                    pending=call_id,
                    payload=payload,
                )
            ) from None

        if require is not None and require not in results:
            raise RuntimeError("resume did not reach the pending call")

        state["messages"] = [*messages, *tool_messages]
        state["stop_requested"] = _cancelled(ctx.cancel_event)
        state["continuation_nudges"] = 0
        state["workspace_mutated"] = bool(state.get("workspace_mutated") or mutated)

        contents = {
            str(message.get("tool_call_id") or ""): str(message.get("content") or "")
            for message in tool_messages
        }
        streak = state.get("tool_failure_streak")
        for call, _name in parsed:
            content = contents.get(call.id)
            if content is None:
                continue
            streak = note_tool_result(streak, call, content)
        state["tool_failure_streak"] = streak

        invalid_ids = {
            call.id
            for call, _name in parsed
            if call.id in contents and is_argument_error_content(contents[call.id])
        }
        previous = set(state.get("transient_tool_calls") or [])
        if invalid_ids:
            older = previous - invalid_ids
            if older:
                _prune_calls(state, older)
            state["transient_tool_calls"] = sorted(invalid_ids)
        else:
            if previous:
                _prune_calls(state, previous)
            state["transient_tool_calls"] = []
        await self._checkpoint(state, ctx, "guard")
        return "guard"

    async def _guard(self, state: dict[str, Any], ctx: _Ctx) -> str:
        if _cancelled(ctx.cancel_event) or state.get("stop_requested"):
            return _END

        streak = state.get("tool_failure_streak") or {}
        count = int(streak.get("count") or 0)
        if count >= ctx.repeated_failure_limit:
            if not streak.get("reminded"):
                streak = {**streak, "reminded": True, "reminded_at_count": count}
                state["tool_failure_streak"] = streak
                state["repeat_failure_reminder"] = {
                    "tool_name": str(streak.get("tool_name") or "tool"),
                    "error_type": str(streak.get("error_type") or "error"),
                    "count": count,
                }
                return "before_model"
            if count > int(streak.get("reminded_at_count") or count):
                state["finish_reason"] = "stuck"
                state["task_completed"] = False
                state["continue_required"] = False
                state["finish_diagnostic"] = {
                    "tool_name": streak.get("tool_name"),
                    "error_type": streak.get("error_type"),
                    "failure_count": count,
                }
                return _END

        messages = state.get("messages") or []
        last_message = message_dict(messages[-1]) if messages else {}
        if last_message.get("role") == "tool":
            return "before_model"
        if state.get("continue_required"):
            nudges = next_continuation_nudge(int(state.get("continuation_nudges", 0)))
            if nudges is None:
                return _END
            state["continuation_nudges"] = nudges
            return "before_model"
        checked = await self._finish_check(state, ctx)
        if checked is not None:
            return checked
        state["task_completed"] = True
        return _END

    async def _finish_check(self, state: dict[str, Any], ctx: _Ctx) -> str | None:
        """Run the role's finish check before the turn is allowed to end.

        Runs as a real bash tool call so it appears in the transcript. A failure
        sends the compiler's words back to the model; the last failure ends the
        turn as ``type_check_failed``.
        """

        command = getattr(ctx.tool_executor, "finish_check_command", None)
        attempts = int(state.get("finish_checks", 0))
        if not command or not state.get("workspace_mutated") or attempts >= MAX_FINISH_CHECKS:
            return None

        call = ToolCall(
            id=f"finish-check-{uuid.uuid4().hex[:12]}",
            name="bash",
            arguments={
                "command": command,
                "description": "Type check the project",
                "timeoutMs": 120_000,
            },
        )
        content = await self._invoke_tool(call, ctx.tool_executor)
        assistant = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(dict(call.arguments), ensure_ascii=False),
                    },
                }
            ],
        }
        state["messages"] = [
            *(state.get("messages") or []),
            assistant,
            _tool_message(call, content),
        ]
        state["finish_checks"] = attempts + 1
        if self._exit_code_of(content) == 0:
            state["task_completed"] = True
            return _END
        if attempts + 1 >= MAX_FINISH_CHECKS:
            state["task_completed"] = False
            state["finish_reason"] = "type_check_failed"
            state["finish_diagnostic"] = {
                "tool_name": "typecheck",
                "output": _tool_text(content)[:1200],
            }
            return _END
        return "before_model"


__all__ = [
    "AgentLoopState",
    "BeforeModel",
    "BeforeModelResult",
    "CheckpointFn",
    "LoopLimitExceeded",
    "LoopSnapshot",
    "LoopSuspended",
    "MAX_FINISH_CHECKS",
    "ModelStep",
    "Resume",
    "ToolLoop",
    "bash_exit_code",
]
