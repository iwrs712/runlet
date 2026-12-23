"""Execution of one admitted turn: model rounds, tools, durability, ending."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import time
import uuid
from collections.abc import Awaitable, Mapping, Sequence
from typing import Any

from ..core import events as ev
from ..core.control import TurnCancelled
from ..core.events import Event, json_safe
from ..core.guardrails import LoopLimitExceeded
from ..core.loop import (
    AgentLoopState,
    BeforeModelResult,
    LoopSnapshot,
    LoopSuspended,
    Resume,
    ToolLoop,
)
from ..core.messages import message_dict, visible_text
from ..core.retry import (
    ModelError,
    is_retryable,
    is_throttled,
    retry_budget,
    retry_delay_seconds,
)
from ..core.tools import ToolContext, ToolProvider
from ..ports.bus import EventBus
from ..ports.model import ModelClient
from ..ports.sandbox import Sandbox, SandboxUnavailable
from ..ports.storage import Checkpoint, Conversation, Store
from ..tools.executor import RegistryToolExecutor
from ..tools.registry import ToolRegistry
from .config import RunletConfig, call_hook
from .history import project_history
from .recovery import ensure_recovered_message, recover_turn_tools
from .state import StoreConversationState

logger = logging.getLogger(__name__)

_CONTINUATION_NUDGE = (
    "There is still unfinished work in this turn. Continue using tools to finish it. "
    "Do not give a final summary until the remaining items are complete."
)


def answer_value(turn_input: Mapping[str, Any]) -> Any:
    """The value a suspended tool call resumes with.

    Structured ``answers`` (a mapping, or a positional list) are preserved so
    ``ask_user`` fields and approval decisions keep their types; plain text
    remains the legacy single-value form.
    """

    answers = turn_input.get("answers")
    if isinstance(answers, Mapping):
        return dict(answers)
    if isinstance(answers, list):
        return list(answers)
    if turn_input.get("answer") is not None:
        return turn_input.get("answer")
    if turn_input.get("text"):
        return str(turn_input.get("text"))
    return json.dumps(dict(turn_input), ensure_ascii=False)


def question_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    data = {key: value for key, value in payload.items() if key != "tool_call_id"}
    data["kind"] = str(data.get("kind") or "ask_user")
    if payload.get("tool_call_id"):
        data["call_id"] = payload.get("tool_call_id")
    return data


def repeated_failure_instruction(reminder: Mapping[str, Any]) -> str:
    tool_name = str(reminder.get("tool_name") or "tool")
    error_type = str(reminder.get("error_type") or "error")
    count = int(reminder.get("count") or 0)
    return (
        f"The tool {tool_name} has failed {count} times in a row in this turn with the same "
        f"arguments and the same error ({error_type}). Calling it again the same way will "
        "not work. Change the arguments or the approach, use another tool, or stop and "
        "explain the problem; one more identical failure ends the turn."
    )


def checkpoint_state(state: Mapping[str, Any]) -> dict[str, Any]:
    excluded = {
        "model_context",
        "model_instruction",
        "repeat_failure_reminder",
        "finish_reason",
        "finish_diagnostic",
        "task_completed",
    }
    return {key: json_safe(value) for key, value in state.items() if key not in excluded}


async def _await_cancellable(awaitable: Awaitable[Any], signal: asyncio.Event | None) -> Any:
    """Await a coroutine, raising TurnCancelled as soon as ``signal`` is set."""

    if signal is None:
        return await awaitable
    if signal.is_set():
        if inspect.iscoroutine(awaitable):
            awaitable.close()
        raise TurnCancelled("turn cancelled")
    operation = asyncio.ensure_future(awaitable)
    cancellation = asyncio.create_task(signal.wait())
    try:
        done, _pending = await asyncio.wait(
            {operation, cancellation}, return_when=asyncio.FIRST_COMPLETED
        )
        if operation in done:
            return operation.result()
        operation.cancel()
        await asyncio.gather(operation, return_exceptions=True)
        raise TurnCancelled("turn cancelled")
    except asyncio.CancelledError:
        operation.cancel()
        await asyncio.gather(operation, return_exceptions=True)
        raise
    finally:
        cancellation.cancel()
        await asyncio.gather(cancellation, return_exceptions=True)


async def settle_turn(
    store: Store,
    bus: EventBus,
    config: RunletConfig,
    conversation_id: str,
    turn_id: str,
    *,
    outcome: str,
    reason: str | None = None,
    detail: Any = None,
    usage: Mapping[str, Any] | None = None,
    timings: Mapping[str, Any] | None = None,
    suspension: Mapping[str, Any] | None = None,
) -> None:
    """Write ``turn.ended``, publish it and notify the application hook."""

    event = await store.finish_turn(
        conversation_id,
        turn_id,
        outcome=outcome,
        reason=reason,
        detail=detail,
        usage=usage,
        timings=timings,
        suspension=suspension,
    )
    if event is None:
        return
    await bus.publish(conversation_id, event.to_dict())
    await call_hook(
        config,
        "on_turn_end",
        conversation_id=conversation_id,
        turn_id=turn_id,
        outcome=outcome,
        reason=reason,
        detail=detail,
        usage=dict(usage or {}),
        timings=dict(timings or {}),
    )


class TurnRunner:
    """Drive one admitted turn from ``turn.started`` to ``turn.ended``."""

    def __init__(
        self,
        *,
        store: Store,
        bus: EventBus,
        config: RunletConfig,
        model: ModelClient,
        providers: Sequence[ToolProvider],
        tool_loop: ToolLoop,
        instance_id: str,
        conversation: Conversation,
        started: Event,
        suspension: Mapping[str, Any] | None,
        signal: asyncio.Event,
        recovering: bool = False,
    ) -> None:
        self.store = store
        self.bus = bus
        self.config = config
        self.model = model
        self.providers = tuple(providers)
        self.loop = tool_loop
        self.instance_id = instance_id
        self.conversation = conversation
        self.started = started
        self.suspension = dict(suspension) if suspension else None
        self.signal = signal
        self.recovering = recovering
        self.conversation_id = conversation.id
        self.turn_id = started.turn_id
        self.wall_started = 0.0
        self.model_stats: dict[str, Any] = {"model_calls": 0, "llm_ms": 0.0}
        self.tool_stats: dict[str, Any] = {
            "workspace_mutated": False,
            "tool_calls": 0,
            "tool_ms": 0.0,
        }
        self.usage_totals: dict[str, int] = {}
        self.tool_context: ToolContext | None = None
        self.registry: ToolRegistry | None = None
        self.executor: RegistryToolExecutor | None = None
        self.model_name: str | None = None
        self.call_attempt = uuid.uuid4().hex[:12]
        self.call_counter = 0
        self.sandbox_ready = asyncio.Event()
        self.sandbox_error: BaseException | None = None

    # -- Small helpers -----------------------------------------------------

    def _ensure_active(self) -> None:
        if self.signal.is_set():
            raise TurnCancelled("turn cancelled")

    def _system_prompt(self) -> str:
        prompt = self.config.system_prompt
        if callable(prompt):
            prompt = prompt(self.conversation)
        return str(prompt or "")

    def _model_name(self) -> str | None:
        meta = self.conversation.meta
        override = meta.get("model") if isinstance(meta, Mapping) else None
        return str(override) if override else self.config.model_name

    def _timings(self) -> dict[str, Any]:
        duration_ms = max(0.0, (time.perf_counter() - self.wall_started) * 1000.0)
        llm_ms = float(self.model_stats.get("llm_ms") or 0.0)
        tool_ms = float(self.tool_stats.get("tool_ms") or 0.0)
        return {
            "duration_ms": round(duration_ms, 3),
            "llm_ms": round(llm_ms, 3),
            "tool_ms": round(tool_ms, 3),
            "non_llm_ms": round(max(0.0, duration_ms - llm_ms), 3),
            "model_calls": int(self.model_stats.get("model_calls") or 0),
            "tool_calls": int(self.tool_stats.get("tool_calls") or 0),
        }

    async def _emit_live(self, event_kind: str, **data: Any) -> None:
        if event_kind not in self.config.vocabulary.live:
            raise ValueError(f"{event_kind!r} is not a live frame kind")
        await self.bus.publish(
            self.conversation_id,
            ev.live_output(self.turn_id, event_kind, data, role=ev.ASSISTANT),
        )

    async def _emit(self, event_kind: str, **data: Any) -> None:
        """Persist and publish one durable event (or a live frame)."""

        # Named ``event_kind``: a question payload carries its own ``kind``.
        if event_kind in self.config.vocabulary.live:
            await self._emit_live(event_kind, **data)
            return
        if event_kind not in self.config.vocabulary.durable:
            raise ValueError(f"Unknown event kind: {event_kind!r}")
        role = (
            ev.ASSISTANT if event_kind in {ev.MESSAGE, ev.TOOL, ev.QUESTION} else ev.SYSTEM
        )
        event = await self.store.append_event(
            self.conversation_id, event_kind, turn_id=self.turn_id, role=role, data=data
        )
        await self.bus.publish(self.conversation_id, event.to_dict())

    async def _call_hook(self, hook_name: str, **kwargs: Any) -> None:
        await call_hook(self.config, hook_name, **kwargs)

    async def _on_tool_start(self, **kwargs: Any) -> None:
        await self._call_hook("on_tool_start", **kwargs)

    async def _on_tool_end(self, **kwargs: Any) -> None:
        await self._call_hook("on_tool_end", **kwargs)

    async def _heartbeat(self) -> None:
        lease = max(0.2, float(self.config.lease_seconds))
        interval = max(0.05, min(float(self.config.heartbeat_seconds), lease / 2))
        while not self.signal.is_set():
            await asyncio.sleep(interval)
            if self.signal.is_set():
                return
            try:
                ok = await self.store.touch_lease(
                    self.conversation_id, self.turn_id, self.instance_id, lease
                )
                if not ok:
                    logger.warning("lease lost for turn %s; stopping local execution", self.turn_id)
                    self.signal.set()
                    return
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - a missed heartbeat retries
                logger.warning("heartbeat failed for turn %s", self.turn_id, exc_info=True)

    async def _watch_cancel(self) -> None:
        while not self.signal.is_set():
            await asyncio.sleep(0.5)
            try:
                if await self.store.cancel_requested(self.conversation_id, self.turn_id):
                    self.signal.set()
                    return
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                pass

    async def _prepare_sandbox(self, tool_context: ToolContext) -> None:
        try:
            provider = self.config.sandbox
            assert provider is not None
            sandbox: Sandbox | None = None
            meta = self.conversation.meta
            stored_id = meta.get("sandbox_id") if isinstance(meta, Mapping) else None
            if stored_id:
                try:
                    sandbox = await provider.connect(str(stored_id))
                except Exception:  # noqa: BLE001 - a gone sandbox is recreated
                    sandbox = None
            if sandbox is None:
                sandbox = await provider.create(
                    conversation_id=self.conversation_id,
                    metadata={"conversation_id": self.conversation_id},
                )
                await self.store.update_meta(
                    self.conversation_id, {"sandbox_id": sandbox.id}
                )
            await sandbox.make_dir(self.conversation.working_dir)
            tool_context.sandbox = sandbox
        except BaseException as exc:  # noqa: BLE001
            self.sandbox_error = exc
        finally:
            self.sandbox_ready.set()

    async def _before_tool(self) -> None:
        await _await_cancellable(self.sandbox_ready.wait(), self.signal)
        if self.sandbox_error is not None:
            raise SandboxUnavailable(f"sandbox preparation failed: {self.sandbox_error}")

    async def _checkpoint(self, state: Mapping[str, Any], phase: str) -> None:
        await self.store.save_checkpoint(
            self.conversation_id, self.turn_id, phase=phase, state=state
        )

    async def _finish(
        self,
        *,
        outcome: str,
        reason: str | None = None,
        detail: Any = None,
        suspension: Mapping[str, Any] | None = None,
    ) -> None:
        await settle_turn(
            self.store,
            self.bus,
            self.config,
            self.conversation_id,
            self.turn_id,
            outcome=outcome,
            reason=reason,
            detail=detail,
            usage=self.usage_totals,
            timings=self._timings(),
            suspension=suspension,
        )

    # -- Model round -------------------------------------------------------

    async def _model_step(self, state: AgentLoopState) -> dict[str, Any]:
        assert self.model is not None
        assert self.registry is not None
        assert self.tool_context is not None
        messages = [message_dict(item) for item in state.get("messages") or []]
        system_prompt = self._system_prompt()
        instruction = state.get("model_instruction")
        if isinstance(instruction, str) and instruction.strip():
            system_prompt = "\n\n".join(
                part for part in (system_prompt, instruction.strip()) if part
            )
        tools = self.registry.definitions
        self.call_counter += 1
        call_id = f"{self.call_attempt}-{self.call_counter}"
        throttle_attempts = 0
        transient_attempts = 0
        message: dict[str, Any] | None = None
        usage: dict[str, Any] = {}
        served_model: str | None = None
        visible_parts: list[str] = []
        reasoning_parts: list[str] = []
        call_duration_ms = 0.0
        while True:
            self._ensure_active()
            visible_parts = []
            reasoning_parts = []
            message = None
            usage = {}
            served_model = None
            attempt_started = time.perf_counter()

            async def consume_once() -> None:
                nonlocal message, usage, served_model
                assert self.model is not None
                async for item in self.model.stream(
                    messages,
                    tools,
                    model=self.model_name,
                    system_prompt=system_prompt,
                ):
                    self._ensure_active()
                    if not isinstance(item, Mapping):
                        continue
                    kind = item.get("type")
                    if kind == "text_delta":
                        text = str(item.get("content") or "")
                        if text:
                            visible_parts.append(text)
                            await self._emit_live(ev.DELTA_TEXT, text=text)
                    elif kind == "reasoning_delta":
                        text = str(item.get("content") or "")
                        if text:
                            reasoning_parts.append(text)
                            await self._emit_live(ev.DELTA_REASONING, text=text)
                    elif kind == "done":
                        message = dict(item.get("message") or {})
                        raw_usage = item.get("usage") or message.get("usage") or {}
                        usage = dict(raw_usage) if isinstance(raw_usage, Mapping) else {}
                        served_model = str(item.get("model") or "") or None
                if message is None:
                    raise ModelError("Model stream ended without an assistant message")

            try:
                await _await_cancellable(consume_once(), self.signal)
                call_duration_ms = (time.perf_counter() - attempt_started) * 1000.0
                self.model_stats["llm_ms"] = float(self.model_stats.get("llm_ms") or 0.0) + call_duration_ms
                break
            except (TurnCancelled, asyncio.CancelledError):
                raise
            except Exception as exc:  # noqa: BLE001 - classified below
                self.model_stats["llm_ms"] = float(self.model_stats.get("llm_ms") or 0.0) + (
                    time.perf_counter() - attempt_started
                ) * 1000.0
                if not is_retryable(exc):
                    raise
                policy = self.config.model_retry
                if is_throttled(exc):
                    throttle_attempts += 1
                    attempt = throttle_attempts
                else:
                    transient_attempts += 1
                    attempt = transient_attempts
                if attempt > retry_budget(exc, policy):
                    raise
                await self._emit_live(
                    ev.NOTICE,
                    code="model_retry",
                    attempt=attempt,
                    max_attempts=retry_budget(exc, policy),
                    throttled=is_throttled(exc),
                )
                delay = retry_delay_seconds(exc, attempt, policy)
                if delay > 0:
                    try:
                        await asyncio.wait_for(self.signal.wait(), timeout=delay)
                    except asyncio.TimeoutError:
                        pass
                    if self.signal.is_set():
                        raise TurnCancelled("turn cancelled") from None
                continue

        assert message is not None
        self.model_stats["model_calls"] = int(self.model_stats.get("model_calls") or 0) + 1
        for key, value in usage.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                self.usage_totals[str(key)] = self.usage_totals.get(str(key), 0) + int(value)
        content = visible_text(str(message.get("content") or ""))
        reasoning = "".join(reasoning_parts) or None
        raw_calls = message.get("tool_calls")
        calls: list[dict[str, Any]] = []
        if isinstance(raw_calls, list):
            for call in raw_calls:
                if not isinstance(call, Mapping):
                    continue
                calls.append(
                    {
                        "id": str(call.get("id") or f"call-{len(calls)}"),
                        "type": str(call.get("type") or "function"),
                        "function": dict(call.get("function") or {}),
                    }
                )
        assistant: dict[str, Any] = {"role": "assistant", "content": content}
        if calls:
            assistant["tool_calls"] = calls

        await self._call_hook(
            "on_model_call",
            conversation_id=self.conversation_id,
            turn_id=self.turn_id,
            call_id=call_id,
            model=served_model or self.model_name or "",
            usage=dict(usage),
            duration_ms=round(call_duration_ms, 3),
            input=messages,
            output={"content": content, "tool_calls": calls},
        )

        continue_required = await self.registry.continuation_required(self.tool_context)
        if not continue_required:
            cursor = int(state.get("steer_cursor") or self.started.seq or 0)
            pending = await self.store.list_events(
                self.conversation_id, turn_id=self.turn_id, kinds=[ev.STEER], after=cursor
            )
            continue_required = bool(pending)

        next_state = {
            **{key: value for key, value in state.items() if key not in {"model_instruction"}},
            "messages": [*messages, assistant],
            "continue_required": continue_required,
        }
        if content or reasoning:
            # Checkpoint first: a crash after the durable message is written
            # resumes from here without re-calling the model.
            await self.store.save_checkpoint(
                self.conversation_id,
                self.turn_id,
                phase="tools" if calls else "guard",
                state=checkpoint_state(next_state),
            )
            await self._emit(
                ev.MESSAGE,
                text=content,
                reasoning=reasoning,
                final=not (calls or continue_required),
            )
            if content and not visible_parts:
                await self._emit_live(ev.DELTA_TEXT, text=content)
        return {
            "context": messages,
            "messages": [assistant],
            "continue_required": continue_required,
            "usage": dict(self.usage_totals),
        }

    async def _before_model(self, state: AgentLoopState) -> BeforeModelResult | None:
        instructions: list[str] = []
        if state.get("continue_required"):
            instructions.append(_CONTINUATION_NUDGE)
        reminder = state.get("repeat_failure_reminder")
        if isinstance(reminder, Mapping):
            instructions.append(repeated_failure_instruction(reminder))
        instruction = "\n\n".join(instructions) if instructions else None
        cursor = int(state.get("steer_cursor") or self.started.seq or 0)
        steers = await self.store.list_events(
            self.conversation_id, turn_id=self.turn_id, kinds=[ev.STEER], after=cursor
        )
        if steers:
            messages = [message_dict(item) for item in (state.get("messages") or [])]
            for item in steers:
                text = str(item.data.get("text") or "").strip()
                if text:
                    messages.append({"role": "user", "content": text})
            new_cursor = max([cursor, *(int(item.seq or 0) for item in steers)])
            return BeforeModelResult(
                instruction=instruction,
                messages=messages,
                state={"steer_cursor": new_cursor},
            )
        if instruction:
            return BeforeModelResult(instruction=instruction)
        return None

    # -- Turn lifecycle ----------------------------------------------------

    async def run(self) -> None:
        self.wall_started = time.perf_counter()
        heartbeat_task: asyncio.Task[Any] | None = None
        watcher_task: asyncio.Task[Any] | None = None
        sandbox_task: asyncio.Task[Any] | None = None
        conversation = self.conversation
        started = self.started
        signal = self.signal
        conversation_id = self.conversation_id
        turn_id = self.turn_id
        try:
            await self._call_hook(
                "on_turn_start",
                conversation_id=conversation_id,
                turn_id=turn_id,
                recovering=self.recovering,
                input=dict(started.data.get("input") or {}),
            )
            await self.store.touch_lease(
                conversation_id, turn_id, self.instance_id, self.config.lease_seconds
            )
            heartbeat_task = asyncio.create_task(self._heartbeat())
            watcher_task = asyncio.create_task(self._watch_cancel())

            turn_input = dict(started.data.get("input") or {})
            tool_context = ToolContext(
                conversation_id=conversation_id,
                turn_id=turn_id,
                working_dir=conversation.working_dir,
                signal=signal,
                state=StoreConversationState(self.store),
                metadata={"started_seq": started.seq or 0},
            )
            self.tool_context = tool_context
            registry = ToolRegistry(self.providers)
            await registry.snapshot(tool_context)
            self.registry = registry

            self.sandbox_ready = asyncio.Event()
            self.sandbox_error = None
            if self.config.sandbox is None:
                self.sandbox_ready.set()
            else:
                sandbox_task = asyncio.create_task(self._prepare_sandbox(tool_context))

            executor = RegistryToolExecutor(
                registry=registry,
                context=tool_context,
                emit=self._emit,
                ensure_active=self._ensure_active,
                before_tool=self._before_tool if self.config.sandbox is not None else None,
                finish_check_command=self.config.finish_check_command,
                stats=self.tool_stats,
                on_tool_start=self._on_tool_start,
                on_tool_end=self._on_tool_end,
            )
            self.executor = executor
            self.model_name = self._model_name()
            self.call_attempt = uuid.uuid4().hex[:12]
            self.call_counter = 0

            resume: Resume | None = None
            initial_state: dict[str, Any] | None = None
            start_step: str | None = None
            done_map: dict[str, str] | None = None
            initial_messages: list[dict[str, Any]] | None = None

            if turn_input.get("type") == "answer" and self.suspension:
                try:
                    snapshot = LoopSnapshot.from_json(self.suspension)
                    resume = Resume(snapshot, answer_value(turn_input))
                except Exception:  # noqa: BLE001 - a bad suspension runs as a new turn
                    logger.warning(
                        "Unable to restore suspension for turn %s", turn_id, exc_info=True
                    )

            if resume is None:
                saved: Checkpoint | None = await self.store.load_checkpoint(
                    conversation_id, turn_id
                )
                if saved is not None:
                    initial_state = saved.state
                    start_step = saved.phase
                    await ensure_recovered_message(
                        self.store, self.bus, conversation_id, turn_id, initial_state
                    )
                    done_map = await recover_turn_tools(
                        self.store, self.bus, conversation_id, turn_id
                    )
                    last_message = None
                    for item in reversed(initial_state.get("messages") or []):
                        if isinstance(item, Mapping):
                            last_message = message_dict(item)
                            break
                    if start_step == "tools" or (
                        last_message is not None and last_message.get("tool_calls")
                    ):
                        start_step = "tools"
                    elif start_step not in {"before_model", "guard"}:
                        start_step = "before_model"
                else:
                    history = await project_history(
                        self.store, conversation_id, before_seq=started.seq or 0
                    )
                    prompt_text = str(turn_input.get("text") or "").strip()
                    initial_messages = list(history)
                    if prompt_text:
                        initial_messages.append({"role": "user", "content": prompt_text})

            loop_task = asyncio.create_task(
                self.loop.run(
                    initial_messages=initial_messages,
                    model_step=self._model_step,
                    tool_executor=executor,
                    cancel_event=signal,
                    repeated_failure_limit=self.config.repeated_failure_limit,
                    before_model=self._before_model,
                    resume=resume,
                    initial_state=initial_state,
                    start_step=start_step,
                    done=done_map,
                    checkpoint=self._checkpoint,
                )
            )

            async def run_with_preparation() -> AgentLoopState:
                if sandbox_task is None:
                    return await loop_task
                done, _pending = await asyncio.wait(
                    {loop_task, sandbox_task}, return_when=asyncio.FIRST_COMPLETED
                )
                if sandbox_task in done and self.sandbox_error is not None:
                    loop_task.cancel()
                    await asyncio.gather(loop_task, return_exceptions=True)
                    raise SandboxUnavailable(
                        f"sandbox preparation failed: {self.sandbox_error}"
                    )
                if loop_task in done:
                    result = await loop_task
                    await sandbox_task
                    return result
                return await loop_task

            try:
                final_state = await run_with_preparation()
            except LoopSuspended as parked:
                if sandbox_task is not None:
                    await asyncio.gather(sandbox_task, return_exceptions=True)
                question_data = question_payload(parked.snapshot.payload)
                await self._emit(ev.QUESTION, **question_data)
                await self._finish(
                    outcome=ev.AWAITING_INPUT, suspension=parked.snapshot.to_json()
                )
                return
            except TurnCancelled:
                await self._finish(outcome=ev.CANCELLED)
                return
            except asyncio.CancelledError:
                await self._finish(outcome=ev.CANCELLED)
                raise
            except SandboxUnavailable as exc:
                await self._finish(
                    outcome=ev.FAILED,
                    reason=ev.WORKSPACE_UNAVAILABLE,
                    detail=str(exc)[:1000],
                )
                return
            except Exception as exc:  # noqa: BLE001 - map failures to closed reasons
                reason = (
                    ev.MODEL_UNAVAILABLE
                    if is_retryable(exc) or isinstance(exc, ModelError)
                    else ev.INTERNAL
                )
                if isinstance(exc, LoopLimitExceeded):
                    reason = ev.INTERNAL
                logger.exception(
                    "turn failed",
                    extra={"conversation_id": conversation_id, "turn_id": turn_id},
                )
                await self._finish(
                    outcome=ev.FAILED,
                    reason=reason,
                    detail=f"{type(exc).__name__}: {exc}"[:1000],
                )
                return

            if signal.is_set() or await self.store.cancel_requested(conversation_id, turn_id):
                await self._finish(outcome=ev.CANCELLED)
                return

            finish_reason = str(final_state.get("finish_reason") or "")
            if finish_reason == "stuck":
                await self._finish(
                    outcome=ev.FAILED,
                    reason=ev.REPEATED_TOOL_FAILURE,
                    detail=dict(final_state.get("finish_diagnostic") or {}),
                )
                return
            if finish_reason == "type_check_failed":
                await self._finish(
                    outcome=ev.FAILED,
                    reason=ev.TYPE_CHECK_FAILED,
                    detail=dict(final_state.get("finish_diagnostic") or {}),
                )
                return
            if finish_reason:
                await self._finish(
                    outcome=ev.FAILED,
                    reason=ev.INTERNAL,
                    detail={
                        "finish_reason": finish_reason,
                        **dict(final_state.get("finish_diagnostic") or {}),
                    },
                )
                return
            if final_state.get("continue_required"):
                diagnostics = await registry.diagnostics(tool_context)
                await self._finish(
                    outcome=ev.FAILED, reason=ev.UNFINISHED_WORK, detail=diagnostics
                )
                return
            if final_state.get("task_completed"):
                await self._finish(outcome=ev.COMPLETED)
                return
            await self._finish(
                outcome=ev.FAILED,
                reason=ev.INTERNAL,
                detail="turn ended without a result",
            )
        except asyncio.CancelledError:
            await self._finish(outcome=ev.CANCELLED)
            raise
        except Exception as exc:  # noqa: BLE001 - never leave the conversation running
            logger.exception(
                "Unable to finish admitted turn %s",
                turn_id,
                extra={"conversation_id": conversation_id, "turn_id": turn_id},
            )
            await self._finish(
                outcome=ev.FAILED,
                reason=ev.INTERNAL,
                detail=f"{type(exc).__name__}: {exc}"[:1000],
            )
        finally:
            for task in (heartbeat_task, watcher_task, sandbox_task):
                if task is not None and not task.done():
                    task.cancel()
            await asyncio.gather(
                *(task for task in (heartbeat_task, watcher_task, sandbox_task) if task is not None),
                return_exceptions=True,
            )


__all__ = [
    "TurnRunner",
    "answer_value",
    "checkpoint_state",
    "question_payload",
    "repeated_failure_instruction",
    "settle_turn",
]
