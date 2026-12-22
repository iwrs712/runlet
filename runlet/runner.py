"""The agent kernel: admission, the turn runner and durable recovery.

A turn is admitted once (``submit_turn``) under the conversation row lock, the
process that wrote the start schedules it locally, and the run emits live frames
plus durable events through the same store. The model call and the sandbox
preparation overlap; every tool waits for preparation only when it runs.

Durability: the running turn holds a lease and the tool loop checkpoints after
every model/tool round. :meth:`Runlet.recover_stale` finds running turns
whose lease expired, claims them with one conditional UPDATE, closes any tool
call that was ``running`` without a terminal event as ``tool_interrupted`` (a
started command is never silently re-run), and resumes the loop from its
checkpoint. A tool call the model never reached is executed on resume.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from . import events as ev
from .bus import EventBus, InMemoryEventBus
from .control import TurnCancelled
from .executor import ToolExecutor
from .guardrails import LoopLimitExceeded
from .loop import (
    AgentLoopState,
    BeforeModelResult,
    LoopSnapshot,
    LoopSuspended,
    Resume,
    ToolLoop,
    bash_exit_code,
)
from .messages import message_dict, visible_text
from .model import (
    ModelClient,
    ModelError,
    RetryPolicy,
    is_retryable,
    is_throttled,
    retry_budget,
    retry_delay_seconds,
)
from .providers import AskUserProvider
from .sandbox import Sandbox, SandboxProvider, SandboxUnavailable
from .sandbox_tools import SandboxToolProvider
from .store import (
    Admission,
    Checkpoint,
    Conversation,
    ConversationNotFound,
    RunletStore,
    NoRunningTurn,
    SteerAdmission,
    TurnIdConflict,
    TurnInProgress,
    json_safe,
)
from .tools import ToolContext, ToolProvider, ToolRegistry

logger = logging.getLogger(__name__)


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


_SPOKEN = frozenset({ev.COMPLETED, ev.FAILED, ev.CANCELLED, ev.INTERRUPTED})
_CONTINUATION_NUDGE = (
    "There is still unfinished work in this turn. Continue using tools to finish it. "
    "Do not give a final summary until the remaining items are complete."
)
_INTERRUPTED_TOOL_TEXT = (
    "Tool execution was interrupted by a runtime restart; its outcome is unknown. "
    "Check the workspace before retrying."
)


@dataclass
class Hooks:
    """Optional callbacks for the embedding application (billing, metrics, UI)."""

    on_model_call: Callable[..., Awaitable[Any]] | None = None
    on_turn_end: Callable[..., Awaitable[Any]] | None = None
    on_turn_start: Callable[..., Awaitable[Any]] | None = None


@dataclass
class RunletConfig:
    """Everything one kernel needs; every field has a working default."""

    database_url: str = "sqlite+aiosqlite:///./runlet.db"
    model: ModelClient | None = None
    model_name: str | None = None
    system_prompt: str | Callable[[Conversation], str] = (
        "You are a helpful agent. Use the tools available to you to complete the user's request. "
        "When the work is done, answer the user directly and concisely."
    )
    sandbox: SandboxProvider | None = None
    providers: Sequence[ToolProvider] = ()
    hooks: Hooks | None = None
    bus: EventBus | None = None
    vocabulary: ev.Vocabulary = field(default_factory=ev.Vocabulary)
    lease_seconds: float = 60.0
    heartbeat_seconds: float = 20.0
    repeated_failure_limit: int = 3
    finish_check_command: str | None = None
    concurrent_tools: bool = True
    allow_ask_user: bool = True
    sandbox_tools: bool = True
    model_retry: RetryPolicy = field(default_factory=RetryPolicy)
    recover_on_start: bool = True
    recovery_interval: float | None = 30.0
    keepalive_seconds: float = 15.0


@dataclass
class _Run:
    conversation_id: str
    turn_id: str
    signal: asyncio.Event
    task: asyncio.Task[Any]


class Runlet:
    """The durable agent control plane: conversations, turns, events, recovery."""

    def __init__(self, config: RunletConfig | None = None) -> None:
        self.config = config or RunletConfig()
        self.store = RunletStore(self.config.database_url)
        self.bus: EventBus = self.config.bus or InMemoryEventBus()
        self.model = self.config.model
        self.instance_id = f"kernel-{uuid.uuid4().hex[:8]}"
        providers: list[ToolProvider] = list(self.config.providers)
        if self.config.allow_ask_user:
            providers.append(AskUserProvider())
        if self.config.sandbox is not None and self.config.sandbox_tools:
            providers.append(SandboxToolProvider())
        self._providers = tuple(providers)
        self._loop = ToolLoop(concurrent=self.config.concurrent_tools)
        self._runs: dict[str, _Run] = {}
        self._maintenance: asyncio.Task[Any] | None = None
        self._started = False

    # -- Lifecycle ---------------------------------------------------------

    async def setup(self) -> None:
        """Create tables. Safe to call more than once."""

        await self.store.create_tables()
        self._started = True

    async def start(self) -> None:
        """Prepare storage, recover orphaned turns and start maintenance."""

        await self.setup()
        if self.config.recover_on_start:
            try:
                await self.recover_stale()
            except Exception:  # noqa: BLE001 - startup recovery is best effort
                logger.exception("turn recovery at startup failed")
        if self.config.recovery_interval and self._maintenance is None:
            self._maintenance = asyncio.create_task(self._maintenance_loop())

    async def close(self) -> None:
        if self._maintenance is not None:
            self._maintenance.cancel()
            await asyncio.gather(self._maintenance, return_exceptions=True)
            self._maintenance = None
        runs = list(self._runs.values())
        for run in runs:
            run.signal.set()
            if not run.task.done():
                run.task.cancel()
        if runs:
            await asyncio.gather(*(run.task for run in runs), return_exceptions=True)
        aclose = getattr(self.model, "aclose", None)
        if callable(aclose):
            try:
                await aclose()
            except Exception:  # noqa: BLE001
                pass
        await self.bus.close()
        await self.store.close()

    def active_tasks(self) -> list[asyncio.Task[Any]]:
        """The local turn tasks this process is currently running."""

        return [run.task for run in self._runs.values() if not run.task.done()]

    async def _maintenance_loop(self) -> None:
        interval = float(self.config.recovery_interval or 30.0)
        while True:
            await asyncio.sleep(max(0.05, interval))
            try:
                await self.recover_stale()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                logger.exception("turn recovery pass failed")

    # -- Conversations -----------------------------------------------------

    def _default_working_dir(self) -> str:
        sandbox = self.config.sandbox
        return str(getattr(sandbox, "default_working_dir", "") or "/workspace") if sandbox else "/workspace"

    async def create_conversation(
        self,
        *,
        conversation_id: str | None = None,
        title: str | None = None,
        working_dir: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        conversation = await self.store.create_conversation(
            conversation_id=conversation_id,
            title=title,
            working_dir=working_dir or self._default_working_dir(),
            metadata=metadata,
        )
        return conversation.to_dict()

    async def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        conversation = await self.store.get_conversation(conversation_id)
        return conversation.to_dict() if conversation is not None else None

    async def list_conversations(self, *, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        conversations = await self.store.list_conversations(limit=limit, offset=offset)
        return [conversation.to_dict() for conversation in conversations]

    async def get_events(
        self, conversation_id: str, *, after: int = 0, limit: int = 500, turn_id: str | None = None
    ) -> list[dict[str, Any]]:
        if await self.store.get_conversation(conversation_id) is None:
            raise ConversationNotFound(conversation_id)
        events = await self.store.list_events(
            conversation_id, after=after, limit=limit, turn_id=turn_id
        )
        return [event.to_dict() for event in events]

    async def append_event(
        self,
        conversation_id: str,
        kind: str,
        *,
        turn_id: str = "",
        role: str = ev.SYSTEM,
        data: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append one application-specific durable event and publish it."""

        if kind not in self.config.vocabulary.durable:
            raise ValueError(f"{kind!r} is not a durable event kind")
        event = await self.store.append_event(
            conversation_id, kind, turn_id=turn_id, role=role, data=data
        )
        await self.bus.publish(conversation_id, event.to_dict())
        return event.to_dict()

    # -- Commands ----------------------------------------------------------

    async def submit_turn(
        self,
        conversation_id: str,
        text: str = "",
        *,
        turn_id: str | None = None,
        input: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Admit one turn (or return the first result for a retried ``turn_id``)."""

        if self.model is None and self.config.model is None:
            raise RuntimeError("RunletConfig.model must be set to run turns")
        admission: Admission = await self.store.admit_turn(
            conversation_id,
            turn_id=turn_id,
            text=text,
            input=input,
            owner=self.instance_id,
            lease_seconds=self.config.lease_seconds,
        )
        if not admission.idempotent:
            await self.bus.publish(conversation_id, admission.event.to_dict())
            self._dispatch(conversation_id, admission.turn_id)
        return {
            "conversation_id": conversation_id,
            "turn_id": admission.turn_id,
            "accepted_sequence": admission.event.seq,
            "idempotent": admission.idempotent,
        }

    async def steer(
        self, conversation_id: str, text: str, *, steer_id: str | None = None
    ) -> dict[str, Any]:
        admission: SteerAdmission = await self.store.admit_steer(
            conversation_id, steer_id=steer_id, text=text
        )
        if not admission.idempotent:
            await self.bus.publish(conversation_id, admission.event.to_dict())
        return {
            "conversation_id": conversation_id,
            "turn_id": admission.turn_id,
            "steered": True,
            "accepted_sequence": admission.event.seq,
            "idempotent": admission.idempotent,
        }

    async def cancel(self, conversation_id: str) -> dict[str, Any]:
        """Record a durable stop and wake the local run, if this process owns it."""

        turn_id = await self.store.request_cancel(conversation_id)
        if turn_id:
            run = self._runs.get(turn_id)
            if run is not None and run.conversation_id == conversation_id:
                run.signal.set()
        await self._publish_state(conversation_id)
        return {"conversation_id": conversation_id, "cancelled": bool(turn_id), "turn_id": turn_id}

    # -- Live tail ---------------------------------------------------------

    def _state_frame(self, conversation: Conversation) -> dict[str, Any]:
        return ev.live_output(
            conversation.running_turn_id,
            ev.STATE,
            {
                "state": conversation.state,
                "running_turn_id": conversation.running_turn_id,
                "last_outcome": conversation.last_outcome,
                "suspended_turn_id": conversation.suspended_turn_id,
            },
        )

    async def _publish_state(self, conversation_id: str) -> None:
        conversation = await self.store.get_conversation(conversation_id)
        if conversation is not None:
            await self.bus.publish(conversation_id, self._state_frame(conversation))

    async def _catch_up(
        self, conversation_id: str, cursor: int
    ) -> AsyncIterator[tuple[int, str]]:
        while True:
            page = await self.store.list_events(conversation_id, after=cursor, limit=500)
            for event in page:
                if event.seq is None or event.seq <= cursor:
                    continue
                cursor = event.seq
                yield cursor, ev.sse_frame(event.to_dict())
            if len(page) < 500:
                break

    async def stream(
        self, conversation_id: str, *, after: int = 0, keepalive: float | None = None
    ) -> AsyncIterator[str]:
        """Replay durable events after ``after``, then stream the live tail as SSE."""

        subscription = self.bus.subscribe(conversation_id)
        cursor = max(0, int(after))
        timeout = float(keepalive if keepalive is not None else self.config.keepalive_seconds)
        try:
            async for cursor, frame in self._catch_up(conversation_id, cursor):
                yield frame
            conversation = await self.store.get_conversation(conversation_id)
            if conversation is not None:
                yield ev.sse_frame(self._state_frame(conversation))
            while True:
                try:
                    frame = await asyncio.wait_for(subscription.get(), timeout=timeout)
                except asyncio.TimeoutError:
                    caught_up = False
                    async for cursor, item in self._catch_up(conversation_id, cursor):
                        caught_up = True
                        yield item
                    if not caught_up:
                        yield ": keepalive\n\n"
                    continue
                if frame is None:
                    break
                seq = frame.get("seq")
                if seq is not None:
                    sequence = int(seq)
                    if sequence <= cursor:
                        continue
                    if sequence > cursor + 1:
                        async for cursor, item in self._catch_up(conversation_id, cursor):
                            yield item
                        if sequence <= cursor:
                            continue
                    cursor = sequence
                yield ev.sse_frame(frame)
        finally:
            self.bus.unsubscribe(subscription)

    # -- Dispatch and recovery --------------------------------------------

    def _dispatch(self, conversation_id: str, turn_id: str, *, recovering: bool = False) -> None:
        current = self._runs.get(turn_id)
        if current is not None and not current.task.done():
            return
        signal = asyncio.Event()
        task = asyncio.create_task(
            self._run_turn(conversation_id, turn_id, signal, recovering=recovering)
        )
        self._runs[turn_id] = _Run(conversation_id, turn_id, signal, task)

        def forget(done: asyncio.Task[Any]) -> None:
            run = self._runs.get(turn_id)
            if run is not None and run.task is done:
                self._runs.pop(turn_id, None)

        task.add_done_callback(forget)

    async def recover_stale(self, *, now: float | None = None) -> int:
        """Resume running turns whose lease expired; returns how many were claimed."""

        stale = await self.store.stale_turns(now=now)
        recovered = 0
        for conversation_id, turn_id in stale:
            run = self._runs.get(turn_id)
            if run is not None and not run.task.done():
                continue
            claimed = await self.store.try_claim_recovery(
                conversation_id,
                turn_id,
                self.instance_id,
                self.config.lease_seconds,
                now=now,
            )
            if not claimed:
                continue
            recovered += 1
            await self.bus.publish(
                conversation_id,
                ev.live_output(turn_id, ev.NOTICE, {"code": "turn_recovered"}),
            )
            self._dispatch(conversation_id, turn_id, recovering=True)
        return recovered

    # -- Turn execution ----------------------------------------------------

    def _system_prompt(self, conversation: Conversation) -> str:
        prompt = self.config.system_prompt
        if callable(prompt):
            prompt = prompt(conversation)
        return str(prompt or "")

    def _model_name(self, conversation: Conversation) -> str | None:
        override = conversation.meta.get("model") if isinstance(conversation.meta, Mapping) else None
        return str(override) if override else self.config.model_name

    async def _heartbeat(
        self, conversation_id: str, turn_id: str, signal: asyncio.Event
    ) -> None:
        lease = max(0.2, float(self.config.lease_seconds))
        interval = max(0.05, min(float(self.config.heartbeat_seconds), lease / 2))
        while not signal.is_set():
            await asyncio.sleep(interval)
            if signal.is_set():
                return
            try:
                ok = await self.store.touch_lease(
                    conversation_id, turn_id, self.instance_id, lease
                )
                if not ok:
                    logger.warning(
                        "lease lost for turn %s; stopping local execution", turn_id
                    )
                    signal.set()
                    return
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - a missed heartbeat retries
                logger.warning("heartbeat failed for turn %s", turn_id, exc_info=True)

    async def _watch_cancel(
        self, conversation_id: str, turn_id: str, signal: asyncio.Event
    ) -> None:
        while not signal.is_set():
            await asyncio.sleep(0.5)
            try:
                if await self.store.cancel_requested(conversation_id, turn_id):
                    signal.set()
                    return
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                pass

    async def _history(self, conversation_id: str, *, before_seq: int) -> list[dict[str, Any]]:
        """The dialogue the model reads from earlier spoken turns."""

        events: list[ev.Event] = []
        cursor = 0
        while True:
            page = await self.store.list_events(
                conversation_id,
                after=cursor,
                limit=500,
                kinds=[ev.TURN_STARTED, ev.TURN_ENDED, ev.MESSAGE, ev.STEER, ev.QUESTION],
            )
            if not page:
                break
            stop = False
            for item in page:
                if item.seq is None:
                    continue
                if item.seq >= before_seq:
                    stop = True
                    break
                events.append(item)
                cursor = item.seq
            if stop or len(page) < 500:
                break

        started_seq: dict[str, int] = {}
        outcome: dict[str, str] = {}
        for item in events:
            if item.kind == ev.TURN_STARTED:
                started_seq[item.turn_id] = item.seq or 0
            elif item.kind == ev.TURN_ENDED:
                outcome[item.turn_id] = str(item.data.get("outcome") or "")

        def spoken(turn_id: str) -> bool:
            return outcome.get(turn_id) in _SPOKEN

        history: list[dict[str, Any]] = []
        for item in events:
            data = item.data
            if item.kind == ev.STEER:
                text = str(data.get("text") or "").strip()
                if text:
                    history.append({"role": "user", "content": text})
                continue
            if not spoken(item.turn_id):
                continue
            if item.kind == ev.TURN_STARTED:
                turn_input = data.get("input") if isinstance(data.get("input"), Mapping) else {}
                text = str(turn_input.get("text") or "").strip()
                if text:
                    history.append({"role": "user", "content": text})
            elif item.kind == ev.MESSAGE:
                text = str(data.get("text") or "").strip()
                if text and data.get("final"):
                    history.append({"role": "assistant", "content": text})
            elif item.kind == ev.QUESTION:
                asked = data.get("questions")
                if not isinstance(asked, list):
                    asked = [{"question": data.get("question")}]
                texts = [
                    str(entry.get("question") or "").strip()
                    for entry in asked
                    if isinstance(entry, Mapping)
                ]
                question = "\n".join(text for text in texts if text)
                if question:
                    history.append({"role": "assistant", "content": question})
        return history

    def _checkpoint_state(self, state: Mapping[str, Any]) -> dict[str, Any]:
        excluded = {
            "model_context",
            "model_instruction",
            "repeat_failure_reminder",
            "finish_reason",
            "finish_diagnostic",
            "task_completed",
        }
        return {key: json_safe(value) for key, value in state.items() if key not in excluded}

    async def _recover_turn_tools(
        self, conversation_id: str, turn_id: str
    ) -> dict[str, str]:
        """Close interrupted tool calls durably and rebuild the loop's done map."""

        events: list[ev.Event] = []
        cursor = 0
        while True:
            page = await self.store.list_events(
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
                closing = await self.store.append_event(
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
                await self.bus.publish(conversation_id, closing.to_dict())
                done[call_id] = self._tool_message_content(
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
                done[call_id] = self._tool_message_content(
                    output, error=is_error, error_type=error_type
                )
        return done

    @staticmethod
    def _tool_message_content(output: Any, *, error: bool, error_type: str | None) -> str:
        content = output.get("content") if isinstance(output, Mapping) else output
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            text = "".join(
                str(part.get("text") or "")
                for part in content
                if isinstance(part, Mapping)
            )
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

    async def _ensure_recovered_message(
        self, conversation_id: str, turn_id: str, state: Mapping[str, Any]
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
        existing = await self.store.list_events(
            conversation_id, turn_id=turn_id, kinds=[ev.MESSAGE], limit=500
        )
        if any(str(item.data.get("text") or "") == content for item in existing):
            return
        event = await self.store.append_event(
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
        await self.bus.publish(conversation_id, event.to_dict())

    @staticmethod
    def _answer_value(turn_input: Mapping[str, Any]) -> str:
        if turn_input.get("text"):
            return str(turn_input.get("text"))
        answers = turn_input.get("answers")
        if isinstance(answers, list):
            return "\n".join(str(item) for item in answers)
        if turn_input.get("answer") is not None:
            return str(turn_input.get("answer"))
        return json.dumps(dict(turn_input), ensure_ascii=False)

    @staticmethod
    def _question_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
        data = {key: value for key, value in payload.items() if key != "tool_call_id"}
        data["kind"] = str(data.get("kind") or "ask_user")
        if payload.get("tool_call_id"):
            data["call_id"] = payload.get("tool_call_id")
        return data

    @staticmethod
    def _repeated_failure_instruction(reminder: Mapping[str, Any]) -> str:
        tool_name = str(reminder.get("tool_name") or "tool")
        error_type = str(reminder.get("error_type") or "error")
        count = int(reminder.get("count") or 0)
        return (
            f"The tool {tool_name} has failed {count} times in a row in this turn with the same "
            f"arguments and the same error ({error_type}). Calling it again the same way will "
            "not work. Change the arguments or the approach, use another tool, or stop and "
            "explain the problem; one more identical failure ends the turn."
        )

    async def _finish(
        self,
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
        event = await self.store.finish_turn(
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
        await self.bus.publish(conversation_id, event.to_dict())
        hook = self.config.hooks.on_turn_end if self.config.hooks is not None else None
        if hook is not None:
            try:
                await hook(
                    conversation_id=conversation_id,
                    turn_id=turn_id,
                    outcome=outcome,
                    reason=reason,
                    detail=detail,
                    usage=dict(usage or {}),
                    timings=dict(timings or {}),
                )
            except Exception:  # noqa: BLE001 - hooks never fail a turn
                logger.warning("on_turn_end hook failed", exc_info=True)

    async def _call_hook(self, name: str, **kwargs: Any) -> None:
        if self.config.hooks is None:
            return
        hook = getattr(self.config.hooks, name, None)
        if hook is None:
            return
        try:
            await hook(**kwargs)
        except Exception:  # noqa: BLE001
            logger.warning("%s hook failed", name, exc_info=True)

    async def _run_turn(
        self,
        conversation_id: str,
        turn_id: str,
        signal: asyncio.Event,
        *,
        recovering: bool = False,
    ) -> None:
        heartbeat_task: asyncio.Task[Any] | None = None
        watcher_task: asyncio.Task[Any] | None = None
        sandbox_task: asyncio.Task[Any] | None = None
        wall_started = time.perf_counter()
        model_stats: dict[str, Any] = {
            "model_calls": 0,
            "llm_ms": 0.0,
            "usage": {},
        }
        tool_stats: dict[str, Any] = {
            "workspace_mutated": False,
            "tool_calls": 0,
            "tool_ms": 0.0,
        }

        def timings() -> dict[str, Any]:
            duration_ms = max(0.0, (time.perf_counter() - wall_started) * 1000.0)
            llm_ms = float(model_stats.get("llm_ms") or 0.0)
            tool_ms = float(tool_stats.get("tool_ms") or 0.0)
            return {
                "duration_ms": round(duration_ms, 3),
                "llm_ms": round(llm_ms, 3),
                "tool_ms": round(tool_ms, 3),
                "non_llm_ms": round(max(0.0, duration_ms - llm_ms), 3),
                "model_calls": int(model_stats.get("model_calls") or 0),
                "tool_calls": int(tool_stats.get("tool_calls") or 0),
            }

        usage_totals: dict[str, int] = {}

        try:
            loaded = await self.store.load_turn(conversation_id, turn_id)
            if loaded is None:
                return
            conversation = loaded.conversation
            started = loaded.started
            if signal.is_set() or await self.store.cancel_requested(conversation_id, turn_id):
                await self._finish(conversation_id, turn_id, outcome=ev.CANCELLED, timings=timings())
                return
            await self._call_hook(
                "on_turn_start",
                conversation_id=conversation_id,
                turn_id=turn_id,
                recovering=recovering,
                input=dict(started.data.get("input") or {}),
            )
            await self.store.touch_lease(
                conversation_id, turn_id, self.instance_id, self.config.lease_seconds
            )
            heartbeat_task = asyncio.create_task(
                self._heartbeat(conversation_id, turn_id, signal)
            )
            watcher_task = asyncio.create_task(self._watch_cancel(conversation_id, turn_id, signal))

            turn_input = dict(started.data.get("input") or {})
            tool_context = ToolContext(
                conversation_id=conversation_id,
                turn_id=turn_id,
                working_dir=conversation.working_dir,
                signal=signal,
                metadata={"started_seq": started.seq or 0},
            )
            registry = ToolRegistry(self._providers)
            await registry.snapshot(tool_context)

            async def emit_live(event_kind: str, **data: Any) -> None:
                if event_kind not in self.config.vocabulary.live:
                    raise ValueError(f"{event_kind!r} is not a live frame kind")
                await self.bus.publish(
                    conversation_id,
                    ev.live_output(turn_id, event_kind, data, role=ev.ASSISTANT),
                )

            async def emit(event_kind: str, **data: Any) -> None:
                # Named ``event_kind``: a question payload carries its own
                # ``kind`` key, which would collide with a keyword parameter.
                if event_kind in self.config.vocabulary.live:
                    await emit_live(event_kind, **data)
                    return
                if event_kind not in self.config.vocabulary.durable:
                    raise ValueError(f"Unknown event kind: {event_kind!r}")
                role = (
                    ev.ASSISTANT
                    if event_kind in {ev.MESSAGE, ev.TOOL, ev.QUESTION}
                    else ev.SYSTEM
                )
                event = await self.store.append_event(
                    conversation_id, event_kind, turn_id=turn_id, role=role, data=data
                )
                await self.bus.publish(conversation_id, event.to_dict())

            def ensure_active() -> None:
                if signal.is_set():
                    raise TurnCancelled("turn cancelled")

            sandbox_ready = asyncio.Event()
            sandbox_error: BaseException | None = None
            if self.config.sandbox is None:
                sandbox_ready.set()
            else:
                async def prepare_sandbox() -> None:
                    nonlocal sandbox_error
                    try:
                        provider = self.config.sandbox
                        assert provider is not None
                        sandbox: Sandbox | None = None
                        stored_id = conversation.meta.get("sandbox_id") if isinstance(conversation.meta, Mapping) else None
                        if stored_id:
                            try:
                                sandbox = await provider.connect(str(stored_id))
                            except Exception:  # noqa: BLE001 - a gone sandbox is recreated
                                sandbox = None
                        if sandbox is None:
                            sandbox = await provider.create(
                                conversation_id=conversation_id,
                                metadata={"conversation_id": conversation_id},
                            )
                            await self.store.update_meta(
                                conversation_id, {"sandbox_id": sandbox.id}
                            )
                        await sandbox.make_dir(conversation.working_dir)
                        tool_context.sandbox = sandbox
                    except BaseException as exc:  # noqa: BLE001
                        sandbox_error = exc
                    finally:
                        sandbox_ready.set()

                sandbox_task = asyncio.create_task(prepare_sandbox())

            async def before_tool() -> None:
                await _await_cancellable(sandbox_ready.wait(), signal)
                if sandbox_error is not None:
                    raise SandboxUnavailable(
                        f"sandbox preparation failed: {sandbox_error}"
                    )

            executor = ToolExecutor(
                registry=registry,
                context=tool_context,
                emit=emit,
                ensure_active=ensure_active,
                before_tool=before_tool if self.config.sandbox is not None else None,
                finish_check_command=self.config.finish_check_command,
                stats=tool_stats,
            )

            model_name = self._model_name(conversation)
            call_attempt = uuid.uuid4().hex[:12]
            call_counter = 0

            async def model_step(state: AgentLoopState) -> dict[str, Any]:
                nonlocal call_counter
                assert self.model is not None
                messages = [message_dict(item) for item in state.get("messages") or []]
                system_prompt = self._system_prompt(conversation)
                instruction = state.get("model_instruction")
                if isinstance(instruction, str) and instruction.strip():
                    system_prompt = "\n\n".join(
                        part for part in (system_prompt, instruction.strip()) if part
                    )
                tools = registry.definitions
                call_counter += 1
                call_id = f"{call_attempt}-{call_counter}"
                throttle_attempts = 0
                transient_attempts = 0
                message: dict[str, Any] | None = None
                usage: dict[str, Any] = {}
                served_model: str | None = None
                while True:
                    ensure_active()
                    visible_parts: list[str] = []
                    reasoning_parts: list[str] = []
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
                            model=model_name,
                            system_prompt=system_prompt,
                        ):
                            ensure_active()
                            if not isinstance(item, Mapping):
                                continue
                            kind = item.get("type")
                            if kind == "text_delta":
                                text = str(item.get("content") or "")
                                if text:
                                    visible_parts.append(text)
                                    await emit_live(ev.DELTA_TEXT, text=text)
                            elif kind == "reasoning_delta":
                                text = str(item.get("content") or "")
                                if text:
                                    reasoning_parts.append(text)
                                    await emit_live(ev.DELTA_REASONING, text=text)
                            elif kind == "done":
                                message = dict(item.get("message") or {})
                                raw_usage = item.get("usage") or message.get("usage") or {}
                                usage = dict(raw_usage) if isinstance(raw_usage, Mapping) else {}
                                served_model = str(item.get("model") or "") or None
                        if message is None:
                            raise ModelError("Model stream ended without an assistant message")

                    try:
                        await _await_cancellable(consume_once(), signal)
                        model_stats["llm_ms"] = float(model_stats.get("llm_ms") or 0.0) + (
                            time.perf_counter() - attempt_started
                        ) * 1000.0
                        break
                    except (TurnCancelled, asyncio.CancelledError):
                        raise
                    except Exception as exc:  # noqa: BLE001 - classified below
                        model_stats["llm_ms"] = float(model_stats.get("llm_ms") or 0.0) + (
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
                        await emit_live(
                            ev.NOTICE,
                            code="model_retry",
                            attempt=attempt,
                            max_attempts=retry_budget(exc, policy),
                            throttled=is_throttled(exc),
                        )
                        delay = retry_delay_seconds(exc, attempt, policy)
                        if delay > 0:
                            try:
                                await asyncio.wait_for(signal.wait(), timeout=delay)
                            except asyncio.TimeoutError:
                                pass
                            if signal.is_set():
                                raise TurnCancelled("turn cancelled") from None
                        continue

                assert message is not None
                model_stats["model_calls"] = int(model_stats.get("model_calls") or 0) + 1
                for key, value in usage.items():
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        usage_totals[str(key)] = usage_totals.get(str(key), 0) + int(value)
                await self._call_hook(
                    "on_model_call",
                    conversation_id=conversation_id,
                    turn_id=turn_id,
                    call_id=call_id,
                    model=served_model or model_name or "",
                    usage=dict(usage),
                )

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

                continue_required = await registry.continuation_required(tool_context)
                if not continue_required:
                    cursor = int(state.get("steer_cursor") or started.seq or 0)
                    pending = await self.store.list_events(
                        conversation_id, turn_id=turn_id, kinds=[ev.STEER], after=cursor
                    )
                    continue_required = bool(pending)

                next_state = {
                    **{key: value for key, value in state.items() if key not in {"model_instruction"}},
                    "messages": [*messages, assistant],
                    "continue_required": continue_required,
                }
                if content or reasoning:
                    await self.store.save_checkpoint(
                        conversation_id,
                        turn_id,
                        phase="tools" if calls else "guard",
                        state=self._checkpoint_state(next_state),
                    )
                    await emit(
                        ev.MESSAGE,
                        text=content,
                        reasoning=reasoning,
                        final=not (calls or continue_required),
                    )
                    if content and not visible_parts:
                        await emit_live(ev.DELTA_TEXT, text=content)
                return {
                    "context": messages,
                    "messages": [assistant],
                    "continue_required": continue_required,
                    "usage": dict(usage_totals),
                }

            async def before_model(state: AgentLoopState) -> BeforeModelResult | None:
                instructions: list[str] = []
                if state.get("continue_required"):
                    instructions.append(_CONTINUATION_NUDGE)
                reminder = state.get("repeat_failure_reminder")
                if isinstance(reminder, Mapping):
                    instructions.append(self._repeated_failure_instruction(reminder))
                instruction = "\n\n".join(instructions) if instructions else None
                cursor = int(state.get("steer_cursor") or started.seq or 0)
                steers = await self.store.list_events(
                    conversation_id, turn_id=turn_id, kinds=[ev.STEER], after=cursor
                )
                if steers:
                    messages = [message_dict(item) for item in (state.get("messages") or [])]
                    for item in steers:
                        text = str(item.data.get("text") or "").strip()
                        if text:
                            messages.append({"role": "user", "content": text})
                    new_cursor = max(
                        [cursor, *(int(item.seq or 0) for item in steers)]
                    )
                    return BeforeModelResult(
                        instruction=instruction,
                        messages=messages,
                        state={"steer_cursor": new_cursor},
                    )
                if instruction:
                    return BeforeModelResult(instruction=instruction)
                return None

            async def checkpoint(state: dict[str, Any], phase: str) -> None:
                await self.store.save_checkpoint(
                    conversation_id, turn_id, phase=phase, state=state
                )

            resume: Resume | None = None
            initial_state: dict[str, Any] | None = None
            start_step: str | None = None
            done_map: dict[str, str] | None = None
            initial_messages: list[dict[str, Any]] | None = None

            if turn_input.get("type") == "answer" and loaded.suspension:
                try:
                    snapshot = LoopSnapshot.from_json(loaded.suspension)
                    resume = Resume(snapshot, self._answer_value(turn_input))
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
                    await self._ensure_recovered_message(
                        conversation_id, turn_id, initial_state
                    )
                    done_map = await self._recover_turn_tools(conversation_id, turn_id)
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
                    history = await self._history(conversation_id, before_seq=started.seq or 0)
                    prompt_text = self._answer_value(turn_input).strip() if turn_input.get("text") else ""
                    initial_messages = list(history)
                    if prompt_text:
                        initial_messages.append({"role": "user", "content": prompt_text})

            loop_task = asyncio.create_task(
                self._loop.run(
                    initial_messages=initial_messages,
                    model_step=model_step,
                    tool_executor=executor,
                    cancel_event=signal,
                    repeated_failure_limit=self.config.repeated_failure_limit,
                    before_model=before_model,
                    resume=resume,
                    initial_state=initial_state,
                    start_step=start_step,
                    done=done_map,
                    checkpoint=checkpoint,
                )
            )

            async def run_with_preparation() -> AgentLoopState:
                if sandbox_task is None:
                    return await loop_task
                done, _pending = await asyncio.wait(
                    {loop_task, sandbox_task}, return_when=asyncio.FIRST_COMPLETED
                )
                if sandbox_task in done and sandbox_error is not None:
                    loop_task.cancel()
                    await asyncio.gather(loop_task, return_exceptions=True)
                    raise SandboxUnavailable(f"sandbox preparation failed: {sandbox_error}")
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
                question_data = self._question_payload(parked.snapshot.payload)
                await emit(ev.QUESTION, **question_data)
                await self._finish(
                    conversation_id,
                    turn_id,
                    outcome=ev.AWAITING_INPUT,
                    usage=usage_totals,
                    timings=timings(),
                    suspension=parked.snapshot.to_json(),
                )
                return
            except TurnCancelled:
                await self._finish(
                    conversation_id, turn_id, outcome=ev.CANCELLED, usage=usage_totals, timings=timings()
                )
                return
            except asyncio.CancelledError:
                await self._finish(
                    conversation_id, turn_id, outcome=ev.CANCELLED, usage=usage_totals, timings=timings()
                )
                raise
            except SandboxUnavailable as exc:
                await self._finish(
                    conversation_id,
                    turn_id,
                    outcome=ev.FAILED,
                    reason=ev.WORKSPACE_UNAVAILABLE,
                    detail=str(exc)[:1000],
                    usage=usage_totals,
                    timings=timings(),
                )
                return
            except Exception as exc:  # noqa: BLE001 - map failures to closed reasons
                if is_retryable(exc) or isinstance(exc, ModelError):
                    reason = ev.MODEL_UNAVAILABLE
                elif isinstance(exc, LoopLimitExceeded):
                    reason = ev.INTERNAL
                else:
                    reason = ev.INTERNAL
                logger.exception(
                    "turn failed",
                    extra={"conversation_id": conversation_id, "turn_id": turn_id},
                )
                await self._finish(
                    conversation_id,
                    turn_id,
                    outcome=ev.FAILED,
                    reason=reason,
                    detail=f"{type(exc).__name__}: {exc}"[:1000],
                    usage=usage_totals,
                    timings=timings(),
                )
                return

            if signal.is_set() or await self.store.cancel_requested(conversation_id, turn_id):
                await self._finish(
                    conversation_id, turn_id, outcome=ev.CANCELLED, usage=usage_totals, timings=timings()
                )
                return

            finish_reason = str(final_state.get("finish_reason") or "")
            if finish_reason == "stuck":
                await self._finish(
                    conversation_id,
                    turn_id,
                    outcome=ev.FAILED,
                    reason=ev.REPEATED_TOOL_FAILURE,
                    detail=dict(final_state.get("finish_diagnostic") or {}),
                    usage=usage_totals,
                    timings=timings(),
                )
                return
            if finish_reason == "type_check_failed":
                await self._finish(
                    conversation_id,
                    turn_id,
                    outcome=ev.FAILED,
                    reason=ev.TYPE_CHECK_FAILED,
                    detail=dict(final_state.get("finish_diagnostic") or {}),
                    usage=usage_totals,
                    timings=timings(),
                )
                return
            if finish_reason:
                await self._finish(
                    conversation_id,
                    turn_id,
                    outcome=ev.FAILED,
                    reason=ev.INTERNAL,
                    detail={
                        "finish_reason": finish_reason,
                        **dict(final_state.get("finish_diagnostic") or {}),
                    },
                    usage=usage_totals,
                    timings=timings(),
                )
                return
            if final_state.get("continue_required"):
                diagnostics = await registry.diagnostics(tool_context)
                await self._finish(
                    conversation_id,
                    turn_id,
                    outcome=ev.FAILED,
                    reason=ev.UNFINISHED_WORK,
                    detail=diagnostics,
                    usage=usage_totals,
                    timings=timings(),
                )
                return
            if final_state.get("task_completed"):
                await self._finish(
                    conversation_id,
                    turn_id,
                    outcome=ev.COMPLETED,
                    usage=usage_totals,
                    timings=timings(),
                )
                return
            await self._finish(
                conversation_id,
                turn_id,
                outcome=ev.FAILED,
                reason=ev.INTERNAL,
                detail="turn ended without a result",
                usage=usage_totals,
                timings=timings(),
            )
        except asyncio.CancelledError:
            await self._finish(
                conversation_id, turn_id, outcome=ev.CANCELLED, usage=usage_totals, timings=timings()
            )
            raise
        except Exception as exc:  # noqa: BLE001 - never leave the conversation running
            logger.exception(
                "Unable to finish admitted turn %s", turn_id,
                extra={"conversation_id": conversation_id, "turn_id": turn_id},
            )
            await self._finish(
                conversation_id,
                turn_id,
                outcome=ev.FAILED,
                reason=ev.INTERNAL,
                detail=f"{type(exc).__name__}: {exc}"[:1000],
                usage=usage_totals,
                timings=timings(),
            )
        finally:
            for task in (heartbeat_task, watcher_task, sandbox_task):
                if task is not None and not task.done():
                    task.cancel()
            await asyncio.gather(
                *(task for task in (heartbeat_task, watcher_task, sandbox_task) if task is not None),
                return_exceptions=True,
            )


__all__ = ["Runlet", "Hooks", "RunletConfig"]
