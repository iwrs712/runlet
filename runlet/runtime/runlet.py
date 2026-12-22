"""The Runlet facade: conversations, admission, live stream and recovery."""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from ..adapters.bus.memory import InMemoryEventBus
from ..adapters.storage.store import RunletStore
from ..core import events as ev
from ..core.loop import ToolLoop
from ..core.tools import ToolProvider
from ..ports.bus import EventBus
from ..ports.storage import (
    Admission,
    Conversation,
    ConversationNotFound,
    SteerAdmission,
    Store,
)
from ..tools.providers import AskUserProvider
from ..tools.sandbox_tools import SandboxToolProvider
from .config import RunletConfig, call_hook
from .turn import TurnRunner, settle_turn

logger = logging.getLogger(__name__)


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
        self.store: Store = self.config.store or RunletStore(self.config.database_url)
        self.bus: EventBus = self.config.bus or InMemoryEventBus()
        self.model = self.config.model
        self.instance_id = f"runlet-{uuid.uuid4().hex[:8]}"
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
        await call_hook(self.config, "on_shutdown")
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

    async def _run_turn(
        self,
        conversation_id: str,
        turn_id: str,
        signal: asyncio.Event,
        *,
        recovering: bool = False,
    ) -> None:
        """Load one admitted turn and hand it to a TurnRunner."""

        try:
            loaded = await self.store.load_turn(conversation_id, turn_id)
            if loaded is None:
                return
            if signal.is_set() or await self.store.cancel_requested(conversation_id, turn_id):
                await settle_turn(
                    self.store,
                    self.bus,
                    self.config,
                    conversation_id,
                    turn_id,
                    outcome=ev.CANCELLED,
                )
                return
            assert self.model is not None
            runner = TurnRunner(
                store=self.store,
                bus=self.bus,
                config=self.config,
                model=self.model,
                providers=self._providers,
                tool_loop=self._loop,
                instance_id=self.instance_id,
                conversation=loaded.conversation,
                started=loaded.started,
                suspension=loaded.suspension,
                signal=signal,
                recovering=recovering,
            )
            await runner.run()
        except asyncio.CancelledError:
            await settle_turn(
                self.store,
                self.bus,
                self.config,
                conversation_id,
                turn_id,
                outcome=ev.CANCELLED,
            )
            raise
        except Exception as exc:  # noqa: BLE001 - never leave the conversation running
            logger.exception(
                "Unable to finish admitted turn %s",
                turn_id,
                extra={"conversation_id": conversation_id, "turn_id": turn_id},
            )
            await settle_turn(
                self.store,
                self.bus,
                self.config,
                conversation_id,
                turn_id,
                outcome=ev.FAILED,
                reason=ev.INTERNAL,
                detail=f"{type(exc).__name__}: {exc}"[:1000],
            )



__all__ = ["Runlet"]
