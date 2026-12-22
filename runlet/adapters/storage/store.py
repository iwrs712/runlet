"""SQLAlchemy implementation of the storage port (PostgreSQL and SQLite)."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator, Iterable, Mapping
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import and_, delete, or_, select, update
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from ...core import events as ev
from ...ports.storage import (
    Admission,
    Checkpoint,
    Conversation,
    ConversationExists,
    ConversationNotFound,
    LoadedTurn,
    NoRunningTurn,
    SteerAdmission,
    StoreError,
    TurnIdConflict,
    TurnInProgress,
)
from .orm import (
    Base,
    CheckpointRow,
    ConversationRow,
    EventRow,
    SuspensionRow,
    utcnow as _utcnow,
)


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def json_safe(value: Any) -> Any:
    """A JSON-round-tripped copy: whatever is stored can always be read back."""

    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def _conversation(row: ConversationRow) -> Conversation:
    return Conversation(
        id=row.id,
        title=row.title,
        working_dir=row.working_dir,
        meta=dict(row.meta or {}),
        next_event_seq=row.next_event_seq,
        running_turn_id=row.running_turn_id,
        last_outcome=row.last_outcome,
        suspended_turn_id=row.suspended_turn_id,
        suspended_at_seq=row.suspended_at_seq,
        created_at=row.created_at,
        updated_at=row.updated_at,
        lease_owner=row.lease_owner,
        lease_expires_at=row.lease_expires_at,
    )


def event_from_row(row: EventRow) -> ev.Event:
    return ev.Event(
        kind=row.kind,
        turn_id=row.turn_id or "",
        role=row.role,
        data=dict(row.data or {}),
        seq=row.seq,
        at=_iso(row.created_at),
        id=row.id,
    )


class RunletStore:
    """Conversation and event persistence with turn admission and leases."""

    def __init__(self, database_url: str, *, echo: bool = False) -> None:
        self.database_url = database_url
        self._is_sqlite = database_url.startswith("sqlite")
        kwargs: dict[str, Any] = {"echo": echo}
        if self._is_sqlite:
            kwargs["connect_args"] = {"timeout": 30}
            if ":memory:" in database_url or database_url.rstrip("/") == "sqlite+aiosqlite:":
                kwargs["poolclass"] = StaticPool
        self.engine: AsyncEngine = create_async_engine(database_url, **kwargs)
        self._sessions = async_sessionmaker(self.engine, expire_on_commit=False, class_=AsyncSession)
        # SQLite allows one writer at a time; serialising in-process keeps the
        # seq assignment deterministic instead of failing on a locked database.
        self._write_lock = asyncio.Lock()

    async def create_tables(self) -> None:
        async with self.engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

    async def close(self) -> None:
        await self.engine.dispose()

    @asynccontextmanager
    async def _session(self, *, write: bool = False) -> AsyncIterator[AsyncSession]:
        if write and self._is_sqlite:
            async with self._write_lock:
                async with self._sessions() as session:
                    yield session
        else:
            async with self._sessions() as session:
                yield session

    # -- Conversations -----------------------------------------------------

    async def create_conversation(
        self,
        *,
        conversation_id: str | None = None,
        title: str | None = None,
        working_dir: str = "/workspace",
        metadata: Mapping[str, Any] | None = None,
    ) -> Conversation:
        cid = conversation_id or f"conv-{uuid.uuid4().hex[:16]}"
        async with self._session(write=True) as session:
            if await session.get(ConversationRow, cid) is not None:
                raise ConversationExists(cid)
            row = ConversationRow(
                id=cid,
                title=title or "New conversation",
                working_dir=working_dir,
                meta=json_safe(dict(metadata or {})),
            )
            session.add(row)
            await session.commit()
            return _conversation(row)

    async def get_conversation(self, conversation_id: str) -> Conversation | None:
        async with self._session() as session:
            row = await session.get(ConversationRow, conversation_id)
            return _conversation(row) if row is not None else None

    async def list_conversations(self, *, limit: int = 50, offset: int = 0) -> list[Conversation]:
        async with self._session() as session:
            rows = (
                await session.execute(
                    select(ConversationRow)
                    .order_by(ConversationRow.created_at.desc())
                    .limit(max(1, min(int(limit), 200)))
                    .offset(max(0, int(offset)))
                )
            ).scalars().all()
            return [_conversation(row) for row in rows]

    async def update_meta(self, conversation_id: str, patch: Mapping[str, Any]) -> Conversation:
        async with self._session(write=True) as session:
            row = await session.get(ConversationRow, conversation_id, with_for_update=True)
            if row is None:
                raise ConversationNotFound(conversation_id)
            merged = {**(row.meta or {}), **patch}
            row.meta = json_safe(merged)
            row.updated_at = _utcnow()
            await session.commit()
            return _conversation(row)

    # -- Events ------------------------------------------------------------

    def _append_row(
        self,
        session: AsyncSession,
        conversation: ConversationRow,
        kind: str,
        *,
        turn_id: str = "",
        role: str = ev.SYSTEM,
        data: Mapping[str, Any] | None = None,
    ) -> ev.Event:
        seq = conversation.next_event_seq
        now = _utcnow()
        payload = json_safe(dict(data or {}))
        row = EventRow(
            id=str(uuid.uuid4()),
            conversation_id=conversation.id,
            seq=seq,
            turn_id=turn_id or "",
            kind=kind,
            role=role,
            data=payload,
            created_at=now,
        )
        session.add(row)
        conversation.next_event_seq = seq + 1
        conversation.updated_at = now
        return ev.Event(
            kind=kind,
            turn_id=turn_id or "",
            role=role,
            data=payload,
            seq=seq,
            at=_iso(now),
            id=row.id,
        )

    async def append_event(
        self,
        conversation_id: str,
        kind: str,
        *,
        turn_id: str = "",
        role: str = ev.SYSTEM,
        data: Mapping[str, Any] | None = None,
    ) -> ev.Event:
        """Append one durable event, assigning its seq under the row lock."""

        async with self._session(write=True) as session:
            conversation = await session.get(ConversationRow, conversation_id, with_for_update=True)
            if conversation is None:
                raise ConversationNotFound(conversation_id)
            event = self._append_row(
                session, conversation, kind, turn_id=turn_id, role=role, data=data
            )
            await session.commit()
            return event

    async def list_events(
        self,
        conversation_id: str,
        *,
        after: int = 0,
        limit: int = 500,
        turn_id: str | None = None,
        kinds: Iterable[str] | None = None,
    ) -> list[ev.Event]:
        statement = (
            select(EventRow)
            .where(EventRow.conversation_id == conversation_id, EventRow.seq > max(0, int(after)))
            .order_by(EventRow.seq)
            .limit(max(1, min(int(limit), 1000)))
        )
        if turn_id is not None:
            statement = statement.where(EventRow.turn_id == turn_id)
        if kinds is not None:
            kind_set = tuple(kinds)
            if not kind_set:
                return []
            statement = statement.where(EventRow.kind.in_(kind_set))
        async with self._session() as session:
            rows = (await session.execute(statement)).scalars().all()
            return [event_from_row(row) for row in rows]

    # -- Turn admission ----------------------------------------------------

    async def admit_turn(
        self,
        conversation_id: str,
        *,
        turn_id: str | None = None,
        text: str = "",
        input: Mapping[str, Any] | None = None,
        owner: str | None = None,
        lease_seconds: float = 60.0,
    ) -> Admission:
        """Write one ``turn.started`` and reserve the conversation. Idempotent on ``turn_id``."""

        tid = turn_id or uuid.uuid4().hex
        async with self._session(write=True) as session:
            conversation = await session.get(
                ConversationRow, conversation_id, with_for_update=True
            )
            if conversation is None:
                raise ConversationNotFound(conversation_id)

            existing = (
                await session.execute(
                    select(EventRow).where(
                        EventRow.kind == ev.TURN_STARTED, EventRow.turn_id == tid
                    )
                )
            ).scalars().first()
            if existing is not None:
                if existing.conversation_id != conversation_id:
                    raise TurnIdConflict(tid)
                return Admission(event_from_row(existing), tid, True)

            if conversation.running_turn_id:
                raise TurnInProgress(conversation.running_turn_id)

            awaiting = conversation.last_outcome == ev.AWAITING_INPUT
            data = dict(input) if isinstance(input, Mapping) else {}
            if not data:
                data = {"type": "answer" if awaiting else "message", "text": text}
            else:
                data.setdefault("type", "answer" if awaiting else "message")
                data.setdefault("text", text)
            if awaiting and data.get("type") == "message":
                data["type"] = "answer"

            event = self._append_row(
                session,
                conversation,
                ev.TURN_STARTED,
                turn_id=tid,
                role=ev.USER,
                data={"input": data},
            )
            conversation.running_turn_id = tid
            conversation.cancel_turn_id = None
            if owner is not None:
                conversation.lease_owner = owner
                conversation.lease_expires_at = time.time() + float(lease_seconds)

            text_value = str(data.get("text") or "").strip()
            if text_value and conversation.title in {"", "New conversation"}:
                conversation.title = text_value.splitlines()[0][:80]
            await session.commit()
            return Admission(event, tid, False)

    async def admit_steer(
        self,
        conversation_id: str,
        *,
        steer_id: str | None = None,
        text: str,
    ) -> SteerAdmission:
        """Join a user message to the running turn, or refuse."""

        sid = steer_id or uuid.uuid4().hex
        async with self._session(write=True) as session:
            conversation = await session.get(
                ConversationRow, conversation_id, with_for_update=True
            )
            if conversation is None:
                raise ConversationNotFound(conversation_id)
            running = conversation.running_turn_id
            if not running:
                raise NoRunningTurn(conversation_id)
            rows = (
                await session.execute(
                    select(EventRow).where(
                        EventRow.conversation_id == conversation_id,
                        EventRow.kind == ev.STEER,
                        EventRow.turn_id == running,
                    )
                )
            ).scalars().all()
            for row in rows:
                if str((row.data or {}).get("steer_id") or "") == sid:
                    return SteerAdmission(event_from_row(row), running, True)
            event = self._append_row(
                session,
                conversation,
                ev.STEER,
                turn_id=running,
                role=ev.USER,
                data={"steer_id": sid, "text": text},
            )
            await session.commit()
            return SteerAdmission(event, running, False)

    async def load_turn(self, conversation_id: str, turn_id: str) -> LoadedTurn | None:
        """The conversation, its started event, and a suspension an answer resumes."""

        async with self._session() as session:
            conversation = await session.get(ConversationRow, conversation_id)
            if conversation is None or conversation.running_turn_id != turn_id:
                return None
            started = (
                await session.execute(
                    select(EventRow).where(
                        EventRow.conversation_id == conversation_id,
                        EventRow.kind == ev.TURN_STARTED,
                        EventRow.turn_id == turn_id,
                    )
                )
            ).scalars().first()
            if started is None:
                return None
            view = _conversation(conversation)
            suspension = None
            data = started.data if isinstance(started.data, Mapping) else {}
            turn_input = data.get("input") if isinstance(data.get("input"), Mapping) else {}
            if turn_input.get("type") == "answer" and conversation.suspended_turn_id:
                parked = await session.get(
                    SuspensionRow, (conversation_id, conversation.suspended_turn_id)
                )
                if parked is not None:
                    suspension = dict(parked.state or {})
            return LoadedTurn(
                conversation=view,
                started=event_from_row(started),
                suspension=suspension,
            )

    async def finish_turn(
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
    ) -> ev.Event | None:
        """Commit the ending, clear the lease and park or unpark the suspension."""

        async with self._session(write=True) as session:
            conversation = await session.get(
                ConversationRow, conversation_id, with_for_update=True
            )
            if conversation is None or conversation.running_turn_id != turn_id:
                return None
            event = self._append_row(
                session,
                conversation,
                ev.TURN_ENDED,
                turn_id=turn_id,
                role=ev.SYSTEM,
                data={
                    "outcome": outcome,
                    "reason": reason,
                    "detail": detail,
                    "usage": dict(usage or {}),
                    "timings": dict(timings or {}),
                },
            )
            conversation.running_turn_id = None
            if conversation.cancel_turn_id == turn_id:
                conversation.cancel_turn_id = None
            conversation.lease_owner = None
            conversation.lease_expires_at = None
            conversation.last_outcome = outcome
            if outcome == ev.AWAITING_INPUT and suspension is not None:
                parked = await session.get(SuspensionRow, (conversation_id, turn_id))
                if parked is None:
                    session.add(
                        SuspensionRow(
                            conversation_id=conversation_id,
                            turn_id=turn_id,
                            state=json_safe(dict(suspension)),
                            created_at=_utcnow(),
                        )
                    )
                else:
                    parked.state = json_safe(dict(suspension))
                conversation.suspended_turn_id = turn_id
                conversation.suspended_at_seq = event.seq
            else:
                conversation.suspended_turn_id = None
                conversation.suspended_at_seq = None
                await session.execute(
                    delete(SuspensionRow).where(SuspensionRow.conversation_id == conversation_id)
                )
            await session.execute(
                delete(CheckpointRow).where(
                    CheckpointRow.conversation_id == conversation_id,
                    CheckpointRow.turn_id == turn_id,
                )
            )
            await session.commit()
            return event

    # -- Cancellation ------------------------------------------------------

    async def request_cancel(self, conversation_id: str) -> str | None:
        """Record a durable stop. Returns the running turn id the caller should signal."""

        async with self._session(write=True) as session:
            conversation = await session.get(
                ConversationRow, conversation_id, with_for_update=True
            )
            if conversation is None:
                raise ConversationNotFound(conversation_id)
            if conversation.running_turn_id:
                conversation.cancel_turn_id = conversation.running_turn_id
                await session.commit()
                return conversation.running_turn_id
            if conversation.last_outcome == ev.AWAITING_INPUT:
                conversation.last_outcome = ev.CANCELLED
                conversation.suspended_turn_id = None
                conversation.suspended_at_seq = None
                await session.execute(
                    delete(SuspensionRow).where(SuspensionRow.conversation_id == conversation_id)
                )
                await session.commit()
            return None

    async def cancel_requested(self, conversation_id: str, turn_id: str) -> bool:
        async with self._session() as session:
            value = (
                await session.execute(
                    select(ConversationRow.cancel_turn_id).where(
                        ConversationRow.id == conversation_id
                    )
                )
            ).scalar_one_or_none()
            return str(value or "") == turn_id

    # -- Checkpoints and leases -------------------------------------------

    async def save_checkpoint(
        self,
        conversation_id: str,
        turn_id: str,
        *,
        phase: str,
        state: Mapping[str, Any],
    ) -> None:
        payload = json_safe(dict(state))
        async with self._session(write=True) as session:
            row = await session.get(CheckpointRow, (conversation_id, turn_id))
            if row is None:
                session.add(
                    CheckpointRow(
                        conversation_id=conversation_id,
                        turn_id=turn_id,
                        phase=phase,
                        state=payload,
                        updated_at=_utcnow(),
                    )
                )
            else:
                row.phase = phase
                row.state = payload
                row.updated_at = _utcnow()
            await session.commit()

    async def load_checkpoint(self, conversation_id: str, turn_id: str) -> Checkpoint | None:
        async with self._session() as session:
            row = await session.get(CheckpointRow, (conversation_id, turn_id))
            if row is None:
                return None
            return Checkpoint(phase=row.phase, state=dict(row.state or {}), updated_at=row.updated_at)

    async def touch_lease(
        self, conversation_id: str, turn_id: str, owner: str, lease_seconds: float
    ) -> bool:
        """Extend the lease if this owner still holds the turn."""

        async with self._session(write=True) as session:
            result = await session.execute(
                update(ConversationRow)
                .where(
                    ConversationRow.id == conversation_id,
                    ConversationRow.running_turn_id == turn_id,
                    ConversationRow.lease_owner == owner,
                )
                .values(
                    lease_expires_at=time.time() + float(lease_seconds),
                    updated_at=_utcnow(),
                )
            )
            await session.commit()
            return bool(result.rowcount)

    async def stale_turns(self, *, now: float | None = None) -> list[tuple[str, str]]:
        """Conversations whose running turn has no live lease."""

        moment = time.time() if now is None else float(now)
        async with self._session() as session:
            rows = (
                await session.execute(
                    select(ConversationRow.id, ConversationRow.running_turn_id).where(
                        ConversationRow.running_turn_id.is_not(None),
                        or_(
                            ConversationRow.lease_expires_at.is_(None),
                            ConversationRow.lease_expires_at < moment,
                        ),
                    )
                )
            ).all()
            return [(str(row[0]), str(row[1])) for row in rows if row[1]]

    async def try_claim_recovery(
        self,
        conversation_id: str,
        turn_id: str,
        owner: str,
        lease_seconds: float,
        *,
        now: float | None = None,
    ) -> bool:
        """Take over a stale turn with one conditional UPDATE (SKIP LOCKED in spirit)."""

        moment = time.time() if now is None else float(now)
        async with self._session(write=True) as session:
            result = await session.execute(
                update(ConversationRow)
                .where(
                    and_(
                        ConversationRow.id == conversation_id,
                        ConversationRow.running_turn_id == turn_id,
                        or_(
                            ConversationRow.lease_expires_at.is_(None),
                            ConversationRow.lease_expires_at < moment,
                        ),
                    )
                )
                .values(
                    lease_owner=owner,
                    lease_expires_at=moment + float(lease_seconds),
                    updated_at=_utcnow(),
                )
            )
            await session.commit()
            return bool(result.rowcount)


__all__ = ["RunletStore", "event_from_row", "json_safe"]
