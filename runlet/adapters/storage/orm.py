"""SQLAlchemy ORM rows for the storage adapter."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Index, Integer, String, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from ...core import events as ev


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


_utcnow = utcnow


class Base(DeclarativeBase):
    pass


class ConversationRow(Base):
    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    title: Mapped[str] = mapped_column(String(256), nullable=False, default="New conversation")
    working_dir: Mapped[str] = mapped_column(String(512), nullable=False, default="/workspace")
    #: Application-owned metadata, e.g. ``{"sandbox_id": "..."}``, model override.
    meta: Mapped[dict] = mapped_column("metadata", JSON, nullable=False, default=dict)

    #: The counter that assigns events.seq.
    next_event_seq: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    #: Reserved in the admission transaction, cleared with the turn's ending.
    running_turn_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    #: Durable cancellation for this exact turn.
    cancel_turn_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    #: The newest turn.ended outcome.
    last_outcome: Mapped[str | None] = mapped_column(String(32), nullable=True)
    #: The parked turn an answer may resume.
    suspended_turn_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    suspended_at_seq: Mapped[int | None] = mapped_column(Integer, nullable=True)

    #: The execution lease of the running turn.
    lease_owner: Mapped[str | None] = mapped_column(String(128), nullable=True)
    lease_expires_at: Mapped[float | None] = mapped_column(Float, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)


class EventRow(Base):
    __tablename__ = "events"
    __table_args__ = (
        UniqueConstraint("conversation_id", "seq", name="uq_events_conversation_seq"),
        Index("ix_events_conversation_kind", "conversation_id", "kind"),
        Index("ix_events_conversation_turn", "conversation_id", "turn_id"),
        Index("ix_events_turn_started", "turn_id", "kind"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    conversation_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False
    )
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    turn_id: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    role: Mapped[str] = mapped_column(String(16), nullable=False, default=ev.SYSTEM)
    data: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)


class SuspensionRow(Base):
    __tablename__ = "turn_suspensions"

    conversation_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("conversations.id", ondelete="CASCADE"), primary_key=True
    )
    turn_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    state: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)


class CheckpointRow(Base):
    """The tool loop's state after the last completed step of a running turn."""

    __tablename__ = "turn_checkpoints"

    conversation_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("conversations.id", ondelete="CASCADE"), primary_key=True
    )
    turn_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    phase: Mapped[str] = mapped_column(String(32), nullable=False)
    state: Mapped[dict] = mapped_column(JSON, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)


__all__ = [
    "Base",
    "CheckpointRow",
    "ConversationRow",
    "EventRow",
    "SuspensionRow",
    "utcnow",
]
