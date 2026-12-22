"""Storage port: conversations, the event log, suspensions, checkpoints and leases."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

from ..core.events import Event


def _iso(value: datetime | None) -> str | None:
    """ISO-8601 with an explicit UTC offset (SQLite returns naive datetimes)."""

    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


class StoreError(Exception):
    """Base error of the store's admission rules."""


class ConversationNotFound(StoreError):
    def __init__(self, conversation_id: str) -> None:
        super().__init__(f"conversation {conversation_id!r} does not exist")
        self.conversation_id = conversation_id


class ConversationExists(StoreError):
    def __init__(self, conversation_id: str) -> None:
        super().__init__(f"conversation {conversation_id!r} already exists")
        self.conversation_id = conversation_id


class TurnInProgress(StoreError):
    def __init__(self, turn_id: str) -> None:
        super().__init__(f"conversation already has running turn {turn_id!r}")
        self.turn_id = turn_id


class TurnIdConflict(StoreError):
    def __init__(self, turn_id: str) -> None:
        super().__init__(f"turn id {turn_id!r} already names another conversation's turn")
        self.turn_id = turn_id


class NoRunningTurn(StoreError):
    def __init__(self, conversation_id: str) -> None:
        super().__init__(f"conversation {conversation_id!r} has no running turn")


@dataclass(frozen=True)
class Conversation:
    id: str
    title: str
    working_dir: str
    meta: dict[str, Any]
    next_event_seq: int
    running_turn_id: str | None
    last_outcome: str | None
    suspended_turn_id: str | None
    suspended_at_seq: int | None
    created_at: datetime
    updated_at: datetime
    lease_owner: str | None = None
    lease_expires_at: float | None = None

    @property
    def state(self) -> str:
        """What the conversation is doing, derived from its columns alone."""

        if self.running_turn_id:
            return "running"
        if self.last_outcome:
            return self.last_outcome
        return "idle"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "working_dir": self.working_dir,
            "metadata": dict(self.meta or {}),
            "state": self.state,
            "running_turn_id": self.running_turn_id,
            "last_outcome": self.last_outcome,
            "suspended_turn_id": self.suspended_turn_id,
            "next_event_seq": self.next_event_seq,
            "created_at": _iso(self.created_at),
            "updated_at": _iso(self.updated_at),
        }


@dataclass(frozen=True)
class Admission:
    event: ev.Event
    turn_id: str
    idempotent: bool


@dataclass(frozen=True)
class SteerAdmission:
    event: ev.Event
    turn_id: str
    idempotent: bool


@dataclass(frozen=True)
class Checkpoint:
    phase: str
    state: dict[str, Any]
    updated_at: datetime


@dataclass(frozen=True)
class LoadedTurn:
    conversation: Conversation
    started: ev.Event
    suspension: dict[str, Any] | None = None


class Store(Protocol):
    """The persistence boundary the runtime depends on."""

    async def create_tables(self) -> None: ...

    async def close(self) -> None: ...

    async def create_conversation(
        self,
        *,
        conversation_id: str | None = None,
        title: str | None = None,
        working_dir: str = "/workspace",
        metadata: Mapping[str, Any] | None = None,
    ) -> Conversation: ...

    async def get_conversation(self, conversation_id: str) -> Conversation | None: ...

    async def list_conversations(self, *, limit: int = 50, offset: int = 0) -> list[Conversation]: ...

    async def update_meta(self, conversation_id: str, patch: Mapping[str, Any]) -> Conversation: ...

    async def append_event(
        self,
        conversation_id: str,
        kind: str,
        *,
        turn_id: str = "",
        role: str = "system",
        data: Mapping[str, Any] | None = None,
    ) -> Event: ...

    async def list_events(
        self,
        conversation_id: str,
        *,
        after: int = 0,
        limit: int = 500,
        turn_id: str | None = None,
        kinds: Iterable[str] | None = None,
    ) -> list[Event]: ...

    async def admit_turn(
        self,
        conversation_id: str,
        *,
        turn_id: str | None = None,
        text: str = "",
        input: Mapping[str, Any] | None = None,
        owner: str | None = None,
        lease_seconds: float = 60.0,
    ) -> Admission: ...

    async def admit_steer(
        self, conversation_id: str, *, steer_id: str | None = None, text: str
    ) -> SteerAdmission: ...

    async def load_turn(self, conversation_id: str, turn_id: str) -> LoadedTurn | None: ...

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
    ) -> Event | None: ...

    async def request_cancel(self, conversation_id: str) -> str | None: ...

    async def cancel_requested(self, conversation_id: str, turn_id: str) -> bool: ...

    async def save_checkpoint(
        self,
        conversation_id: str,
        turn_id: str,
        *,
        phase: str,
        state: Mapping[str, Any],
    ) -> None: ...

    async def load_checkpoint(self, conversation_id: str, turn_id: str) -> Checkpoint | None: ...

    async def touch_lease(
        self, conversation_id: str, turn_id: str, owner: str, lease_seconds: float
    ) -> bool: ...

    async def stale_turns(self, *, now: float | None = None) -> list[tuple[str, str]]: ...

    async def try_claim_recovery(
        self,
        conversation_id: str,
        turn_id: str,
        owner: str,
        lease_seconds: float,
        *,
        now: float | None = None,
    ) -> bool: ...


__all__ = [
    "Admission",
    "Checkpoint",
    "Conversation",
    "ConversationExists",
    "ConversationNotFound",
    "LoadedTurn",
    "NoRunningTurn",
    "SteerAdmission",
    "Store",
    "StoreError",
    "TurnIdConflict",
    "TurnInProgress",
]
