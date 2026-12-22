"""The event bus port and its subscription queue."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any, Protocol


class Subscription:
    """One reader's bounded queue of live frames."""

    def __init__(self, conversation_id: str, *, maxsize: int = 512) -> None:
        self.conversation_id = conversation_id
        self.queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=maxsize)
        self.closed = False

    def put(self, event: Mapping[str, Any]) -> None:
        if self.closed:
            return
        try:
            self.queue.put_nowait(dict(event))
        except asyncio.QueueFull:
            # Dropped on purpose: PG replay catches the reader up.
            pass

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self.queue.put_nowait(None)
        except asyncio.QueueFull:
            try:
                self.queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
            try:
                self.queue.put_nowait(None)
            except asyncio.QueueFull:
                pass

    async def get(self) -> dict[str, Any] | None:
        return await self.queue.get()


class EventBus(Protocol):
    def subscribe(self, conversation_id: str) -> Subscription: ...

    def unsubscribe(self, subscription: Subscription) -> None: ...

    async def publish(self, conversation_id: str, event: Mapping[str, Any]) -> None: ...

    async def close(self) -> None: ...


__all__ = ["EventBus", "Subscription"]
