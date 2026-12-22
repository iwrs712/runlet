"""Live-frame fan-out to subscribers of one conversation.

The default bus is in-process: every subscriber gets a bounded queue, and a
frame the queue cannot hold is dropped. That is safe because durable events are
replayed from the database whenever the stream sees a sequence gap or its
keepalive fires. For multi-process deployments use
:class:`runlet.bus_redis.RedisEventBus`, which fans out through one Redis
subscription per process.
"""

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


class InMemoryEventBus:
    """Per-process fan-out: one dictionary lookup per frame."""

    def __init__(self) -> None:
        self._subscribers: dict[str, set[Subscription]] = {}

    def subscribe(self, conversation_id: str) -> Subscription:
        subscription = Subscription(conversation_id)
        self._subscribers.setdefault(conversation_id, set()).add(subscription)
        return subscription

    def unsubscribe(self, subscription: Subscription) -> None:
        group = self._subscribers.get(subscription.conversation_id)
        if group is not None:
            group.discard(subscription)
            if not group:
                self._subscribers.pop(subscription.conversation_id, None)
        subscription.close()

    async def publish(self, conversation_id: str, event: Mapping[str, Any]) -> None:
        for subscription in tuple(self._subscribers.get(conversation_id, ())):
            subscription.put(event)

    async def close(self) -> None:
        for group in tuple(self._subscribers.values()):
            for subscription in tuple(group):
                subscription.close()
        self._subscribers.clear()


__all__ = ["EventBus", "InMemoryEventBus", "Subscription"]
