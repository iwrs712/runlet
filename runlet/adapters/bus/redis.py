"""A Redis Pub/Sub event bus for running the kernel on several processes.

One pub/sub subscription per process, one channel for the whole service; a
frame costs one dictionary lookup to route to local subscribers. Durable events
remain the database's rows, so a dropped live frame is recovered by the
stream's sequence-gap catch-up and never depends on Pub/Sub delivery.

Usage::

    bus = await RedisEventBus.create("redis://localhost:6379/0")
    kernel = Runlet(RunletConfig(..., bus=bus))
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Mapping
from typing import Any

from ...ports.bus import Subscription

logger = logging.getLogger(__name__)


class RedisEventBus:
    def __init__(
        self,
        client: Any,
        *,
        channel: str = "runlet:events",
        maxsize: int = 512,
    ) -> None:
        self._client = client
        self.channel = channel
        self.maxsize = maxsize
        self._subscribers: dict[str, set[Subscription]] = {}
        self._pubsub: Any | None = None
        self._reader: asyncio.Task[Any] | None = None
        self._starting = False
        self._closed = False

    @classmethod
    async def create(
        cls, redis_url: str, *, channel: str = "runlet:events", maxsize: int = 512
    ) -> "RedisEventBus":
        try:
            from redis import asyncio as redis_asyncio  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional extra
            raise RuntimeError("install runlet[redis] to use RedisEventBus") from exc
        client = redis_asyncio.from_url(redis_url, decode_responses=True)
        bus = cls(client, channel=channel, maxsize=maxsize)
        await bus.start()
        return bus

    async def start(self) -> None:
        if self._reader is not None or self._starting:
            return
        self._starting = True
        try:
            self._pubsub = self._client.pubsub()
            await self._pubsub.subscribe(self.channel)
            self._reader = asyncio.create_task(self._read_loop())
        finally:
            self._starting = False

    async def _read_loop(self) -> None:
        assert self._pubsub is not None
        try:
            async for message in self._pubsub.listen():
                if message is None:
                    continue
                if message.get("type") != "message":
                    continue
                try:
                    payload = json.loads(message.get("data") or "")
                except (TypeError, ValueError):
                    continue
                conversation_id = str(payload.get("conversation_id") or "")
                event = payload.get("event")
                if conversation_id and isinstance(event, Mapping):
                    self._dispatch_local(conversation_id, event)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - the bus degrades, the database is the source
            logger.exception("Redis event bus reader stopped")

    def _dispatch_local(self, conversation_id: str, event: Mapping[str, Any]) -> None:
        for subscription in tuple(self._subscribers.get(conversation_id, ())):
            subscription.put(event)

    def subscribe(self, conversation_id: str) -> Subscription:
        subscription = Subscription(conversation_id, maxsize=self.maxsize)
        self._subscribers.setdefault(conversation_id, set()).add(subscription)
        # Start lazily if the bus was constructed but not started.
        if self._reader is None and not self._closed:
            try:
                asyncio.get_running_loop().create_task(self.start())
            except RuntimeError:
                pass
        return subscription

    def unsubscribe(self, subscription: Subscription) -> None:
        group = self._subscribers.get(subscription.conversation_id)
        if group is not None:
            group.discard(subscription)
            if not group:
                self._subscribers.pop(subscription.conversation_id, None)
        subscription.close()

    async def publish(self, conversation_id: str, event: Mapping[str, Any]) -> None:
        if self._closed:
            return
        payload = json.dumps(
            {"conversation_id": conversation_id, "event": dict(event)}, default=str
        )
        await self._client.publish(self.channel, payload)

    async def close(self) -> None:
        self._closed = True
        if self._reader is not None:
            self._reader.cancel()
            await asyncio.gather(self._reader, return_exceptions=True)
            self._reader = None
        if self._pubsub is not None:
            try:
                await self._pubsub.close()
            except Exception:  # noqa: BLE001
                pass
            self._pubsub = None
        for group in tuple(self._subscribers.values()):
            for subscription in tuple(group):
                subscription.close()
        self._subscribers.clear()
        close = getattr(self._client, "aclose", None) or getattr(self._client, "close", None)
        if callable(close):
            result = close()
            if asyncio.iscoroutine(result):
                await result


__all__ = ["RedisEventBus"]
