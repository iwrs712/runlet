"""In-process event bus: one dictionary lookup per frame."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ...ports.bus import Subscription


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


__all__ = ["InMemoryEventBus"]
