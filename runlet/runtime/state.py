"""Conversation-scoped durable state adapter for tools."""

from __future__ import annotations

import asyncio
from typing import Any

from ..ports.storage import Store


class StoreConversationState:
    """Tool-visible key/value state backed by ``conversations.metadata``."""

    def __init__(self, store: Store) -> None:
        self.store = store
        self._locks: dict[str, asyncio.Lock] = {}

    def _lock(self, conversation_id: str) -> asyncio.Lock:
        lock = self._locks.get(conversation_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[conversation_id] = lock
        return lock

    async def get(self, conversation_id: str, key: str, default: Any = None) -> Any:
        conversation = await self.store.get_conversation(conversation_id)
        if conversation is None:
            return default
        meta = conversation.meta if isinstance(conversation.meta, dict) else {}
        return meta.get(key, default)

    async def set(self, conversation_id: str, key: str, value: Any) -> None:
        async with self._lock(conversation_id):
            await self.store.update_meta(conversation_id, {key: value})


__all__ = ["StoreConversationState"]
