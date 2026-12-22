"""Application configuration and lifecycle hooks."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..core.events import Vocabulary
from ..core.retry import RetryPolicy
from ..core.tools import ToolProvider
from ..ports.bus import EventBus
from ..ports.model import ModelClient
from ..ports.sandbox import SandboxProvider
from ..ports.storage import Conversation, Store


@dataclass
class Hooks:
    """Optional callbacks for the embedding application (billing, metrics, UI)."""

    on_model_call: Callable[..., Awaitable[Any]] | None = None
    on_turn_end: Callable[..., Awaitable[Any]] | None = None
    on_turn_start: Callable[..., Awaitable[Any]] | None = None


@dataclass
class RunletConfig:
    """Everything one Runlet instance needs; every field has a working default."""

    database_url: str = "sqlite+aiosqlite:///./runlet.db"
    #: Inject a pre-built store instead of using ``RunletStore(database_url)``.
    store: Store | None = None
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
    vocabulary: Vocabulary = field(default_factory=Vocabulary)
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


async def call_hook(config: RunletConfig, name: str, **kwargs: Any) -> None:
    """Invoke one optional hook; a failing hook is logged, never raised."""

    if config.hooks is None:
        return
    hook = getattr(config.hooks, name, None)
    if hook is None:
        return
    import logging

    try:
        await hook(**kwargs)
    except Exception:  # noqa: BLE001 - hooks never fail a turn
        logging.getLogger(__name__).warning("%s hook failed", name, exc_info=True)


__all__ = ["Hooks", "RunletConfig", "call_hook"]
