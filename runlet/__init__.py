"""runlet: durable execution for tool-using LLM agents.

Public surface:

* :class:`Runlet` / :class:`RunletConfig` — conversation, turn and recovery control plane.
* :class:`OpenAIChatClient` — streaming OpenAI-compatible model client (the ``ModelClient`` protocol).
* :class:`LocalSandboxProvider` / :class:`E2BSandboxProvider` — the ``SandboxProvider`` protocol, local and E2B.
* :class:`ToolRegistry`, :func:`tool`, :class:`ToolContext`, :class:`ToolResult` — tool contracts.
* :func:`create_app` — the FastAPI + SSE server for a kernel.
"""

from . import events
from .bus import EventBus, InMemoryEventBus, Subscription
from .bus_redis import RedisEventBus
from .control import ControlFlow, Suspended, TurnCancelled, resuming, suspend
from .e2b_sandbox import E2BSandbox, E2BSandboxProvider
from .events import Event, Vocabulary, live_output, sse_frame
from .model import (
    ModelClient,
    ModelError,
    ModelRequestError,
    ModelThrottledError,
    ModelTransportError,
    OpenAIChatClient,
    RetryPolicy,
)
from .providers import AskUserProvider
from .runner import Runlet, Hooks, RunletConfig
from .sandbox import (
    CommandResult,
    LocalSandbox,
    LocalSandboxProvider,
    Sandbox,
    SandboxEntry,
    SandboxProvider,
    SandboxUnavailable,
)
from .sandbox_tools import SandboxToolProvider
from .server import create_app
from .store import (
    Conversation,
    ConversationExists,
    ConversationNotFound,
    RunletStore,
    NoRunningTurn,
    StoreError,
    TurnIdConflict,
    TurnInProgress,
)
from .tools import (
    BaseToolProvider,
    FunctionToolProvider,
    Tool,
    ToolCall,
    ToolContext,
    ToolDefinition,
    ToolProvider,
    ToolRegistry,
    ToolResult,
    tool,
)

__version__ = "0.1.0"

__all__ = [
    "Runlet",
    "AskUserProvider",
    "BaseToolProvider",
    "CommandResult",
    "ControlFlow",
    "Conversation",
    "ConversationExists",
    "ConversationNotFound",
    "E2BSandbox",
    "E2BSandboxProvider",
    "Event",
    "EventBus",
    "FunctionToolProvider",
    "Hooks",
    "InMemoryEventBus",
    "RunletConfig",
    "RunletStore",
    "LocalSandbox",
    "LocalSandboxProvider",
    "ModelClient",
    "ModelError",
    "ModelRequestError",
    "ModelThrottledError",
    "ModelTransportError",
    "NoRunningTurn",
    "OpenAIChatClient",
    "RedisEventBus",
    "RetryPolicy",
    "Sandbox",
    "SandboxEntry",
    "SandboxProvider",
    "SandboxToolProvider",
    "SandboxUnavailable",
    "StoreError",
    "Subscription",
    "Suspended",
    "Tool",
    "ToolCall",
    "ToolContext",
    "ToolDefinition",
    "ToolProvider",
    "ToolRegistry",
    "ToolResult",
    "TurnCancelled",
    "TurnIdConflict",
    "TurnInProgress",
    "Vocabulary",
    "__version__",
    "create_app",
    "events",
    "live_output",
    "resuming",
    "suspend",
    "sse_frame",
    "tool",
]
