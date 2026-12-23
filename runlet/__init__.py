"""Runlet: durable execution for tool-using LLM agents.

The public surface of the package. Internally the code is layered:

* ``runlet.core``      domain contracts, event vocabulary, tool loop (pure; no I/O)
* ``runlet.ports``     interfaces application services depend on
* ``runlet.tools``     tool registry, executor and built-in providers
* ``runlet.adapters``  models, sandboxes, storage, event bus, HTTP/SSE server
* ``runlet.runtime``   the :class:`Runlet` facade, turn execution, recovery
"""

from .core import events
from .adapters.bus.memory import InMemoryEventBus
from .adapters.bus.redis import RedisEventBus
from .adapters.http.server import create_app
from .adapters.observability import create_langfuse_hooks, create_otel_hooks
from .adapters.mcp import (
    MCPError,
    MCPServerConfig,
    MCPServerStatus,
    MCPToolCatalog,
    MCPToolProvider,
    create_mcp_tool_name,
)
from .adapters.models.openai import OpenAIChatClient, normalize_usage
from .adapters.sandboxes.e2b import E2BSandbox, E2BSandboxProvider
from .adapters.sandboxes.local import LocalSandbox, LocalSandboxProvider
from .adapters.storage.store import RunletStore
from .core.control import ControlFlow, Suspended, TurnCancelled, resuming, suspend
from .core.events import Event, Vocabulary, json_safe, live_output, sse_frame
from .core.retry import (
    ModelError,
    ModelRequestError,
    ModelThrottledError,
    ModelTransportError,
    RetryPolicy,
    is_retryable,
    is_throttled,
    retry_budget,
    retry_delay_seconds,
)
from .core.tools import (
    BaseToolProvider,
    ToolCall,
    ToolContext,
    ToolDefinition,
    ToolExecutor,
    ToolProvider,
    ToolResult,
)
from .ports.bus import EventBus, Subscription
from .ports.model import ModelClient
from .ports.sandbox import CommandResult, Sandbox, SandboxEntry, SandboxProvider, SandboxUnavailable
from .ports.storage import (
    Admission,
    Checkpoint,
    Conversation,
    ConversationExists,
    ConversationNotFound,
    LoadedTurn,
    NoRunningTurn,
    SteerAdmission,
    Store,
    StoreError,
    TurnIdConflict,
    TurnInProgress,
)
from .runtime import BASIC_TOOLS, BUILTIN_TOOLS, Agent, Hooks, ModelSpec, Runlet, RunletConfig, SandboxSpec, combine_hooks
from .tools.executor import RegistryToolExecutor
from .tools.providers import AskUserProvider
from .tools.registry import (
    FunctionToolProvider,
    Tool,
    ToolRegistry,
    result_from_value,
    schema_from_pydantic,
    tool,
)
from .tools.sandbox_tools import SandboxToolProvider
from .tools.todo import TodoProvider

__version__ = "0.1.0"

__all__ = [
    "BUILTIN_TOOLS",
    "BASIC_TOOLS",
    "create_otel_hooks",
    "create_langfuse_hooks",
    "SandboxSpec",
    "ModelSpec",
    "Agent",
    "create_mcp_tool_name",
    "combine_hooks",
    "TodoProvider",
    "MCPToolProvider",
    "MCPToolCatalog",
    "MCPServerStatus",
    "MCPServerConfig",
    "MCPError",
    "Admission",
    "AskUserProvider",
    "BaseToolProvider",
    "Checkpoint",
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
    "LoadedTurn",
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
    "RegistryToolExecutor",
    "RetryPolicy",
    "Runlet",
    "RunletConfig",
    "RunletStore",
    "Sandbox",
    "SandboxEntry",
    "SandboxProvider",
    "SandboxToolProvider",
    "SandboxUnavailable",
    "SteerAdmission",
    "Store",
    "StoreError",
    "Subscription",
    "Suspended",
    "Tool",
    "ToolCall",
    "ToolContext",
    "ToolDefinition",
    "ToolExecutor",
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
    "is_retryable",
    "is_throttled",
    "json_safe",
    "live_output",
    "normalize_usage",
    "result_from_value",
    "resuming",
    "retry_budget",
    "retry_delay_seconds",
    "schema_from_pydantic",
    "sse_frame",
    "suspend",
    "tool",
]
