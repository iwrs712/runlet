"""Declarative agent configuration: one spec builds a ready ``Runlet``.

    from runlet import Agent

    agent = Agent.from_yaml("agent.yaml")
    kernel = agent.build()
    await kernel.start()

Or in Python::

    agent = Agent(
        instructions="You are a concise coding agent.",
        model={"name": "gpt-4o-mini", "base_url": "http://localhost:4000/v1"},
        sandbox="local",
        tools=["sandbox", "todo", "ask_user"],
    )
    kernel = agent.build()

A default ``Agent()`` has **no tools** (``tools=()``), like a bare model
client. Built-in tools are named and opt-in: ``"sandbox"``
(bash/read/write/edit/glob/grep), ``"todo"`` and ``"ask_user"``; the common
set is exported as ``BASIC_TOOLS``. Custom ``Tool`` objects or ``ToolProvider``
instances can be listed in ``tools`` directly in Python. MCP servers are
declared in ``mcp_servers`` (Streamable HTTP or stdio). ``otel`` / ``langfuse``
turn the optional observability hooks on without wiring them by hand.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from ..adapters.mcp import MCPServerConfig, MCPToolProvider
from ..adapters.models.openai import OpenAIChatClient
from ..adapters.sandboxes.e2b import E2BSandboxProvider
from ..adapters.sandboxes.local import LocalSandboxProvider
from ..core.tools import ToolProvider
from ..ports.model import ModelClient
from ..ports.sandbox import SandboxProvider
from ..tools.providers import AskUserProvider
from ..tools.registry import FunctionToolProvider, Tool
from ..tools.sandbox_tools import SandboxToolProvider
from ..tools.todo import TodoProvider
from .config import Hooks, RunletConfig, combine_hooks
from .runlet import Runlet

DEFAULT_INSTRUCTIONS = (
    "You are a helpful agent. Use the tools available to you to complete the user's request. "
    "When the work is done, answer the user directly and concisely."
)
BUILTIN_TOOLS = ("sandbox", "todo", "ask_user")
#: The usual starter set: file/command tools, todo list and ask_user.
BASIC_TOOLS = BUILTIN_TOOLS


@dataclass
class ModelSpec:
    """Configuration for the built-in OpenAI-compatible model client."""

    name: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    headers: dict[str, str] = field(default_factory=dict)
    extra_body: dict[str, Any] = field(default_factory=dict)
    timeout: float = 300.0
    first_token_timeout: float = 300.0
    idle_timeout: float = 120.0

    def build(self) -> ModelClient:
        api_key = self.api_key if self.api_key is not None else os.environ.get(self.api_key_env, "")
        return OpenAIChatClient(
            base_url=self.base_url,
            api_key=api_key,
            model=self.name,
            headers=self.headers,
            extra_body=self.extra_body,
            timeout=self.timeout,
            first_token_timeout=self.first_token_timeout,
            idle_timeout=self.idle_timeout,
        )


@dataclass
class SandboxSpec:
    """Configuration for the built-in local or E2B sandbox provider."""

    type: str = "local"
    template: str | None = None
    timeout: int = 1800
    working_dir: str | None = None
    root_dir: str | None = None
    api_key: str | None = None
    api_key_env: str = "E2B_API_KEY"
    envs: dict[str, str] = field(default_factory=dict)
    pause_on_close: bool = False

    def __post_init__(self) -> None:
        normalized = self.type.strip().lower()
        if normalized in {"off", "disabled", "false", ""}:
            normalized = "none"
        if normalized not in {"local", "e2b", "none"}:
            raise ValueError(f"unsupported sandbox type: {self.type!r} (use 'local', 'e2b' or 'none')")
        self.type = normalized

    def build(self) -> SandboxProvider | None:
        if self.type == "none":
            return None
        if self.type == "local":
            kwargs: dict[str, Any] = {}
            if self.root_dir is not None:
                kwargs["root_dir"] = self.root_dir
            if self.working_dir is not None:
                kwargs["working_dir"] = self.working_dir
            return LocalSandboxProvider(**kwargs)
        api_key = self.api_key if self.api_key is not None else os.environ.get(self.api_key_env)
        return E2BSandboxProvider(
            template=self.template,
            timeout=self.timeout,
            working_dir=self.working_dir or "/home/user/workspace",
            api_key=api_key,
            envs=self.envs or None,
            pause_on_close=self.pause_on_close,
        )


def _build_model(value: Any) -> ModelClient:
    if value is None:
        return OpenAIChatClient()
    if isinstance(value, ModelSpec):
        return value.build()
    if isinstance(value, str):
        return ModelSpec(name=value).build()
    if isinstance(value, Mapping):
        return ModelSpec(**dict(value)).build()
    return value


def _build_sandbox(value: Any) -> SandboxProvider | None:
    if value is None or value is False:
        return None
    if isinstance(value, SandboxSpec):
        return value.build()
    if isinstance(value, str):
        return SandboxSpec(type=value).build()
    if isinstance(value, Mapping):
        return SandboxSpec(**dict(value)).build()
    return value


def _build_mcp_server(value: Any, index: int) -> MCPServerConfig:
    if isinstance(value, MCPServerConfig):
        return value
    if isinstance(value, str):
        return MCPServerConfig(name=f"mcp{index}", url=value)
    if isinstance(value, Mapping):
        return MCPServerConfig(**dict(value))
    raise TypeError(f"unsupported MCP server specification: {value!r}")


@dataclass
class Agent:
    """Declarative description of an agent; :meth:`build` returns a Runlet."""

    name: str = "assistant"
    instructions: str = DEFAULT_INSTRUCTIONS
    model: Any = None
    sandbox: Any = "local"
    tools: Sequence[Any] = ()
    mcp_servers: Sequence[Any] = ()
    database_url: str = "sqlite+aiosqlite:///./runlet.db"
    hooks: Hooks | None = None
    otel: bool | Mapping[str, Any] = False
    langfuse: bool | Mapping[str, Any] = False
    finish_check_command: str | None = None
    lease_seconds: float = 60.0
    heartbeat_seconds: float = 20.0
    repeated_failure_limit: int = 3
    concurrent_tools: bool = True
    recovery_interval: float | None = 30.0
    recover_on_start: bool = True
    keepalive_seconds: float = 15.0

    def build(self) -> Runlet:
        """Build the configured Runlet instance (not yet started)."""

        model = _build_model(self.model)
        sandbox = _build_sandbox(self.sandbox)
        providers: list[ToolProvider] = []
        custom_tools: list[Tool] = []
        for item in self.tools:
            if isinstance(item, str):
                if item == "sandbox":
                    if sandbox is None:
                        raise ValueError(
                            "Agent tools include 'sandbox' but sandbox is disabled; "
                            "set sandbox='local'/'e2b' or remove the tool"
                        )
                    providers.append(SandboxToolProvider())
                elif item == "todo":
                    providers.append(TodoProvider())
                elif item == "ask_user":
                    providers.append(AskUserProvider())
                else:
                    raise ValueError(
                        f"unknown built-in tool {item!r}; supported: {', '.join(BUILTIN_TOOLS)}"
                    )
            elif isinstance(item, Tool):
                custom_tools.append(item)
            elif callable(getattr(item, "definitions", None)) and callable(
                getattr(item, "execute", None)
            ):
                providers.append(item)
            else:
                raise TypeError(f"unsupported tool specification: {item!r}")
        if custom_tools:
            providers.append(FunctionToolProvider(custom_tools))
        if self.mcp_servers:
            servers = [
                _build_mcp_server(server, index)
                for index, server in enumerate(self.mcp_servers or ())
            ]
            providers.append(MCPToolProvider(servers=servers))

        hook_sources: list[Hooks] = []
        if self.hooks is not None:
            hook_sources.append(self.hooks)
        if self.otel:
            from ..adapters.observability import create_otel_hooks

            options = dict(self.otel) if isinstance(self.otel, Mapping) else {}
            hook_sources.append(create_otel_hooks(service_name=self.name, **options))
        if self.langfuse:
            from ..adapters.observability import create_langfuse_hooks

            options = dict(self.langfuse) if isinstance(self.langfuse, Mapping) else {}
            hook_sources.append(create_langfuse_hooks(**options))
        hooks = combine_hooks(*hook_sources) if hook_sources else None

        config = RunletConfig(
            database_url=self.database_url,
            model=model,
            system_prompt=self.instructions,
            sandbox=sandbox,
            providers=providers,
            hooks=hooks,
            lease_seconds=self.lease_seconds,
            heartbeat_seconds=self.heartbeat_seconds,
            repeated_failure_limit=self.repeated_failure_limit,
            finish_check_command=self.finish_check_command,
            concurrent_tools=self.concurrent_tools,
            allow_ask_user=False,
            sandbox_tools=False,
            recover_on_start=self.recover_on_start,
            recovery_interval=self.recovery_interval,
            keepalive_seconds=self.keepalive_seconds,
        )
        return Runlet(config)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Agent":
        """Build an Agent from a plain mapping (the shape of a YAML file)."""

        if not isinstance(data, Mapping):
            raise TypeError("an agent definition must be a mapping")
        allowed = {field.name for field in fields(cls)}
        unknown = sorted(set(data) - allowed)
        if unknown:
            raise ValueError(f"unknown agent field(s): {', '.join(unknown)}")
        kwargs = dict(data)
        if kwargs.get("hooks") is not None and not isinstance(kwargs["hooks"], Hooks):
            raise ValueError("hooks must be a Hooks instance (configure them in Python)")
        model = kwargs.get("model")
        if isinstance(model, str):
            kwargs["model"] = ModelSpec(name=model)
        elif isinstance(model, Mapping):
            kwargs["model"] = ModelSpec(**dict(model))
        sandbox = kwargs.get("sandbox")
        if isinstance(sandbox, Mapping):
            kwargs["sandbox"] = SandboxSpec(**dict(sandbox))
        if "mcp_servers" in kwargs:
            servers = kwargs["mcp_servers"] or []
            if not isinstance(servers, Sequence) or isinstance(servers, (str, bytes)):
                raise ValueError("mcp_servers must be a list")
            kwargs["mcp_servers"] = [
                _build_mcp_server(server, index) for index, server in enumerate(servers)
            ]
        tools = kwargs.get("tools")
        if tools is not None:
            if isinstance(tools, (str, bytes)) or not isinstance(tools, Sequence):
                raise ValueError("tools must be a list of built-in tool names")
            for item in tools:
                if not isinstance(item, str):
                    raise ValueError("from_dict tools may only name built-in tools")
        return cls(**kwargs)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Agent":
        """Load an Agent from a YAML file; ``instructions_file`` is resolved relative to it."""

        try:
            import yaml
        except ImportError as exc:  # pragma: no cover - pyyaml is a dependency
            raise RuntimeError("PyYAML is required to load YAML agent definitions") from exc
        file = Path(path)
        raw = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, Mapping):
            raise ValueError(f"{file} must contain a mapping")
        data = dict(raw)
        instructions_file = data.pop("instructions_file", None)
        if instructions_file is not None:
            data["instructions"] = (file.parent / str(instructions_file)).read_text(encoding="utf-8")
        return cls.from_dict(data)


__all__ = [
    "Agent",
    "BASIC_TOOLS",
    "BUILTIN_TOOLS",
    "DEFAULT_INSTRUCTIONS",
    "ModelSpec",
    "SandboxSpec",
]
