"""MCP (Model Context Protocol) client adapter.

Speaks Streamable HTTP or stdio through the official ``mcp`` Python SDK
(installed with ``runlet[mcp]``; imported lazily so the base install stays
light). The provider implements the :class:`~runlet.core.tools.ToolProvider`
protocol, so MCP servers are configured like any other tool provider::

    from runlet import MCPServerConfig, MCPToolProvider, Runlet, RunletConfig

    kernel = Runlet(RunletConfig(
        model=...,
        providers=[MCPToolProvider(servers=[
            MCPServerConfig(name="docs", url="http://localhost:49984/mcp"),
            MCPServerConfig(name="fs", transport="stdio", command="npx", args=["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]),
        ])],
    ))

Tools are exposed as ``mcp__<server>_<tool>`` (lower-cased, sanitized); the
server's JSON Schema is preserved as-is (``strict=False``). Listings are cached
per server set (TTL 300s) and a failing server is isolated: its tools are
missing for that turn while the other servers' tools still load.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from typing import Any, TypeVar

import httpx

from ..core.control import TurnCancelled
from ..core.tools import BaseToolProvider, ToolContext, ToolDefinition, ToolResult

logger = logging.getLogger(__name__)

DEFAULT_MCP_TIMEOUT_SECONDS = 30.0
MCP_CATALOG_TTL_SECONDS = 300.0
MAX_MCP_TIMEOUT_SECONDS = 300.0

_T = TypeVar("_T")


class MCPError(RuntimeError):
    """An MCP protocol, transport, or validation failure."""


@dataclass(frozen=True, slots=True)
class MCPServerConfig:
    """One MCP server this process talks to.

    ``transport`` is ``"streamable-http"`` (default; requires ``url``) or
    ``"stdio"`` (requires ``command`` and optional ``args``/``env``). Header and
    env values are opaque here and are never copied into tool definitions,
    status details or error messages.
    """

    name: str
    transport: str = "streamable-http"
    url: str = ""
    headers: Mapping[str, str] = field(default_factory=dict, repr=False)
    command: str = ""
    args: Sequence[str] = ()
    env: Mapping[str, str] = field(default_factory=dict, repr=False)
    enabled: bool = True
    timeout: float = DEFAULT_MCP_TIMEOUT_SECONDS
    metadata: Mapping[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("MCP server name must not be empty")
        if self.timeout <= 0:
            raise ValueError("MCP server timeout must be greater than zero")
        normalized = self.transport.strip().lower().replace("_", "-")
        if normalized in {"http", "streamablehttp"}:
            normalized = "streamable-http"
        object.__setattr__(self, "transport", normalized)
        object.__setattr__(self, "args", tuple(str(item) for item in self.args))
        if normalized == "streamable-http" and not self.url.strip():
            raise ValueError("an MCP streamable-http server needs a url")
        if normalized == "stdio" and not self.command.strip():
            raise ValueError("an MCP stdio server needs a command")
        if normalized not in {"streamable-http", "stdio"}:
            raise ValueError(f"unsupported MCP transport: {self.transport!r}")


@dataclass(frozen=True, slots=True)
class MCPTool:
    server_name: str
    tool_name: str
    exposed_name: str
    description: str
    input_schema: Mapping[str, Any]

    def as_definition(self) -> ToolDefinition:
        # MCP owns input validation; keep its schema byte-for-byte equivalent
        # (apart from a defensive copy) and disable strict expansion.
        schema = copy.deepcopy(dict(self.input_schema))
        if not isinstance(schema, dict):
            schema = {"type": "object", "properties": {}}
        return ToolDefinition(
            name=self.exposed_name,
            description=self.description,
            input_schema=schema,
            provider="mcp",
            read_only=False,
            strict=False,
        )


@dataclass(frozen=True, slots=True)
class MCPServerStatus:
    name: str
    state: str
    error: str | None = None
    tool_count: int = 0


async def _await_bounded(
    awaitable: Awaitable[_T],
    *,
    timeout: float,
    cancel_event: asyncio.Event | None = None,
) -> _T:
    """Await one MCP operation with timeout and cooperative cancellation."""

    if timeout <= 0:
        raise ValueError("timeout must be greater than zero")
    operation = asyncio.ensure_future(awaitable)
    cancellation: asyncio.Task[bool] | None = None
    try:
        if cancel_event is None:
            try:
                return await asyncio.wait_for(operation, timeout=timeout)
            except asyncio.TimeoutError as exc:
                operation.cancel()
                await asyncio.gather(operation, return_exceptions=True)
                raise MCPError(f"MCP request timed out after {timeout:g}s") from exc
        if cancel_event.is_set():
            operation.cancel()
            await asyncio.gather(operation, return_exceptions=True)
            raise TurnCancelled("MCP request cancelled")
        cancellation = asyncio.create_task(cancel_event.wait())
        done, _pending = await asyncio.wait(
            {operation, cancellation}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
        )
        if operation in done:
            return operation.result()
        operation.cancel()
        await asyncio.gather(operation, return_exceptions=True)
        if cancellation in done and cancellation.result():
            raise TurnCancelled("MCP request cancelled")
        raise MCPError(f"MCP request timed out after {timeout:g}s")
    finally:
        if cancellation is not None:
            cancellation.cancel()
            await asyncio.gather(cancellation, return_exceptions=True)


def _sanitize_name(value: str, fallback: str) -> str:
    normalized = re.sub(r"_+", "_", re.sub(r"[^a-z0-9_]+", "_", value.lower())).strip("_")
    return normalized or fallback


def create_mcp_tool_name(server_name: str, tool_name: str) -> str:
    """Stable model-visible name for one MCP tool."""

    server = _sanitize_name(server_name, "server")
    tool = _sanitize_name(tool_name, "tool")
    prefix = f"{server}_"
    if tool.startswith(prefix):
        tool = tool[len(prefix) :] or "tool"
    return f"mcp__{server}_{tool}"


@dataclass(slots=True)
class _CatalogEntry:
    expires_at: float
    tools: tuple[MCPTool, ...]
    statuses: tuple[MCPServerStatus, ...]


class MCPToolCatalog:
    """Process-wide reuse of a successful tool listing for a server set."""

    def __init__(self, *, ttl_seconds: float = MCP_CATALOG_TTL_SECONDS, max_entries: int = 32) -> None:
        self.ttl_seconds = max(0.0, float(ttl_seconds))
        self.max_entries = max(1, int(max_entries))
        self._entries: dict[tuple[Any, ...], _CatalogEntry] = {}

    @staticmethod
    def key(servers: Sequence[MCPServerConfig]) -> tuple[Any, ...]:
        return tuple(
            (server.name, server.transport, server.url, server.command, tuple(server.args), server.timeout)
            for server in servers
        )

    def get(self, key: tuple[Any, ...]) -> tuple[tuple[MCPTool, ...], tuple[MCPServerStatus, ...]] | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        if entry.expires_at <= time.monotonic():
            self._entries.pop(key, None)
            return None
        return entry.tools, entry.statuses

    def put(
        self,
        key: tuple[Any, ...],
        tools: Sequence[MCPTool],
        statuses: Sequence[MCPServerStatus],
    ) -> None:
        while len(self._entries) >= self.max_entries:
            self._entries.pop(next(iter(self._entries)))
        self._entries[key] = _CatalogEntry(
            time.monotonic() + self.ttl_seconds, tuple(tools), tuple(statuses)
        )


def _raw_field(raw: Any, name: str, default: Any = None) -> Any:
    if isinstance(raw, Mapping):
        return raw.get(name, default)
    return getattr(raw, name, default)


class MCPToolProvider(BaseToolProvider):
    """Expose MCP server tools to the Runlet agent loop."""

    provider_id = "mcp"

    def __init__(
        self,
        *,
        servers: Sequence[MCPServerConfig] = (),
        client_name: str = "runlet",
        client_version: str = "0.1.0",
        timeout: float = DEFAULT_MCP_TIMEOUT_SECONDS,
        transport: httpx.AsyncBaseTransport | None = None,
        catalog: MCPToolCatalog | None = None,
    ) -> None:
        self.servers = tuple(server for server in servers if server.enabled)
        self.client_name = client_name
        self.client_version = client_version
        self.timeout = min(max(float(timeout), 0.001), MAX_MCP_TIMEOUT_SECONDS)
        #: Test seam for Streamable HTTP (an ``httpx.AsyncBaseTransport``).
        self._transport = transport
        self.catalog = catalog if catalog is not None else MCPToolCatalog()
        self._tools: dict[str, MCPTool] = {}
        self._tools_by_origin: dict[tuple[str, str], MCPTool] = {}
        self._statuses: dict[str, MCPServerStatus] = {
            server.name: MCPServerStatus(server.name, "pending") for server in self.servers
        }
        self._closed = False

    # -- Connection --------------------------------------------------------

    @asynccontextmanager
    async def _connect(self, server: MCPServerConfig) -> AsyncIterator[Any]:
        try:
            from mcp import ClientSession
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise MCPError("the mcp package is not installed; install runlet[mcp]") from exc

        if server.transport == "stdio":
            try:
                from mcp.client.stdio import StdioServerParameters, stdio_client
            except ImportError as exc:  # pragma: no cover - depends on optional extra
                raise MCPError(
                    "this mcp version does not provide stdio_client; upgrade the mcp package"
                ) from exc
            params = StdioServerParameters(
                command=server.command,
                args=list(server.args),
                env=dict(server.env) if server.env else None,
            )
            async with stdio_client(params) as streams:
                read, write = streams[0], streams[1]
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    yield session
            return

        try:
            from mcp.client.streamable_http import streamablehttp_client
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise MCPError(
                "this mcp version does not provide streamablehttp_client; upgrade the mcp package"
            ) from exc
        kwargs: dict[str, Any] = {
            "headers": dict(server.headers or {}),
            "timeout": server.timeout,
            "sse_read_timeout": server.timeout,
        }
        if self._transport is not None:
            transport = self._transport

            def factory(headers: Mapping[str, str] | None = None, timeout: Any = None, auth: Any = None):
                return httpx.AsyncClient(
                    transport=transport,
                    headers=headers,
                    timeout=timeout,
                    auth=auth,
                    follow_redirects=True,
                )

            kwargs["httpx_client_factory"] = factory
        async with streamablehttp_client(server.url, **kwargs) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield session

    # -- Discovery ---------------------------------------------------------

    def _server(self, name: str) -> MCPServerConfig:
        for server in self.servers:
            if server.name == name:
                return server
        raise MCPError(f"Unknown MCP server: {name}")

    def _limit(self, server: MCPServerConfig, timeout: float | None) -> float:
        return min(max(float(timeout or server.timeout or self.timeout), 0.001), MAX_MCP_TIMEOUT_SECONDS)

    async def initialize_server(
        self,
        server_name: str,
        *,
        cancel_event: asyncio.Event | None = None,
        timeout: float | None = None,
    ) -> list[MCPTool]:
        """Initialize one server and load all paginated tools."""

        server = self._server(server_name)
        limit = self._limit(server, timeout)

        async def initialize() -> list[MCPTool]:
            async with self._connect(server) as session:
                raw_tools: list[Any] = []
                cursor: str | None = None
                while True:
                    page = await session.list_tools(cursor)
                    raw_tools.extend(page.tools)
                    next_cursor = getattr(page, "nextCursor", None)
                    if not isinstance(next_cursor, str) or not next_cursor:
                        break
                    if next_cursor == cursor:
                        raise MCPError("tools/list: server returned a repeated cursor")
                    cursor = next_cursor
                return self._register_tools(server, raw_tools)

        try:
            loaded = await _await_bounded(initialize(), timeout=limit, cancel_event=cancel_event)
            self._statuses[server.name] = MCPServerStatus(server.name, "ready", tool_count=len(loaded))
            return loaded
        except TurnCancelled:
            self._statuses[server.name] = MCPServerStatus(server.name, "cancelled")
            raise
        except asyncio.CancelledError:
            self._statuses[server.name] = MCPServerStatus(server.name, "cancelled")
            raise
        except Exception as exc:
            self._statuses[server.name] = MCPServerStatus(server.name, "error", str(exc)[:400])
            raise

    def _register_tools(self, server: MCPServerConfig, raw_tools: Sequence[Any]) -> list[MCPTool]:
        parsed: list[MCPTool] = []
        for raw in raw_tools:
            raw_name = _raw_field(raw, "name")
            if not isinstance(raw_name, str) or not raw_name.strip():
                continue
            schema = _raw_field(raw, "inputSchema")
            if not isinstance(schema, Mapping):
                schema = {"type": "object", "properties": {}}
            tool = MCPTool(
                server_name=server.name,
                tool_name=raw_name,
                exposed_name=create_mcp_tool_name(server.name, raw_name),
                description=str(_raw_field(raw, "description") or f"MCP tool from {server.name}"),
                input_schema=copy.deepcopy(dict(schema)),
            )
            self._tools_by_origin[(server.name, raw_name)] = tool
            parsed.append(tool)

        # Rebuild globally so collision winners do not depend on completion order:
        # the lexicographically first origin keeps a minted name.
        candidates = sorted(
            self._tools_by_origin.values(),
            key=lambda item: (item.exposed_name, item.server_name, item.tool_name),
        )
        self._tools = {}
        for tool in candidates:
            self._tools.setdefault(tool.exposed_name, tool)
        return [tool for tool in parsed if self._tools.get(tool.exposed_name) is tool]

    async def load_all(
        self,
        *,
        cancel_event: asyncio.Event | None = None,
        timeout: float | None = None,
    ) -> tuple[list[MCPTool], tuple[MCPServerStatus, ...]]:
        """Load all enabled servers, isolating failures per server."""

        if self._closed or not self.servers:
            return [], ()
        key = self.catalog.key(self.servers)
        cached = self.catalog.get(key)
        if cached is not None:
            tools, statuses = cached
            self._tools_by_origin = {(tool.server_name, tool.tool_name): tool for tool in tools}
            self._tools = {tool.exposed_name: tool for tool in tools}
            self._statuses = {status.name: status for status in statuses}
            return list(self.tools), statuses

        results = await asyncio.gather(
            *(
                self.initialize_server(server.name, cancel_event=cancel_event, timeout=timeout)
                for server in self.servers
            ),
            return_exceptions=True,
        )
        for server, outcome in zip(self.servers, results):
            if isinstance(outcome, TurnCancelled):
                raise outcome
            if isinstance(outcome, Exception):
                logger.warning("MCP server %s failed to load: %s", server.name, outcome)
        statuses = tuple(self._statuses[name] for name in sorted(self._statuses))
        if statuses and all(status.state == "ready" for status in statuses):
            self.catalog.put(key, self.tools, statuses)
        return list(self.tools), statuses

    @property
    def tools(self) -> tuple[MCPTool, ...]:
        return tuple(self._tools[name] for name in sorted(self._tools))

    def restrict_tools(self, predicate: Any) -> None:
        """Keep only tools allowed by ``predicate(tool)``."""

        self._tools = {name: tool for name, tool in self._tools.items() if predicate(tool)}

    def _resolve_tool(self, name: str) -> MCPTool:
        tool = self._tools.get(name)
        if tool is None:
            raise MCPError(f"Unknown MCP tool: {name}")
        return tool

    # -- ToolProvider ------------------------------------------------------

    async def definitions(self, context: ToolContext) -> Sequence[ToolDefinition]:
        if self._closed:
            return ()
        signal = context.signal if isinstance(context.signal, asyncio.Event) else None
        try:
            await self.load_all(cancel_event=signal)
        except TurnCancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - a broken MCP server must not block the turn
            logger.warning("MCP tool discovery failed: %s", exc)
        return [self._tools[name].as_definition() for name in sorted(self._tools)]

    async def diagnostics(self, context: ToolContext) -> dict[str, Any]:
        del context
        return {
            "servers": [asdict(status) for status in self._statuses.values()],
            "tool_count": len(self._tools),
        }

    async def execute(
        self,
        name: str,
        arguments: Mapping[str, Any],
        context: ToolContext,
    ) -> ToolResult:
        if self._closed:
            return ToolResult("MCP provider is closed", is_error=True, error_type="mcp_error")
        try:
            tool = self._resolve_tool(name)
        except MCPError as exc:
            return ToolResult(str(exc), is_error=True, error_type="unknown_tool")
        server = self._server(tool.server_name)
        limit = self._limit(server, None)
        cancel_event = context.signal if isinstance(context.signal, asyncio.Event) else None

        async def call() -> Any:
            async with self._connect(server) as session:
                return await session.call_tool(tool.tool_name, dict(arguments or {}))

        try:
            result = await _await_bounded(call(), timeout=limit, cancel_event=cancel_event)
        except TurnCancelled:
            raise
        except MCPError as exc:
            error_type = "mcp_timeout" if "timed out" in str(exc) else "mcp_error"
            return ToolResult(str(exc), is_error=True, error_type=error_type)
        except Exception as exc:  # noqa: BLE001 - tool failures are results
            return ToolResult(
                f"MCP tool {name} failed: {type(exc).__name__}: {exc}",
                is_error=True,
                error_type="mcp_error",
            )

        content: list[Any] = []
        for item in getattr(result, "content", None) or []:
            if isinstance(item, Exception):
                continue
            dump = getattr(item, "model_dump", None)
            if callable(dump):
                content.append(dump(mode="json", exclude_none=True))
            elif isinstance(item, Mapping):
                content.append(dict(item))
            else:
                content.append(str(item))
        structured = getattr(result, "structuredContent", None)
        if structured is None:
            structured = getattr(result, "structured_content", None)
        texts = [
            str(part.get("text") or "")
            for part in content
            if isinstance(part, Mapping) and part.get("type") == "text" and part.get("text") is not None
        ]
        text = "\n".join(item for item in texts if item)
        if not text:
            if structured is not None:
                text = json.dumps(structured, ensure_ascii=False, default=str)
            elif content:
                text = json.dumps(content, ensure_ascii=False, default=str)
        is_error = bool(
            getattr(result, "isError", False) or getattr(result, "is_error", False)
        )
        details: dict[str, Any] = {
            "server_name": tool.server_name,
            "tool_name": tool.tool_name,
            "exposed_name": tool.exposed_name,
            "content": content,
        }
        if structured is not None:
            details["structured_content"] = structured
        meta = getattr(result, "meta", None)
        if isinstance(meta, Mapping):
            details["_meta"] = copy.deepcopy(dict(meta))
        return ToolResult(
            content=text,
            details=details,
            is_error=is_error,
            error_type="mcp_tool_error" if is_error else None,
        )

    async def close(self) -> None:
        self._closed = True


__all__ = [
    "DEFAULT_MCP_TIMEOUT_SECONDS",
    "MCPError",
    "MCPServerConfig",
    "MCPServerStatus",
    "MCPTool",
    "MCPToolCatalog",
    "MCPToolProvider",
    "create_mcp_tool_name",
]
