from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from typing import Any

import httpx
import pytest

from runlet import MCPError, MCPServerConfig, MCPToolCatalog, MCPToolProvider, TurnCancelled
from runlet.adapters.mcp import MCPServerStatus, _await_bounded, create_mcp_tool_name
from runlet.core.tools import ToolContext


def context() -> ToolContext:
    return ToolContext(conversation_id="conv-1", turn_id="t1", working_dir="/workspace")


class FakeMCP:
    """An MCP server over ``httpx.MockTransport`` so the real SDK transport runs."""

    def __init__(
        self,
        pages: dict[str, list[list[dict[str, Any]]]] | None = None,
        *,
        unreachable: set[str] | None = None,
    ) -> None:
        self.pages = pages or {}
        self.unreachable = unreachable or set()
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.transport = httpx.MockTransport(self._handle)

    @staticmethod
    def _key(request: httpx.Request) -> str:
        return request.url.path.strip("/")

    def _handle(self, request: httpx.Request) -> httpx.Response:
        key = self._key(request)
        if key in self.unreachable:
            raise httpx.ConnectError("refused", request=request)
        if request.method == "DELETE":
            return httpx.Response(204)
        payload = json.loads(request.content)
        if "id" not in payload:
            return httpx.Response(202)
        self.requests.append((key, dict(payload)))
        method = payload["method"]
        if method == "initialize":
            return self._reply(
                payload,
                {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": key, "version": "1"},
                },
                session=f"session-{key}",
            )
        if method == "tools/list":
            cursor = (payload.get("params") or {}).get("cursor")
            page_index = int(cursor) if cursor else 0
            pages = self.pages.get(key, [[]])
            result: dict[str, Any] = {"tools": pages[page_index]}
            if page_index + 1 < len(pages):
                result["nextCursor"] = str(page_index + 1)
            return self._reply(payload, result)
        if method == "tools/call":
            params = payload["params"]
            name = params["name"]
            if name == "fail":
                return self._reply(
                    payload,
                    {"content": [{"type": "text", "text": "boom"}], "isError": True},
                )
            return self._reply(
                payload,
                {
                    "content": [{"type": "text", "text": f"called {name}: {json.dumps(params.get('arguments') or {})}"}],
                    "isError": False,
                    "structuredContent": {"name": name},
                    "_meta": {"trace": "ok"},
                },
            )
        raise AssertionError(f"unexpected MCP method {method}")

    @staticmethod
    def _reply(
        payload: Mapping[str, Any],
        result: Mapping[str, Any],
        *,
        session: str | None = None,
    ) -> httpx.Response:
        message = {"jsonrpc": "2.0", "id": payload["id"], "result": result}
        headers = {"Mcp-Session-Id": session} if session else {}
        return httpx.Response(200, json=message, headers=headers)


def provider_for(fake: FakeMCP, *servers: MCPServerConfig, catalog: MCPToolCatalog | None = None) -> MCPToolProvider:
    return MCPToolProvider(servers=list(servers), transport=fake.transport, catalog=catalog)


async def test_mcp_loads_paginated_tools_preserves_schema_and_calls_tool():
    schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "scope": {"oneOf": [{"const": "repo"}, {"const": "web"}]},
        },
        "required": ["query"],
        "additionalProperties": False,
    }
    fake = FakeMCP(
        {
            "search": [
                [{"name": "search", "description": "Search things", "inputSchema": schema}],
                [{"name": "fetch-page", "inputSchema": {"type": "object", "properties": {}}}, {"name": "fail", "inputSchema": {"type": "object", "properties": {}}}],
            ]
        }
    )
    provider = provider_for(
        fake,
        MCPServerConfig(
            name="Search API",
            url="https://mcp.test/search",
            headers={"Authorization": "Bearer secret"},
        ),
    )
    context_obj = context()
    definitions = await provider.definitions(context_obj)
    assert [item.name for item in definitions] == [
        "mcp__search_api_fail",
        "mcp__search_api_fetch_page",
        "mcp__search_api_search",
    ]
    by_name = {item.name: item for item in definitions}
    assert by_name["mcp__search_api_search"].input_schema == schema
    assert by_name["mcp__search_api_search"].provider == "mcp"
    assert by_name["mcp__search_api_search"].strict is False

    # Tools listed across pages; headers never appear in the tool catalog.
    methods = [payload["method"] for _key, payload in fake.requests]
    assert methods == ["initialize", "tools/list", "tools/list"]
    assert "Bearer secret" not in json.dumps([item.as_openai() for item in definitions])

    result = await provider.execute("mcp__search_api_search", {"query": "runlet"}, context_obj)
    assert not result.is_error
    assert "called search" in result.content
    assert "runlet" in result.content
    assert result.details["server_name"] == "Search API"
    assert result.details["tool_name"] == "search"
    assert result.details["structured_content"] == {"name": "search"}
    assert result.details["_meta"] == {"trace": "ok"}

    failed = await provider.execute("mcp__search_api_fail", {}, context_obj)
    assert failed.is_error is True
    assert failed.error_type == "mcp_tool_error"
    assert "boom" in failed.content
    await provider.close()


async def test_mcp_failing_server_is_isolated_and_diagnostics_report_it():
    fake = FakeMCP(
        {"good": [[{"name": "ping", "description": "Ping", "inputSchema": {"type": "object"}}]]},
        unreachable={"bad"},
    )
    provider = provider_for(
        fake,
        MCPServerConfig(name="good", url="https://mcp.test/good"),
        MCPServerConfig(name="bad", url="https://mcp.test/bad"),
    )
    definitions = await provider.definitions(context())
    assert [item.name for item in definitions] == ["mcp__good_ping"]
    diagnostics = await provider.diagnostics(context())
    servers = {item["name"]: item for item in diagnostics["servers"]}
    assert servers["good"]["state"] == "ready"
    assert servers["bad"]["state"] == "error"
    assert diagnostics["tool_count"] == 1


async def test_mcp_catalog_reuses_successful_listing_across_providers():
    fake = FakeMCP({"srv": [[{"name": "ping", "description": "Ping", "inputSchema": {"type": "object"}}]]})
    catalog = MCPToolCatalog(ttl_seconds=60)
    first = provider_for(fake, MCPServerConfig(name="srv", url="https://mcp.test/srv"), catalog=catalog)
    await first.definitions(context())
    count_after_first = len(fake.requests)
    second = provider_for(fake, MCPServerConfig(name="srv", url="https://mcp.test/srv"), catalog=catalog)
    definitions = await second.definitions(context())
    assert [item.name for item in definitions] == ["mcp__srv_ping"]
    assert len(fake.requests) == count_after_first


def test_mcp_tool_name_sanitization_and_config_validation():
    assert create_mcp_tool_name("Search API", "fetch-page") == "mcp__search_api_fetch_page"
    assert create_mcp_tool_name("github", "github_search") == "mcp__github_search"
    assert create_mcp_tool_name("My Server!!", "tool name") == "mcp__my_server_tool_name"

    with pytest.raises(ValueError):
        MCPServerConfig(name="")
    with pytest.raises(ValueError):
        MCPServerConfig(name="x", transport="streamable-http", url="")
    with pytest.raises(ValueError):
        MCPServerConfig(name="x", transport="stdio", command="")
    with pytest.raises(ValueError):
        MCPServerConfig(name="x", url="https://mcp.test/x", transport="websocket")
    config = MCPServerConfig(name="fs", transport="stdio", command="npx", args=["-y", "server"])
    assert config.args == ("-y", "server")


async def test_mcp_bounded_operations_time_out_and_cancel():
    async def slow() -> None:
        await asyncio.sleep(1)

    with pytest.raises(MCPError, match="timed out"):
        await _await_bounded(slow(), timeout=0.01)

    cancellation = asyncio.Event()
    task = asyncio.create_task(_await_bounded(slow(), timeout=5, cancel_event=cancellation))
    await asyncio.sleep(0)
    cancellation.set()
    with pytest.raises(TurnCancelled):
        await task


def test_status_dataclass_shape():
    status = MCPServerStatus(name="srv", state="ready", tool_count=2)
    assert status.state == "ready" and status.tool_count == 2
