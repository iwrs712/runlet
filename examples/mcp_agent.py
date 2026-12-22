#!/usr/bin/env python3
"""MCP client example: expose MCP server tools to a Runlet agent.

    python examples/mcp_agent.py https://your-mcp-server/mcp "Use the docs tool to ..."

The MCP tool list is discovered lazily from each server and merged into the
model's tool catalog as ``mcp__<server>_<tool>``. You can also declare MCP
servers declaratively in an Agent YAML file (``mcp_servers``) or wire them
directly::

    kernel = Runlet(RunletConfig(
        model=OpenAIChatClient(),
        providers=[MCPToolProvider(servers=[
            MCPServerConfig(name="docs", url="https://your-mcp-server/mcp"),
            MCPServerConfig(name="filesystem", transport="stdio",
                            command="npx", args=["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]),
        ])],
    ))
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from runlet import (  # noqa: E402
    MCPServerConfig,
    MCPToolProvider,
    OpenAIChatClient,
    Runlet,
    RunletConfig,
)


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("url", nargs="?", default="http://localhost:49984/mcp", help="Streamable HTTP MCP endpoint")
    parser.add_argument("task", nargs="?", default="List the tools you have, then answer using one of them.")
    parser.add_argument("--server-name", default="mcp")
    parser.add_argument("--db", default="./mcp_agent.db")
    args = parser.parse_args()

    kernel = Runlet(
        RunletConfig(
            database_url=f"sqlite+aiosqlite:///{args.db}",
            model=OpenAIChatClient(),
            system_prompt=(
                "You are a helpful agent. MCP tools are exposed as mcp__<server>_<tool>; "
                "use them when they help and answer the user directly when done."
            ),
            providers=[
                MCPToolProvider(
                    servers=[MCPServerConfig(name=args.server_name, url=args.url)],
                )
            ],
            recovery_interval=None,
        )
    )
    await kernel.start()
    try:
        conversation = await kernel.create_conversation(title=args.task[:60])
        conversation_id = conversation["id"]
        await kernel.submit_turn(conversation_id, args.task)
        async for frame in kernel.stream(conversation_id, after=0):
            for line in frame.splitlines():
                if not line.startswith("data: "):
                    continue
                payload = json.loads(line[len("data: ") :])
                kind = payload["kind"]
                data = payload.get("data") or {}
                if kind == "delta.text":
                    print(data.get("text", ""), end="", flush=True)
                elif kind == "message" and data.get("text"):
                    print(f"\n[assistant] {data['text']}")
                elif kind == "tool" and data.get("status") == "running":
                    print(f"[tool] {data.get('name')}")
                elif kind == "question":
                    print(f"\n[question] {json.dumps(data, ensure_ascii=False)}")
                elif kind == "turn.ended":
                    print(f"\n[turn.ended] outcome={data.get('outcome')} reason={data.get('reason')}")
                    return 0
    finally:
        await kernel.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
