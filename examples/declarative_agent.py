#!/usr/bin/env python3
"""Declarative agent creation: describe an agent, build a Runlet, run a turn.

    python examples/declarative_agent.py              # offline ScriptedModel + local sandbox
    python examples/declarative_agent.py --yaml examples/agent.yaml "your task"

The offline mode shows the configuration surface (instructions, model, sandbox,
built-in tools sandbox/todo/ask_user, database) without needing credentials.
The YAML mode loads the real config in ``agent.yaml``; set the model/E2B env
vars it names before running it.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from runlet import BASIC_TOOLS, Agent, SandboxSpec  # noqa: E402
from runlet.testing import ScriptedModel, wait_for_turn  # noqa: E402


def offline_agent(workdir: Path) -> Agent:
    model = ScriptedModel(
        [
            {
                "tool_calls": [
                    {"id": "c1", "name": "todo", "arguments": {"op": "init", "items": ["Write greeter.py", "Run it"]}}
                ]
            },
            {
                "tool_calls": [
                    {
                        "id": "c2",
                        "name": "write",
                        "arguments": {"path": "greeter.py", "content": "print('hello from declarative agent')\n"},
                    }
                ]
            },
            {
                "tool_calls": [
                    {"id": "c3", "name": "bash", "arguments": {"command": "python3 greeter.py", "description": "Run greeter"}}
                ]
            },
            {"tool_calls": [{"id": "c4", "name": "todo", "arguments": {"op": "done", "task": "Write greeter.py"}}]},
            {"tool_calls": [{"id": "c5", "name": "todo", "arguments": {"op": "done", "task": "Run it"}}]},
            {"content": "Created greeter.py, ran it, and completed the todo list."},
        ]
    )
    return Agent(
        name="offline-declarative-agent",
        instructions="You are a concise coding agent. Use todos for multi-step work.",
        model=model,
        sandbox=SandboxSpec(type="local", root_dir=str(workdir / "sandboxes")),
        tools=list(BASIC_TOOLS),  # ("sandbox", "todo", "ask_user") — opt-in; default Agent has no tools
        database_url=f"sqlite+aiosqlite:///{workdir / 'agent.db'}",
        recovery_interval=None,
    )


async def run_offline() -> int:
    workdir = Path(tempfile.mkdtemp(prefix="runlet-declarative-"))
    agent = offline_agent(workdir)
    kernel = agent.build()
    await kernel.start()
    try:
        conversation = await kernel.create_conversation(title="declarative offline")
        conversation_id = conversation["id"]
        await kernel.submit_turn(conversation_id, "Write and run a greeter.")
        events = await wait_for_turn(kernel, conversation_id)
        for event in events:
            kind = event["kind"]
            data = event["data"]
            if kind == "tool" and data.get("status") in {"ok", "error"}:
                print(f"tool {data['name']} [{data['status']}]")
            elif kind == "message" and data.get("final"):
                print("answer:", data.get("text"))
            elif kind == "turn.ended":
                print("turn.ended:", data["outcome"], json.dumps(data.get("timings")))
        stored = await kernel.get_conversation(conversation_id)
        print("todo metadata:", [task["status"] for task in stored["metadata"]["todo"]["tasks"]])
        sandbox = await kernel.config.sandbox.connect(stored["metadata"]["sandbox_id"])
        print("file:", (await sandbox.read("/workspace/greeter.py")).decode().strip())
        return 0
    finally:
        await kernel.close()


async def run_yaml(path: str, task: str) -> int:
    kernel = Agent.from_yaml(path).build()
    await kernel.start()
    try:
        conversation = await kernel.create_conversation(title=task[:60])
        conversation_id = conversation["id"]
        submitted = await kernel.submit_turn(conversation_id, task)
        print(f"conversation={conversation_id} turn={submitted['turn_id']}")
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
                elif kind == "turn.ended":
                    print(f"\n[turn.ended] outcome={data.get('outcome')} reason={data.get('reason')}")
                    return 0
        return 0
    finally:
        await kernel.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", nargs="?", default="Create a file that prints hello and run it.")
    parser.add_argument("--yaml", default=None, help="load an Agent definition from a YAML file")
    args = parser.parse_args()
    if args.yaml:
        return asyncio.run(run_yaml(args.yaml, args.task))
    return asyncio.run(run_offline())


if __name__ == "__main__":
    raise SystemExit(main())
