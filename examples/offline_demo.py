#!/usr/bin/env python3
"""End-to-end offline demo: the real kernel, loop, local sandbox and SSE stream,
with a scripted model instead of a network call.

    python examples/offline_demo.py

It writes a file, runs it with bash, verifies the output and ends the turn.
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from runlet import Runlet, RunletConfig, LocalSandboxProvider  # noqa: E402
from runlet.testing import ScriptedModel, wait_for_turn  # noqa: E402

SYSTEM_PROMPT = "You are a concise coding agent. Use the sandbox tools to make and verify changes."


async def main() -> None:
    workdir = Path(tempfile.mkdtemp(prefix="runlet-demo-"))
    model = ScriptedModel(
        [
            {
                "reasoning": "I'll write a small script first.",
                "tool_calls": [
                    {
                        "id": "call-write",
                        "name": "write",
                        "arguments": {
                            "path": "hello.py",
                            "content": "print('hello from runlet')\n",
                        },
                    }
                ],
            },
            {
                "tool_calls": [
                    {
                        "id": "call-run",
                        "name": "bash",
                        "arguments": {
                            "command": "python3 hello.py",
                            "description": "Run the script and print its output",
                        },
                    }
                ]
            },
            {
                "content": "Created hello.py and ran it: it printed `hello from runlet`.",
                "usage": {"input_tokens": 42, "output_tokens": 16},
            },
        ]
    )
    sandbox = LocalSandboxProvider(root_dir=workdir / "sandboxes")
    kernel = Runlet(
        RunletConfig(
            database_url=f"sqlite+aiosqlite:///{workdir / 'kernel.db'}",
            model=model,
            system_prompt=SYSTEM_PROMPT,
            sandbox=sandbox,
            recovery_interval=None,
        )
    )
    await kernel.start()
    try:
        conversation = await kernel.create_conversation(title="offline demo")
        conversation_id = conversation["id"]
        submitted = await kernel.submit_turn(conversation_id, "Write hello.py and run it.")
        print(f"conversation={conversation_id} turn={submitted['turn_id']}")
        async for frame in kernel.stream(conversation_id, after=0, keepalive=0.1):
            for line in frame.splitlines():
                if not line.startswith("data: "):
                    continue
                payload = json.loads(line[len("data: ") :])
                kind = payload["kind"]
                data = payload.get("data") or {}
                if kind == "delta.text":
                    print(data.get("text", ""), end="", flush=True)
                elif kind == "message":
                    print(f"\nmessage(final={data.get('final')}): {data.get('text')}")
                elif kind == "tool":
                    print(f"tool {data.get('name')} [{data.get('status')}]")
                elif kind == "turn.ended":
                    print(f"turn.ended: {data.get('outcome')} ({json.dumps(data.get('timings'))})")
                if kind == "turn.ended":
                    break
            else:
                continue
            break
        await wait_for_turn(kernel, conversation_id)
        final = await kernel.get_conversation(conversation_id)
        sandbox_id = final["metadata"]["sandbox_id"]
        local_sandbox = await sandbox.connect(sandbox_id)
        print(f"workspace file: {Path(local_sandbox.root) / 'hello.py'}")
        print(f"file content  : {(await local_sandbox.read('/workspace/hello.py')).decode().strip()}")
    finally:
        await kernel.close()


if __name__ == "__main__":
    asyncio.run(main())
