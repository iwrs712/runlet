#!/usr/bin/env python3
"""Crash recovery: a process dies mid-tool, a new one resumes from the checkpoint.

    python examples/recovery_demo.py

``Crash`` inherits ``BaseException`` on purpose: it stands in for the process
being killed while a tool is running, so no handler in the kernel completes the
turn. A second Runlet instance (simulating the next process) claims the expired
lease, closes the started tool as ``tool_interrupted`` (it is **not re-run** —
at-most-once for side effects) and lets the model continue.
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from runlet import (  # noqa: E402
    FunctionToolProvider,
    Runlet,
    RunletConfig,
    events as ev,
    tool,
)
from runlet.testing import ScriptedModel, wait_for_turn  # noqa: E402


class Crash(BaseException):
    """The process died here."""


deploy_attempts: list[str] = []


@tool(
    name="deploy",
    description="Deploy a release (side effect: runs exactly once).",
    input_schema={
        "type": "object",
        "properties": {"release": {"type": "string"}},
        "required": ["release"],
        "additionalProperties": False,
    },
)
async def deploy(args, context):
    deploy_attempts.append(str(args["release"]))
    if len(deploy_attempts) == 1:
        raise Crash("simulated process death while the deploy was in flight")
    return f"deployed {args['release']}"


async def main() -> None:
    workdir = Path(tempfile.mkdtemp(prefix="runlet-recovery-"))
    db_url = f"sqlite+aiosqlite:///{workdir / 'runlet.db'}"

    def make_kernel(model: ScriptedModel) -> Runlet:
        kernel = Runlet(
            RunletConfig(
                database_url=db_url,
                model=model,
                providers=[FunctionToolProvider([deploy])],
                lease_seconds=0.2,
                recovery_interval=None,
                recover_on_start=False,
            )
        )
        return kernel

    model = ScriptedModel(
        [
            {"tool_calls": [{"id": "call-deploy", "name": "deploy", "arguments": {"release": "v2"}}]},
            {
                "content": (
                    "The deploy was interrupted by a restart and was not retried. "
                    "A leftover tool error marks the unknown outcome."
                )
            },
        ]
    )

    # Process A: admits the turn, starts the tool, and dies.
    first = make_kernel(model)
    await first.setup()
    conversation = await first.create_conversation(title="recovery demo")
    conversation_id = conversation["id"]
    submitted = await first.submit_turn(conversation_id, "Deploy v2.")
    task = first.active_tasks()[0]
    try:
        await task  # the task raises Crash out of the runner, like a killed process
    except Crash:
        pass

    conversation = await first.get_conversation(conversation_id)
    checkpoint = await first.store.load_checkpoint(conversation_id, submitted["turn_id"])
    print(f"after crash : state={conversation['state']} checkpoint={checkpoint.phase if checkpoint else None}")
    print(f"deploy ran  : {len(deploy_attempts)} time(s) before the crash")
    await first.close()

    # Process B: starts up, claims the expired lease and resumes the turn.
    second = make_kernel(model)
    await second.start()
    try:
        claimed = await second.recover_stale(now=time.time() + 10)
        print(f"recovered   : {claimed} turn(s)")
        events = await wait_for_turn(second, conversation_id)
        ended = [e for e in events if e["kind"] == ev.TURN_ENDED][-1]
        tools = [(e["data"]["call_id"], e["data"]["status"]) for e in events if e["kind"] == ev.TOOL]
        print(f"tool events : {tools}")
        interrupted = [e for e in events if e["kind"] == ev.TOOL and e["data"]["status"] == "error"][-1]
        print(f"close reason: {interrupted['data']['output']['error_type']}")
        print(f"deploy ran  : {len(deploy_attempts)} time(s) total (never re-run)")
        print(f"turn ended  : {ended['data']['outcome']}")
        print(f"answer      : {[e for e in events if e['kind'] == ev.MESSAGE][-1]['data']['text']}")
    finally:
        await second.close()


if __name__ == "__main__":
    asyncio.run(main())
