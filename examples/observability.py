#!/usr/bin/env python3
"""Observability hooks: OpenTelemetry + Langfuse + a custom hook together.

    python examples/observability.py

Runs offline. Without OTEL_EXPORTER_OTLP_ENDPOINT or LANGFUSE_* keys the two
tracing hooks disable themselves and the custom settlement hook still runs.
Set the env vars to export real traces/metrics/generations:

    export OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318
    export LANGFUSE_PUBLIC_KEY=... LANGFUSE_SECRET_KEY=...
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from runlet import (  # noqa: E402
    Agent,
    Hooks,
    SandboxSpec,
    combine_hooks,
    create_langfuse_hooks,
    create_otel_hooks,
)
from runlet.testing import ScriptedModel, wait_for_turn  # noqa: E402


async def settled(**kwargs) -> None:
    print(
        "on_turn_end:",
        kwargs["outcome"],
        f"duration_ms={kwargs['timings'].get('duration_ms')}",
        f"model_calls={kwargs['timings'].get('model_calls')}",
    )


async def main() -> int:
    hooks = combine_hooks(
        create_otel_hooks(service_name="runlet-example"),
        create_langfuse_hooks(environment="local"),
        Hooks(on_turn_end=settled),
    )
    workdir = Path(tempfile.mkdtemp(prefix="runlet-observability-"))
    model = ScriptedModel([{"content": "hello from an observed turn"}])
    agent = Agent(
        name="observed-agent",
        model=model,
        sandbox=SandboxSpec(type="local", root_dir=str(workdir / "sandboxes")),
        tools=["sandbox", "todo", "ask_user"],
        database_url=f"sqlite+aiosqlite:///{workdir / 'agent.db'}",
        hooks=hooks,
        recovery_interval=None,
    )
    kernel = agent.build()
    await kernel.start()
    try:
        conversation_id = (await kernel.create_conversation(title="observability"))["id"]
        await kernel.submit_turn(conversation_id, "say hello")
        events = await wait_for_turn(kernel, conversation_id)
        print("answer:", [e for e in events if e["kind"] == "message"][-1]["data"]["text"])
        return 0
    finally:
        await kernel.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
