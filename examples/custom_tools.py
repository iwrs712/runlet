#!/usr/bin/env python3
"""Custom tools with pydantic argument schemas and lifecycle hooks.

    python examples/custom_tools.py

A tool's pydantic model becomes the JSON Schema sent to the model; validation
happens before the handler ever runs. The hooks show where an application plugs
in billing (one idempotent fact per model call) and settlement.
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from runlet import (  # noqa: E402
    FunctionToolProvider,
    Hooks,
    Runlet,
    RunletConfig,
    events as ev,
    tool,
)
from runlet.testing import ScriptedModel, wait_for_turn  # noqa: E402


class ExchangeArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    amount: float = Field(gt=0, description="amount in the source currency")
    currency: str = Field(min_length=3, max_length=3, description="three-letter ISO currency code")


RATES = {"CNY": 0.14, "EUR": 1.08, "JPY": 0.0064}


@tool(args_model=ExchangeArguments, read_only=True)
async def exchange_rate(args, context):
    """Convert an amount of a foreign currency into USD."""
    code = args["currency"].upper()
    rate = RATES.get(code)
    if rate is None:
        return {"content": f"unknown currency {code}", "is_error": True, "error_type": "unknown_currency"}
    converted = args["amount"] * rate
    return {
        "content": f"{args['amount']} {code} = {converted:.2f} USD",
        "details": {"rate": rate, "converted": converted},
    }


async def main() -> None:
    workdir = Path(tempfile.mkdtemp(prefix="runlet-tools-"))
    model = ScriptedModel(
        [
            {
                "tool_calls": [
                    {
                        "id": "call-rate",
                        "name": "exchange_rate",
                        "arguments": {"amount": 100, "currency": "CNY"},
                    }
                ]
            },
            {"content": "100 CNY is about 14 USD."},
        ]
    )
    calls: list[dict[str, Any]] = []
    ended: list[dict[str, Any]] = []

    async def charge(**kwargs: Any) -> None:
        # A billing hook deduplicates on f"{turn_id}:{call_id}".
        calls.append(kwargs)

    async def settled(**kwargs: Any) -> None:
        ended.append(kwargs)

    kernel = Runlet(
        RunletConfig(
            database_url=f"sqlite+aiosqlite:///{workdir / 'runlet.db'}",
            model=model,
            system_prompt="You are a helpful assistant.",
            providers=[FunctionToolProvider([exchange_rate])],
            hooks=Hooks(on_model_call=charge, on_turn_end=settled),
            recovery_interval=None,
        )
    )
    await kernel.start()
    try:
        conversation = await kernel.create_conversation(title="custom tools")
        conversation_id = conversation["id"]
        await kernel.submit_turn(conversation_id, "How much is 100 CNY in USD?")
        events = await wait_for_turn(kernel, conversation_id)

        tool_events = [e for e in events if e["kind"] == ev.TOOL and e["data"]["status"] == "ok"]
        print("tool result:", tool_events[-1]["data"]["output"]["content"][0]["text"])
        print("answer     :", [e for e in events if e["kind"] == ev.MESSAGE][-1]["data"]["text"])
        print("model calls:", [(c["call_id"], c["model"], c["usage"]) for c in calls])
        print("turn ended :", [(e["outcome"], e["timings"]["model_calls"]) for e in ended])

        # The schema the model receives has no external $refs and is validated first.
        offered = next(t for t in model.calls[0]["tools"] if t["function"]["name"] == "exchange_rate")
        print("arguments  :", sorted(offered["function"]["parameters"]["properties"]))
    finally:
        await kernel.close()


if __name__ == "__main__":
    asyncio.run(main())
