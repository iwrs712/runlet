#!/usr/bin/env python3
"""Human-in-the-loop demo: structured ask_user and the approval gate.

    python examples/hitl_demo.py

Runs offline with ScriptedModel. Part 1 parks a turn on a structured form
(questions with options + typed fields) and resumes with a structured answer
map. Part 2 parks a tool call that has ``requires_confirmation=True`` on an
approval card; approving runs the tool, rejecting would return a tool error
without running it.
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from runlet import (  # noqa: E402
    FunctionToolProvider,
    Runlet,
    RunletConfig,
    events as ev,
    tool,
)
from runlet.testing import ScriptedModel, events_of_kind, wait_for_state, wait_for_turn  # noqa: E402

deleted: list[str] = []


@tool(
    name="delete_data",
    description="Delete data for a target environment.",
    input_schema={
        "type": "object",
        "properties": {"target": {"type": "string"}},
        "required": ["target"],
        "additionalProperties": False,
    },
    requires_confirmation=True,
    confirmation_note="This permanently deletes production data. Approve?",
)
async def delete_data(args, context):
    deleted.append(str(args["target"]))
    return f"deleted {args['target']}"


async def main() -> int:
    workdir = Path(tempfile.mkdtemp(prefix="runlet-hitl-"))
    model = ScriptedModel(
        [
            {
                "tool_calls": [
                    {
                        "id": "ask-form",
                        "name": "ask_user",
                        "arguments": {
                            "questions": [
                                {
                                    "question": "Which databases should be provisioned?",
                                    "key": "databases",
                                    "header": "Databases",
                                    "options": [
                                        "Postgres",
                                        {"label": "Redis", "description": "Cache and queue"},
                                    ],
                                    "multi_select": True,
                                }
                            ],
                            "fields": [
                                {"name": "retries", "type": "int", "description": "Retry count", "default": 3},
                                {"name": "dry_run", "type": "bool", "description": "Dry run?"},
                            ],
                        },
                    }
                ]
            },
            {"content": "Configuration received."},
            {"tool_calls": [{"id": "call-del", "name": "delete_data", "arguments": {"target": "prod"}}]},
            {"content": "Deletion approved and executed."},
        ]
    )
    kernel = Runlet(
        RunletConfig(
            database_url=f"sqlite+aiosqlite:///{workdir / 'hitl.db'}",
            model=model,
            providers=[FunctionToolProvider([delete_data])],
            recovery_interval=None,
        )
    )
    await kernel.start()
    try:
        # Part 1: structured ask_user
        first = (await kernel.create_conversation(title="structured form"))["id"]
        await kernel.submit_turn(first, "Set up databases.")
        await wait_for_state(kernel, first, ev.AWAITING_INPUT)
        question = events_of_kind(await kernel.get_events(first), ev.QUESTION)[-1]["data"]
        print("form questions:", [q["question"] for q in question["questions"]])
        print("form fields   :", [(f["name"], f["type"]) for f in question["fields"]])
        await kernel.submit_turn(
            first,
            "",
            input={
                "answers": {
                    "databases": ["Postgres", "Redis"],
                    "retries": "5",
                    "dry_run": "yes",
                }
            },
        )
        events = await wait_for_turn(kernel, first)
        print("structured turn:", events_of_kind(events, ev.TURN_ENDED)[-1]["data"]["outcome"])
        tool_result = [m for m in model.calls[1]["messages"] if m.get("role") == "tool"][-1]
        print("resumed tool result:", json.loads(tool_result["content"])["content"].replace("\n", " "))

        # Part 2: requires_confirmation approval gate
        second = (await kernel.create_conversation(title="approval gate"))["id"]
        await kernel.submit_turn(second, "Delete prod data.")
        await wait_for_state(kernel, second, ev.AWAITING_INPUT)
        approval = events_of_kind(await kernel.get_events(second), ev.QUESTION)[-1]["data"]
        print("approval request:", approval["tool_name"], approval["arguments"], "|", approval["note"])
        print("deleted before approval:", deleted)
        await kernel.submit_turn(second, "Approve", input={"answers": {"approved": True}})
        events = await wait_for_turn(kernel, second)
        print("approval turn:", events_of_kind(events, ev.TURN_ENDED)[-1]["data"]["outcome"], "deleted:", deleted)
        return 0
    finally:
        await kernel.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
