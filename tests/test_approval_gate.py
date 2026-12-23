from __future__ import annotations

from runlet import (
    FunctionToolProvider,
    Runlet,
    RunletConfig,
    events as ev,
    tool,
)
from runlet.testing import ScriptedModel, events_of_kind, wait_for_state, wait_for_turn


async def test_tool_with_requires_confirmation_parks_then_runs_after_approval(db_url):
    calls: list[dict] = []

    @tool(
        name="delete_data",
        description="Delete data",
        input_schema={
            "type": "object",
            "properties": {"target": {"type": "string"}},
            "required": ["target"],
            "additionalProperties": False,
        },
        requires_confirmation=True,
        confirmation_note="Delete production data?",
    )
    async def delete_data(args, context):
        calls.append(dict(args))
        return f"deleted {args['target']}"

    model = ScriptedModel(
        [
            {"tool_calls": [{"id": "call-del", "name": "delete_data", "arguments": {"target": "prod"}}]},
            {"content": "Deleted after approval."},
        ]
    )
    kernel = Runlet(
        RunletConfig(
            database_url=db_url,
            model=model,
            providers=[FunctionToolProvider([delete_data])],
            allow_ask_user=False,
            recovery_interval=None,
        )
    )
    await kernel.setup()
    conversation_id = (await kernel.create_conversation())["id"]
    await kernel.submit_turn(conversation_id, "delete prod data")
    await wait_for_state(kernel, conversation_id, ev.AWAITING_INPUT)

    assert calls == []
    events = await kernel.get_events(conversation_id)
    question = events_of_kind(events, ev.QUESTION)[-1]["data"]
    assert question["kind"] == "approval"
    assert question["call_id"] == "call-del"
    assert question["tool_name"] == "delete_data"
    assert question["arguments"] == {"target": "prod"}
    assert question["note"] == "Delete production data?"
    assert question["approve_label"] == "Approve"
    assert question["reject_label"] == "Reject"
    assert events_of_kind(events, ev.TOOL) == []

    await kernel.submit_turn(conversation_id, "Approve", input={"answers": {"approved": True}})
    events = await wait_for_turn(kernel, conversation_id)
    ended = events_of_kind(events, ev.TURN_ENDED)[-1]
    assert ended["data"]["outcome"] == ev.COMPLETED
    assert calls == [{"target": "prod"}]
    tool_events = events_of_kind(events, ev.TOOL)
    assert [item["data"]["status"] for item in tool_events] == ["running", "ok"]
    output = tool_events[-1]["data"]["output"]["content"][0]["text"]
    assert "deleted prod" in output
    assert "Deleted after approval." in [m["data"].get("text") for m in events_of_kind(events, ev.MESSAGE)]
    await kernel.close()


async def test_rejected_confirmation_returns_tool_error_and_never_runs_tool(db_url):
    calls: list[dict] = []

    @tool(
        name="delete_data",
        description="Delete data",
        input_schema={
            "type": "object",
            "properties": {"target": {"type": "string"}},
            "required": ["target"],
            "additionalProperties": False,
        },
        requires_confirmation=True,
    )
    async def delete_data(args, context):
        calls.append(dict(args))
        return "should not run"

    model = ScriptedModel(
        [
            {"tool_calls": [{"id": "call-del", "name": "delete_data", "arguments": {"target": "prod"}}]},
            {"content": "Understood, I did not delete anything."},
        ]
    )
    kernel = Runlet(
        RunletConfig(
            database_url=db_url,
            model=model,
            providers=[FunctionToolProvider([delete_data])],
            allow_ask_user=False,
            recovery_interval=None,
        )
    )
    await kernel.setup()
    conversation_id = (await kernel.create_conversation())["id"]
    await kernel.submit_turn(conversation_id, "delete prod data")
    await wait_for_state(kernel, conversation_id, ev.AWAITING_INPUT)

    # Legacy plain-text rejection is accepted too.
    await kernel.submit_turn(conversation_id, "no")
    events = await wait_for_turn(kernel, conversation_id)
    assert events_of_kind(events, ev.TURN_ENDED)[-1]["data"]["outcome"] == ev.COMPLETED
    assert calls == []
    tool_events = events_of_kind(events, ev.TOOL)
    assert [item["data"]["status"] for item in tool_events] == ["rejected"]
    assert tool_events[0]["data"]["output"]["reason"] == "approval_denied"
    tool_message = [m for m in model.calls[1]["messages"] if m.get("role") == "tool"][-1]
    payload = __import__("json").loads(tool_message["content"])
    assert payload["is_error"] is True
    assert payload["error_type"] == "approval_denied"
    assert "rejected" in payload["content"]
    await kernel.close()


async def test_confirmation_tool_is_not_run_in_concurrent_read_batch(db_url):
    calls: list[str] = []

    @tool(
        name="peek",
        description="Read with confirmation",
        input_schema={"type": "object", "properties": {}, "additionalProperties": False},
        read_only=True,
        requires_confirmation=True,
    )
    async def peek(args, context):
        calls.append("peek")
        return "peeked"

    @tool(
        name="stat",
        description="Plain read",
        input_schema={"type": "object", "properties": {}, "additionalProperties": False},
        read_only=True,
    )
    async def stat(args, context):
        calls.append("stat")
        return "stat-ok"

    model = ScriptedModel(
        [
            {
                "tool_calls": [
                    {"id": "call-peek", "name": "peek", "arguments": {}},
                    {"id": "call-stat", "name": "stat", "arguments": {}},
                ]
            },
            {"content": "both done"},
        ]
    )
    kernel = Runlet(
        RunletConfig(
            database_url=db_url,
            model=model,
            providers=[FunctionToolProvider([peek, stat])],
            allow_ask_user=False,
            recovery_interval=None,
        )
    )
    await kernel.setup()
    conversation_id = (await kernel.create_conversation())["id"]
    await kernel.submit_turn(conversation_id, "read both")
    await wait_for_state(kernel, conversation_id, ev.AWAITING_INPUT)
    assert calls == []
    await kernel.submit_turn(conversation_id, "yes")
    events = await wait_for_turn(kernel, conversation_id)
    assert events_of_kind(events, ev.TURN_ENDED)[-1]["data"]["outcome"] == ev.COMPLETED
    assert calls == ["peek", "stat"]
    await kernel.close()
