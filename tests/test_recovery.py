from __future__ import annotations

import asyncio
import time

import pytest

from runlet import Runlet, RunletConfig, events as ev, tool
from runlet.store import RunletStore
from runlet.testing import ScriptedModel, events_of_kind, wait_for_turn


class Crash(BaseException):
    """An abrupt process death: not an Exception, so no handler catches it."""


async def test_crashed_turn_is_recovered_from_checkpoint_without_rerunning_started_tool(
    db_url,
):
    executed: list[int] = []

    @tool(
        name="dangerous",
        description="does work once",
        input_schema={
            "type": "object",
            "properties": {"x": {"type": "integer"}},
            "required": ["x"],
            "additionalProperties": False,
        },
    )
    async def dangerous(args, context):
        executed.append(int(args["x"]))
        raise Crash("process died mid-tool")

    from runlet.tools import FunctionToolProvider

    model = ScriptedModel(
        [
            {"tool_calls": [{"id": "call-d", "name": "dangerous", "arguments": {"x": 7}}]},
            lambda messages, tools: {
                "content": (
                    "Recovered after interruption; saw tool error: "
                    + str(any("tool_interrupted" in str(m.get("content")) for m in messages))
                )
            },
        ]
    )
    kernel = Runlet(
        RunletConfig(database_url=db_url, model=model, lease_seconds=0.05, recovery_interval=None)
    )
    kernel._providers = (FunctionToolProvider([dangerous]),)
    await kernel.setup()
    conversation_id = (await kernel.create_conversation())["id"]

    submitted = await kernel.submit_turn(conversation_id, "run it")
    turn_id = submitted["turn_id"]
    task = kernel._runs[turn_id].task
    with pytest.raises(Crash):
        await task

    # The process "died": the conversation still reads running and holds a checkpoint.
    conversation = await kernel.get_conversation(conversation_id)
    assert conversation["state"] == "running"
    assert conversation["running_turn_id"] == turn_id
    checkpoint = await kernel.store.load_checkpoint(conversation_id, turn_id)
    assert checkpoint is not None
    assert checkpoint.phase == "tools"
    events = await kernel.get_events(conversation_id)
    running_events = [
        item
        for item in events_of_kind(events, ev.TOOL)
        if item["data"]["status"] == ev.TOOL_RUNNING
    ]
    assert [item["data"]["call_id"] for item in running_events] == ["call-d"]

    # Before the lease expires another process cannot claim it.
    assert await kernel.recover_stale(now=time.time()) == 0
    assert await kernel.recover_stale(now=time.time() + 10) == 1
    events = await wait_for_turn(kernel, conversation_id)
    ended = events_of_kind(events, ev.TURN_ENDED)[-1]
    assert ended["data"]["outcome"] == ev.COMPLETED

    # At-most-once for a started tool: the side effect happened once, and the
    # interrupted call was closed as an error instead of re-run.
    assert executed == [7]
    tool_events = events_of_kind(events, ev.TOOL)
    statuses = [item["data"]["status"] for item in tool_events]
    assert statuses == ["running", "error"]
    interrupted = tool_events[-1]["data"]
    assert interrupted["call_id"] == "call-d"
    assert interrupted["output"]["error_type"] == "tool_interrupted"

    final_message = events_of_kind(events, ev.MESSAGE)[-1]["data"]["text"]
    assert "saw tool error: True" in final_message
    assert len(model.calls) == 2
    # The final turn has a single turn.started and a single turn.ended.
    assert len(events_of_kind(events, ev.TURN_STARTED)) == 1
    assert len(events_of_kind(events, ev.TURN_ENDED)) == 1
    await kernel.close()


async def test_crash_during_model_call_reruns_only_the_model_round(db_url):
    calls = {"n": 0}

    async def crash_first(_messages, _tools):
        calls["n"] += 1
        raise Crash("died before the model answered")

    model = ScriptedModel([crash_first, {"content": "answer after recovery"}])
    kernel = Runlet(
        RunletConfig(database_url=db_url, model=model, lease_seconds=0.05, recovery_interval=None)
    )
    await kernel.setup()
    conversation_id = (await kernel.create_conversation())["id"]
    submitted = await kernel.submit_turn(conversation_id, "hello")
    turn_id = submitted["turn_id"]
    task = kernel._runs[turn_id].task
    with pytest.raises(Crash):
        await task

    checkpoint = await kernel.store.load_checkpoint(conversation_id, turn_id)
    assert checkpoint is not None and checkpoint.phase == "before_model"
    assert await kernel.recover_stale(now=time.time() + 10) == 1
    events = await wait_for_turn(kernel, conversation_id)
    ended = events_of_kind(events, ev.TURN_ENDED)[-1]
    assert ended["data"]["outcome"] == ev.COMPLETED
    assert "answer after recovery" in events_of_kind(events, ev.MESSAGE)[-1]["data"]["text"]
    # Only the model round was retried; one assistant message was persisted.
    assert len(events_of_kind(events, ev.MESSAGE)) == 1
    assert len(model.calls) == 2
    await kernel.close()


async def test_recovery_resumes_from_guard_after_tools_finished(db_url, tmp_path):
    from runlet import LocalSandboxProvider

    crash_once = {"raised": False}

    @tool(
        name="finish_after_crash",
        description="tool that succeeds",
        input_schema={"type": "object", "properties": {}, "additionalProperties": False},
    )
    async def succeeds(args, context):
        return "done"

    from runlet.tools import FunctionToolProvider

    # First model call asks for the tool; the tool succeeds; then the second
    # model call crashes *after* the checkpoint exists at "guard".
    async def crash_on_second(_messages, _tools):
        if not crash_once["raised"]:
            crash_once["raised"] = True
            raise Crash("died while waiting for model after tools")
        return {"content": "recovered final"}

    model = ScriptedModel(
        [
            {"tool_calls": [{"id": "call-ok", "name": "finish_after_crash", "arguments": {}}]},
            crash_on_second,
            {"content": "recovered final"},
        ]
    )
    kernel = Runlet(
        RunletConfig(database_url=db_url, model=model, lease_seconds=0.05, recovery_interval=None)
    )
    kernel._providers = (FunctionToolProvider([succeeds]),)
    await kernel.setup()
    conversation_id = (await kernel.create_conversation())["id"]
    submitted = await kernel.submit_turn(conversation_id, "go")
    turn_id = submitted["turn_id"]
    task = kernel._runs[turn_id].task
    with pytest.raises(Crash):
        await task

    # The tool round finished and the checkpoint is at "guard".
    checkpoint = await kernel.store.load_checkpoint(conversation_id, turn_id)
    assert checkpoint is not None and checkpoint.phase == "guard"
    tool_events = events_of_kind(await kernel.get_events(conversation_id), ev.TOOL)
    assert [item["data"]["status"] for item in tool_events] == ["running", "ok"]

    assert await kernel.recover_stale(now=time.time() + 10) == 1
    events = await wait_for_turn(kernel, conversation_id)
    ended = events_of_kind(events, ev.TURN_ENDED)[-1]
    assert ended["data"]["outcome"] == ev.COMPLETED
    # The successful tool was not repeated: still one running/ok pair.
    assert [item["data"]["status"] for item in events_of_kind(events, ev.TOOL)] == [
        "running",
        "ok",
    ]
    # The model was re-asked from the tool result rather than from scratch.
    assert len(model.calls) == 3
    last_messages = model.calls[-1]["messages"]
    assert any(m.get("role") == "tool" and m.get("tool_call_id") == "call-ok" for m in last_messages)
    await kernel.close()
