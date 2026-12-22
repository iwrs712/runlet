from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import pytest

from runlet import Runlet, RunletConfig, LocalSandboxProvider, events as ev, tool
from runlet.testing import ScriptedModel, events_of_kind, wait_for_state, wait_for_turn
from runlet.tools import ToolResult


def make_kernel(db_url, model, *, sandbox=None, **kwargs):
    return Runlet(
        RunletConfig(
            database_url=db_url,
            model=model,
            sandbox=sandbox,
            recovery_interval=None,
            **kwargs,
        )
    )


async def test_end_to_end_tool_turn_with_local_sandbox(db_url, tmp_path):
    sandbox_provider = LocalSandboxProvider(root_dir=tmp_path / "work")
    model = ScriptedModel(
        [
            {
                "tool_calls": [
                    {
                        "id": "call-write",
                        "name": "write",
                        "arguments": {"path": "notes/hello.txt", "content": "hello kernel\n"},
                    }
                ]
            },
            {
                "tool_calls": [
                    {
                        "id": "call-bash",
                        "name": "bash",
                        "arguments": {"command": "cat notes/hello.txt && pwd", "description": "read it back"},
                    }
                ]
            },
            {"content": "All done.", "usage": {"input_tokens": 30, "output_tokens": 7}},
        ]
    )
    kernel = make_kernel(db_url, model, sandbox=sandbox_provider)
    await kernel.setup()
    conversation = await kernel.create_conversation(title="test")
    conversation_id = conversation["id"]
    assert conversation["working_dir"] == "/workspace"

    accepted = await kernel.submit_turn(conversation_id, "write and verify a file")
    events = await wait_for_turn(kernel, conversation_id)

    assert [item["kind"] for item in events].count(ev.TURN_STARTED) == 1
    ended = events_of_kind(events, ev.TURN_ENDED)[-1]
    assert ended["data"]["outcome"] == ev.COMPLETED
    assert ended["data"]["timings"]["model_calls"] == 3
    assert ended["data"]["timings"]["tool_calls"] == 2
    assert ended["data"]["usage"]["input_tokens"] == 50

    tool_events = events_of_kind(events, ev.TOOL)
    statuses = [(item["data"]["name"], item["data"]["status"]) for item in tool_events]
    assert statuses == [
        ("write", "running"),
        ("write", "ok"),
        ("bash", "running"),
        ("bash", "ok"),
    ]
    bash_output = tool_events[-1]["data"]["output"]["content"][0]["text"]
    assert "hello kernel" in bash_output
    assert "exit_code: 0" in bash_output

    messages = events_of_kind(events, ev.MESSAGE)
    assert messages[-1]["data"]["final"] is True
    assert messages[-1]["data"]["text"] == "All done."

    # The second model call saw the tool result; tools were offered.
    second_call = model.calls[1]
    tool_messages = [m for m in second_call["messages"] if m.get("role") == "tool"]
    assert tool_messages and "Wrote /workspace/notes/hello.txt" in tool_messages[0]["content"]
    tool_names = {item["function"]["name"] for item in second_call["tools"]}
    assert {"bash", "read", "write", "edit", "glob", "grep", "ask_user"} <= tool_names
    assert second_call["system_prompt"]

    # The sandbox id was stored and the file is really there.
    stored = await kernel.get_conversation(conversation_id)
    sandbox_id = stored["metadata"]["sandbox_id"]
    sandbox = await sandbox_provider.connect(sandbox_id)
    assert (await sandbox.read("/workspace/notes/hello.txt")).decode() == "hello kernel\n"

    # The conversation can be continued: history carries the dialogue.
    model.push({"content": "Follow-up answer."})
    await kernel.submit_turn(conversation_id, "second question")
    await wait_for_turn(kernel, conversation_id)
    third_call = model.calls[3]
    roles = [(m["role"], m["content"]) for m in third_call["messages"]]
    assert ("user", "write and verify a file") in roles
    assert ("assistant", "All done.") in roles
    assert ("user", "second question") in roles
    await kernel.close()


async def test_idempotent_turn_submission(db_url):
    model = ScriptedModel(
        [
            lambda messages, tools: asyncio.sleep(0.05) or {"content": "ok"},
        ]
    )
    kernel = make_kernel(db_url, model)
    await kernel.setup()
    conversation_id = (await kernel.create_conversation())["id"]
    first = await kernel.submit_turn(conversation_id, "hi", turn_id="fixed-turn")
    second = await kernel.submit_turn(conversation_id, "hi", turn_id="fixed-turn")
    assert first["idempotent"] is False
    assert second["idempotent"] is True
    assert second["accepted_sequence"] == first["accepted_sequence"]
    await wait_for_turn(kernel, conversation_id)
    events = await kernel.get_events(conversation_id)
    assert len(events_of_kind(events, ev.TURN_STARTED)) == 1
    assert len(model.calls) == 1
    await kernel.close()


async def test_invalid_arguments_are_retried_but_never_recorded(db_url, tmp_path):
    model = ScriptedModel(
        [
            {"tool_calls": [{"id": "bad-call", "name": "bash", "arguments": {}}]},
            {"tool_calls": [{"id": "good-call", "name": "bash", "arguments": {"command": "echo ok"}}]},
            {"content": "finished"},
        ]
    )
    kernel = make_kernel(
        db_url, model, sandbox=LocalSandboxProvider(root_dir=tmp_path / "work")
    )
    await kernel.setup()
    conversation_id = (await kernel.create_conversation())["id"]
    await kernel.submit_turn(conversation_id, "run echo")
    events = await wait_for_turn(kernel, conversation_id)
    assert events_of_kind(events, ev.TURN_ENDED)[-1]["data"]["outcome"] == ev.COMPLETED

    tool_events = events_of_kind(events, ev.TOOL)
    assert {item["data"]["call_id"] for item in tool_events} == {"good-call"}
    assert [item["data"]["status"] for item in tool_events] == ["running", "ok"]

    # The model saw the validation error on the retry call...
    retry_messages = model.calls[1]["messages"]
    bad_results = [m for m in retry_messages if m.get("tool_call_id") == "bad-call"]
    assert bad_results and "schema_validation_error" in bad_results[0]["content"]
    # ...and the bad call disappeared from the next request and from the final state.
    after_messages = model.calls[2]["messages"]
    assert not any(
        m.get("tool_call_id") == "bad-call"
        or any(call.get("id") == "bad-call" for call in m.get("tool_calls") or [])
        for m in after_messages
    )
    assert any(m.get("role") == "tool" and m.get("tool_call_id") == "good-call" for m in after_messages)
    await kernel.close()


async def test_repeated_identical_failure_reminds_then_fuses(db_url):
    calls = {"count": 0}

    @tool(name="fragile", description="always fails the same way", input_schema={
        "type": "object",
        "properties": {"x": {"type": "integer"}},
        "required": ["x"],
        "additionalProperties": False,
    })
    async def fragile(args, context):
        calls["count"] += 1
        return ToolResult(content="boom", is_error=True, error_type="boom_error")

    # The tool is registered with a provider id "functions"; the scripted
    # model calls it four times with the same arguments.
    def failing_call(_messages, _tools):
        return {"tool_calls": [{"id": "call-1", "name": "fragile", "arguments": {"x": 1}}]}

    model = ScriptedModel([failing_call, failing_call, failing_call, failing_call])
    kernel = make_kernel(db_url, model, providers=[])
    # Replace the provider list with a single FunctionToolProvider.
    from runlet.tools import FunctionToolProvider

    kernel._providers = (FunctionToolProvider([fragile]),)
    await kernel.setup()
    conversation_id = (await kernel.create_conversation())["id"]
    await kernel.submit_turn(conversation_id, "try it")
    events = await wait_for_turn(kernel, conversation_id)

    ended = events_of_kind(events, ev.TURN_ENDED)[-1]
    assert ended["data"]["outcome"] == ev.FAILED
    assert ended["data"]["reason"] == ev.REPEATED_TOOL_FAILURE
    assert ended["data"]["detail"]["failure_count"] == 4
    assert ended["data"]["detail"]["tool_name"] == "fragile"
    assert calls["count"] == 4
    assert len(model.calls) == 4
    # The fourth model call carried the reminder; the third did not.
    assert "failed 3 times" in (model.calls[3]["system_prompt"] or "")
    assert "failed" not in (model.calls[2]["system_prompt"] or "")
    await kernel.close()


async def test_ask_user_suspends_and_answer_resumes(db_url):
    model = ScriptedModel(
        [
            {"tool_calls": [{"id": "ask-1", "name": "ask_user", "arguments": {"question": "Which color?"}}]},
            {"content": "Blue it is."},
        ]
    )
    kernel = make_kernel(db_url, model)
    await kernel.setup()
    conversation_id = (await kernel.create_conversation())["id"]
    first = await kernel.submit_turn(conversation_id, "pick a color")
    await wait_for_state(kernel, conversation_id, ev.AWAITING_INPUT)
    events = await kernel.get_events(conversation_id)
    ended = events_of_kind(events, ev.TURN_ENDED)[-1]
    assert ended["data"]["outcome"] == ev.AWAITING_INPUT
    question = events_of_kind(events, ev.QUESTION)[-1]
    assert question["data"]["kind"] == "ask_user"
    assert question["data"]["questions"][0]["question"] == "Which color?"
    assert question["data"]["call_id"] == "ask-1"
    conversation = await kernel.get_conversation(conversation_id)
    assert conversation["suspended_turn_id"] == first["turn_id"]

    await kernel.submit_turn(conversation_id, "blue")
    events = await wait_for_turn(kernel, conversation_id)
    ended = events_of_kind(events, ev.TURN_ENDED)[-1]
    assert ended["data"]["outcome"] == ev.COMPLETED
    assert events_of_kind(events, ev.MESSAGE)[-1]["data"]["text"] == "Blue it is."
    # The resumed model call sees the answer as the tool result.
    resumed_messages = model.calls[1]["messages"]
    tool_result = [m for m in resumed_messages if m.get("role") == "tool"][-1]
    assert "blue" in tool_result["content"]
    final = await kernel.get_conversation(conversation_id)
    assert final["state"] == ev.COMPLETED
    assert final["suspended_turn_id"] is None
    await kernel.close()


async def test_steer_joins_the_running_turn(db_url):
    entered = asyncio.Event()
    release = asyncio.Event()

    async def first_response(_messages, _tools):
        entered.set()
        await release.wait()
        return {"content": "acknowledged"}

    model = ScriptedModel([first_response, {"content": "final with steer"}])
    kernel = make_kernel(db_url, model)
    await kernel.setup()
    conversation_id = (await kernel.create_conversation())["id"]
    await kernel.submit_turn(conversation_id, "start work")
    await asyncio.wait_for(entered.wait(), timeout=2)
    steered = await kernel.steer(conversation_id, "also mention apples", steer_id="s-1")
    assert steered["steered"] is True
    release.set()
    events = await wait_for_turn(kernel, conversation_id)
    assert events_of_kind(events, ev.TURN_ENDED)[-1]["data"]["outcome"] == ev.COMPLETED
    assert events_of_kind(events, ev.STEER)[-1]["data"]["text"] == "also mention apples"
    # The next model call saw the steering message as a user message.
    second_messages = model.calls[1]["messages"]
    assert any(
        m.get("role") == "user" and "also mention apples" in m.get("content", "")
        for m in second_messages
    )
    assert events_of_kind(events, ev.MESSAGE)[-1]["data"]["text"] == "final with steer"
    await kernel.close()


async def test_cancel_interrupts_a_running_model_call(db_url):
    entered = asyncio.Event()

    async def slow_response(_messages, _tools):
        entered.set()
        await asyncio.sleep(30)
        return {"content": "never"}

    model = ScriptedModel([slow_response])
    kernel = make_kernel(db_url, model)
    await kernel.setup()
    conversation_id = (await kernel.create_conversation())["id"]
    await kernel.submit_turn(conversation_id, "slow")
    await asyncio.wait_for(entered.wait(), timeout=2)
    result = await kernel.cancel(conversation_id)
    assert result["cancelled"] is True
    events = await wait_for_turn(kernel, conversation_id)
    ended = events_of_kind(events, ev.TURN_ENDED)[-1]
    assert ended["data"]["outcome"] == ev.CANCELLED
    assert (await kernel.get_conversation(conversation_id))["state"] == ev.CANCELLED
    await kernel.close()


async def test_finish_check_gate_fails_the_turn_after_two_attempts(db_url, tmp_path):
    model = ScriptedModel(
        [
            {"tool_calls": [{"id": "w1", "name": "write", "arguments": {"path": "a.txt", "content": "x"}}]},
            {"content": "first final"},
            {"content": "second final"},
        ]
    )
    kernel = make_kernel(
        db_url,
        model,
        sandbox=LocalSandboxProvider(root_dir=tmp_path / "work"),
        finish_check_command="echo type error >&2; exit 1",
    )
    await kernel.setup()
    conversation_id = (await kernel.create_conversation())["id"]
    await kernel.submit_turn(conversation_id, "write then finish")
    events = await wait_for_turn(kernel, conversation_id)
    ended = events_of_kind(events, ev.TURN_ENDED)[-1]
    assert ended["data"]["outcome"] == ev.FAILED
    assert ended["data"]["reason"] == ev.TYPE_CHECK_FAILED
    finish_checks = [
        item
        for item in events_of_kind(events, ev.TOOL)
        if str(item["data"].get("call_id", "")).startswith("finish-check-")
    ]
    assert [item["data"]["status"] for item in finish_checks] == [
        "running",
        "ok",
        "running",
        "ok",
    ]
    assert "exit_code: 1" in finish_checks[1]["data"]["output"]["content"][0]["text"]
    assert len(model.calls) == 3
    await kernel.close()


async def test_stream_replays_then_tails_live(db_url):
    model = ScriptedModel([{"content": "streamed answer"}])
    kernel = make_kernel(db_url, model)
    await kernel.setup()
    conversation_id = (await kernel.create_conversation())["id"]
    await kernel.submit_turn(conversation_id, "hi")
    await wait_for_turn(kernel, conversation_id)

    frames: list[str] = []
    generator = kernel.stream(conversation_id, after=0, keepalive=0.05)
    try:
        while True:
            frame = await asyncio.wait_for(generator.__anext__(), timeout=2)
            frames.append(frame)
            if '"kind": "state"' in frame or "event: state" in frame:
                break
    finally:
        await generator.aclose()
    payloads = [
        json.loads(line[len("data: ") :])
        for frame in frames
        for line in frame.splitlines()
        if line.startswith("data: ")
    ]
    kinds = [item["kind"] for item in payloads]
    assert kinds[0] == ev.TURN_STARTED
    assert ev.TURN_ENDED in kinds
    assert ev.MESSAGE in kinds
    state_frame = payloads[-1]
    assert state_frame["kind"] == ev.STATE
    assert state_frame["data"]["state"] == ev.COMPLETED
    # Durable frames carry the SSE id; the state frame does not.
    assert "id: 1\n" in frames[0]
    assert "id:" not in frames[-1]

    # A cursor past the end replays nothing and only yields the state frame.
    tail = kernel.stream(conversation_id, after=state_frame["seq"] or 10**6, keepalive=0.05)
    first = await asyncio.wait_for(tail.__anext__(), timeout=2)
    assert "event: state" in first
    await tail.aclose()
    await kernel.close()


async def test_live_frames_arrive_while_the_turn_runs(db_url):
    entered = asyncio.Event()
    release = asyncio.Event()

    async def slow_response(_messages, _tools):
        entered.set()
        await release.wait()
        return {"content": "live answer", "chunks": ["live ", "answer"]}

    model = ScriptedModel([slow_response])
    kernel = make_kernel(db_url, model)
    await kernel.setup()
    conversation_id = (await kernel.create_conversation())["id"]

    seen: list[dict[str, Any]] = []

    async def consume():
        async for frame in kernel.stream(conversation_id, after=0, keepalive=0.05):
            for line in frame.splitlines():
                if line.startswith("data: "):
                    payload = json.loads(line[len("data: ") :])
                    seen.append(payload)
                    if payload["kind"] == ev.TURN_ENDED:
                        return

    consumer = asyncio.create_task(consume())
    await kernel.submit_turn(conversation_id, "go")
    await asyncio.wait_for(entered.wait(), timeout=2)
    release.set()
    await asyncio.wait_for(consumer, timeout=5)
    kinds = [item["kind"] for item in seen]
    assert ev.DELTA_TEXT in kinds
    assert ev.MESSAGE in kinds
    assert ev.TURN_ENDED in kinds
    # Durable frames are ordered by seq even though deltas have none.
    seqs = [item["seq"] for item in seen if item["kind"] in ev.CORE_DURABLE_KINDS]
    assert seqs == sorted(seqs)
    await kernel.close()
