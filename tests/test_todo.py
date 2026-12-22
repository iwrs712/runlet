from __future__ import annotations

import pytest

from runlet import Runlet, RunletConfig, TodoProvider, ToolContext, events as ev
from runlet.testing import ScriptedModel, events_of_kind, wait_for_turn


class MemoryState:
    def __init__(self) -> None:
        self.values: dict[tuple[str, str], object] = {}

    async def get(self, conversation_id: str, key: str, default=None):
        return self.values.get((conversation_id, key), default)

    async def set(self, conversation_id: str, key: str, value) -> None:
        self.values[(conversation_id, key)] = value


def _context(state: MemoryState | None) -> ToolContext:
    return ToolContext(conversation_id="conv-1", turn_id="t1", working_dir="/workspace", state=state)


async def test_todo_operations_persist_and_drive_continuation():
    state = MemoryState()
    provider = TodoProvider()
    context = _context(state)
    definitions = await provider.definitions(context)
    assert [item.name for item in definitions] == ["todo"]
    assert await provider.continuation_required(context) is False

    result = await provider.execute(
        "todo", {"op": "init", "items": ["Read the project", "Implement the change"]}, context
    )
    assert not result.is_error
    assert "Read the project [in_progress]" in result.content
    assert "Implement the change [pending]" in result.content
    assert result.details["version"] == 1
    assert await provider.continuation_required(context) is True

    viewed = await provider.execute("todo", {"op": "view"}, context)
    assert "Remaining items (2)" in viewed.content
    assert viewed.details["version"] == 1  # view is read-only

    done = await provider.execute("todo", {"op": "done", "task": "Read the project"}, context)
    assert not done.is_error
    assert done.details["version"] == 2
    assert done.details["completed_tasks"] == [{"content": "Read the project"}]

    missing = await provider.execute("todo", {"op": "done", "task": "task-1"}, context)
    assert missing.is_error
    assert missing.error_type == "todo_operation_error"
    assert "referenced by content, not by IDs" in missing.content

    duplicate = await provider.execute("todo", {"op": "append", "items": ["Read the project"]}, context)
    assert duplicate.is_error

    await provider.execute("todo", {"op": "start", "task": "Implement the change"}, context)
    await provider.execute("todo", {"op": "done", "task": "Implement the change"}, context)
    assert await provider.continuation_required(context) is False
    stored = state.values[("conv-1", "todo")]
    assert isinstance(stored, dict)
    assert [task["status"] for task in stored["tasks"]] == ["completed", "completed"]  # type: ignore[index]

    cleared = await provider.execute("todo", {"op": "rm"}, context)
    assert cleared.content == "Todo list cleared."


async def test_todo_state_survives_turns_and_nudges_the_loop(db_url, tmp_path):
    model = ScriptedModel(
        [
            {
                "tool_calls": [
                    {
                        "id": "call-init",
                        "name": "todo",
                        "arguments": {"op": "init", "items": ["First step", "Second step"]},
                    }
                ]
            },
            {"content": "I have a plan."},
            {
                "tool_calls": [
                    {"id": "call-done-1", "name": "todo", "arguments": {"op": "done", "task": "First step"}}
                ]
            },
            {
                "tool_calls": [
                    {"id": "call-done-2", "name": "todo", "arguments": {"op": "done", "task": "Second step"}}
                ]
            },
            {"content": "Both steps are complete."},
        ]
    )
    kernel = Runlet(
        RunletConfig(
            database_url=db_url,
            model=model,
            providers=[TodoProvider()],
            allow_ask_user=False,
            recovery_interval=None,
        )
    )
    await kernel.setup()
    conversation = await kernel.create_conversation()
    conversation_id = conversation["id"]
    await kernel.submit_turn(conversation_id, "do two things")
    events = await wait_for_turn(kernel, conversation_id)
    ended = events_of_kind(events, ev.TURN_ENDED)[-1]
    assert ended["data"]["outcome"] == ev.COMPLETED
    # The model was nudged after answering with an unfinished todo list.
    assert "unfinished work" in (model.calls[2]["system_prompt"] or "")
    assert "unfinished work" not in (model.calls[1]["system_prompt"] or "")
    # State is durable in conversation metadata.
    stored = await kernel.get_conversation(conversation_id)
    todo = stored["metadata"]["todo"]
    assert [task["status"] for task in todo["tasks"]] == ["completed", "completed"]
    await kernel.close()
