from __future__ import annotations

from pathlib import Path

import pytest

from runlet import (
    BASIC_TOOLS,
    Agent,
    LocalSandboxProvider,
    ModelSpec,
    OpenAIChatClient,
    RunletStore,
    SandboxSpec,
    events as ev,
    tool,
)
from runlet.testing import ScriptedModel, events_of_kind, wait_for_turn


@tool(
    name="ping",
    description="Return pong",
    input_schema={"type": "object", "properties": {}, "additionalProperties": False},
)
async def ping(args, context):
    return "pong"


async def test_agent_from_yaml_with_instructions_file_and_mcp_servers(tmp_path):
    (tmp_path / "prompt.md").write_text("You are the YAML agent.\n", encoding="utf-8")
    sandbox_root = tmp_path / "sandboxes"
    db_path = tmp_path / "agent.db"
    (tmp_path / "agent.yaml").write_text(
        f"""
name: yaml-agent
instructions_file: prompt.md
model:
  name: test-model
  base_url: http://model.test/v1
  api_key: test-key
sandbox:
  type: local
  root_dir: {sandbox_root}
tools:
  - sandbox
  - todo
  - ask_user
mcp_servers:
  - name: docs
    url: http://127.0.0.1:9/mcp
    timeout: 0.2
database_url: sqlite+aiosqlite:///{db_path}
recovery_interval: null
""",
        encoding="utf-8",
    )
    agent = Agent.from_yaml(tmp_path / "agent.yaml")
    assert agent.name == "yaml-agent"
    assert agent.instructions == "You are the YAML agent.\n"
    assert isinstance(agent.model, ModelSpec)
    assert isinstance(agent.sandbox, SandboxSpec)
    assert agent.mcp_servers[0].name == "docs"

    kernel = agent.build()
    assert isinstance(kernel.store, RunletStore)
    assert isinstance(kernel.model, OpenAIChatClient)
    assert kernel.model.base_url == "http://model.test/v1"
    assert kernel.model.model == "test-model"
    assert kernel.model.api_key == "test-key"
    assert isinstance(kernel.config.sandbox, LocalSandboxProvider)
    provider_ids = {getattr(item, "provider_id", type(item).__name__) for item in kernel.config.providers}
    assert {"sandbox", "todo", "ask_user", "mcp"} <= provider_ids
    await kernel.close()


async def test_declarative_agent_runs_with_builtin_sandbox_and_todo(db_url, tmp_path):
    model = ScriptedModel(
        [
            {"tool_calls": [{"id": "w1", "name": "write", "arguments": {"path": "hello.txt", "content": "hi\n"}}]},
            {"tool_calls": [{"id": "b1", "name": "bash", "arguments": {"command": "cat hello.txt", "description": "show file"}}]},
            {"content": "written and verified"},
        ]
    )
    agent = Agent(
        name="test-agent",
        instructions="You are a test agent.",
        model=model,
        sandbox=SandboxSpec(type="local", root_dir=str(tmp_path / "sandboxes")),
        tools=["sandbox", "todo", "ask_user"],
        database_url=db_url,
        recovery_interval=None,
    )
    kernel = agent.build()
    await kernel.setup()
    conversation = await kernel.create_conversation()
    conversation_id = conversation["id"]
    await kernel.submit_turn(conversation_id, "write a file")
    events = await wait_for_turn(kernel, conversation_id)

    ended = events_of_kind(events, ev.TURN_ENDED)[-1]
    assert ended["data"]["outcome"] == ev.COMPLETED
    tool_names = {item["function"]["name"] for item in model.calls[0]["tools"]}
    assert {"bash", "read", "write", "edit", "glob", "grep", "todo", "ask_user"} <= tool_names
    assert "You are a test agent." in (model.calls[0]["system_prompt"] or "")

    stored = await kernel.get_conversation(conversation_id)
    sandbox_id = stored["metadata"]["sandbox_id"]
    sandbox = await kernel.config.sandbox.connect(sandbox_id)
    assert (await sandbox.read("/workspace/hello.txt")).decode() == "hi\n"
    await kernel.close()


async def test_declarative_agent_accepts_custom_tools_and_disables_sandbox(db_url):
    model = ScriptedModel(
        [
            {"tool_calls": [{"id": "p1", "name": "ping", "arguments": {}}]},
            {"content": "pong received"},
        ]
    )
    agent = Agent(
        model=model,
        sandbox=None,
        tools=[ping],
        database_url=db_url,
        recovery_interval=None,
    )
    kernel = agent.build()
    await kernel.setup()
    conversation_id = (await kernel.create_conversation())["id"]
    await kernel.submit_turn(conversation_id, "ping")
    events = await wait_for_turn(kernel, conversation_id)
    assert events_of_kind(events, ev.TURN_ENDED)[-1]["data"]["outcome"] == ev.COMPLETED
    offered = {item["function"]["name"] for item in model.calls[0]["tools"]}
    assert offered == {"ping"}
    tool_events = [item for item in events_of_kind(events, ev.TOOL) if item["data"]["status"] == "ok"]
    assert tool_events[-1]["data"]["name"] == "ping"
    await kernel.close()


def test_declarative_agent_validation_and_spec_builders(monkeypatch):
    with pytest.raises(ValueError, match="unknown agent field"):
        Agent.from_dict({"bogus": True})
    with pytest.raises(ValueError, match="tools must be a list"):
        Agent.from_dict({"tools": "sandbox"})
    with pytest.raises(ValueError, match="unsupported sandbox type"):
        SandboxSpec(type="firecracker")

    scripted = ScriptedModel([])
    agent = Agent(model=scripted, sandbox=None, tools=["sandbox"])
    with pytest.raises(ValueError, match="sandbox is disabled"):
        agent.build()
    with pytest.raises(ValueError, match="unknown built-in tool"):
        Agent(model=scripted, sandbox=None, tools=["not_a_tool"]).build()

    monkeypatch.setenv("MY_MODEL_KEY", "from-env")
    spec = ModelSpec(name="gpt-x", base_url="http://gateway/v1", api_key_env="MY_MODEL_KEY")
    client = spec.build()
    assert isinstance(client, OpenAIChatClient)
    assert client.model == "gpt-x"
    assert client.api_key == "from-env"
    kernel = Agent.from_dict(
        {"model": "gpt-y", "sandbox": "none", "tools": ["ask_user"]}
    ).build()
    assert isinstance(kernel.model, OpenAIChatClient)
    assert kernel.model.model == "gpt-y"
    assert kernel.config.sandbox is None
    provider_ids = [getattr(item, "provider_id", "") for item in kernel.config.providers]
    assert provider_ids == ["ask_user"]


async def test_default_agent_has_no_tools_and_builtin_set_is_named(db_url):
    assert BASIC_TOOLS == ("sandbox", "todo", "ask_user")
    model = ScriptedModel([{"content": "no tools needed"}])
    agent = Agent(model=model, database_url=db_url, recovery_interval=None)
    kernel = agent.build()
    await kernel.setup()
    conversation_id = (await kernel.create_conversation())["id"]
    await kernel.submit_turn(conversation_id, "hello")
    events = await wait_for_turn(kernel, conversation_id)
    assert events_of_kind(events, ev.TURN_ENDED)[-1]["data"]["outcome"] == ev.COMPLETED
    assert model.calls[0]["tools"] == []
    await kernel.close()
