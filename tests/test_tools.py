from __future__ import annotations

import pytest
from pydantic import BaseModel, ConfigDict, Field

from runlet import FunctionToolProvider, ToolContext, ToolRegistry, tool


class GreetArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(default="world", description="who to greet")
    count: int = Field(default=1, ge=1)


@tool(args_model=GreetArguments)
async def greet(args, context):
    """Greet someone a few times."""
    return f"hello {' '.join([args['name']] * args['count'])}"


async def test_pydantic_tool_schema_validation_and_call():
    provider = FunctionToolProvider([greet])
    registry = ToolRegistry([provider])
    context = ToolContext(conversation_id="conv", turn_id="t1")
    definitions = await registry.snapshot(context)
    assert [item.name for item in definitions] == ["greet"]
    schema = registry.definitions[0]["function"]["parameters"]
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]) == {"name", "count"}
    assert registry.definitions[0]["function"]["description"].startswith("Greet someone")

    # Missing required values are filled by the pydantic defaults.
    validated, error = registry.validate("greet", {})
    assert error is None and validated == {}
    result = await registry.call("greet", validated or {}, context)
    assert not result.is_error
    assert result.content == "hello world"

    # Harmless scalar coercion: "5" becomes 5 before validation.
    validated, error = registry.validate("greet", {"name": "bob", "count": "5"})
    assert error is None and validated == {"name": "bob", "count": 5}
    result = await registry.call("greet", validated or {}, context)
    assert result.content == "hello bob bob bob bob bob"

    # Wrong type / extra field is a schema validation error, not a crash.
    _, error = registry.validate("greet", {"count": "many"})
    assert error is not None
    assert error["error_type"] == "schema_validation_error"
    assert error["validation_errors"][0]["field"] == "count"

    _, error = registry.validate("greet", {"surprise": 1})
    assert error is not None and error["error_type"] == "schema_validation_error"

    _, error = registry.validate("missing_tool", {})
    assert error is not None and error["error_type"] == "unknown_tool"


async def test_tool_failures_and_duplicate_names():
    def make(name):
        @tool(name=name)
        async def broken(args, context):
            raise RuntimeError("provider exploded")

        return broken

    provider = FunctionToolProvider([make("broken")])
    registry = ToolRegistry([provider])
    context = ToolContext(conversation_id="conv", turn_id="t1")
    await registry.snapshot(context)
    validated, error = registry.validate("broken", {})
    assert error is None
    result = await registry.call("broken", validated or {}, context)
    assert result.is_error
    assert result.error_type == "provider_error"
    assert "provider exploded" in result.content

    with pytest.raises(ValueError, match="Duplicate tool name"):
        await ToolRegistry([FunctionToolProvider([make("same")]), FunctionToolProvider([make("same")])]).snapshot(
            context
        )


async def test_plain_function_tool_and_openai_wire_shape():
    @tool(
        name="add",
        description="add two numbers",
        input_schema={
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
            "additionalProperties": False,
        },
        read_only=True,
    )
    async def add(args, context):
        return {"sum": args["a"] + args["b"]}

    registry = ToolRegistry([FunctionToolProvider([add])])
    await registry.snapshot(ToolContext(conversation_id="conv"))
    wire = registry.definitions[0]
    assert wire["type"] == "function"
    assert wire["function"]["name"] == "add"
    assert wire["function"]["strict"] is True
    result = await registry.call("add", {"a": 2, "b": 3}, ToolContext(conversation_id="conv"))
    assert not result.is_error
    assert '"sum": 5' in result.content
    assert registry.snapshot_definitions[0].read_only is True
