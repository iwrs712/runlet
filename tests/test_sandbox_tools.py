from __future__ import annotations

import pytest

from runlet import LocalSandboxProvider, SandboxToolProvider, ToolContext


async def make_sandbox(tmp_path):
    provider = LocalSandboxProvider(root_dir=tmp_path / "sandboxes")
    sandbox = await provider.create(conversation_id="conv-1")
    context = ToolContext(
        conversation_id="conv-1",
        turn_id="t1",
        working_dir=sandbox.working_dir,
        sandbox=sandbox,
    )
    tools = SandboxToolProvider()
    return sandbox, tools, context


async def test_write_read_edit_and_directory_listing(tmp_path):
    sandbox, tools, context = await make_sandbox(tmp_path)
    result = await tools.execute(
        "write", {"path": "src/app.py", "content": "print('hi')\nprint('bye')\n"}, context
    )
    assert not result.is_error
    assert "Wrote /workspace/src/app.py" in result.content

    read = await tools.execute("read", {"path": "src/app.py", "offset": 2, "limit": 1}, context)
    assert not read.is_error
    assert read.content == "2|print('bye')"
    assert read.details["total_lines"] == 2

    listing = await tools.execute("read", {"path": "src"}, context)
    assert not listing.is_error
    assert listing.details["is_directory"] is True
    assert "app.py" in listing.content

    edited = await tools.execute(
        "edit",
        {"path": "src/app.py", "edits": [{"oldText": "bye", "newText": "ciao"}]},
        context,
    )
    assert not edited.is_error
    assert "Edited /workspace/src/app.py (1 change at line 2)" in edited.content
    content = (await sandbox.read("/workspace/src/app.py")).decode()
    assert "ciao" in content and "bye" not in content

    # A non-unique oldText is refused with an actionable error.
    await tools.execute("write", {"path": "dup.txt", "content": "a\na\n"}, context)
    duplicate = await tools.execute(
        "edit",
        {"path": "dup.txt", "edits": [{"oldText": "a", "newText": "b"}]},
        context,
    )
    assert duplicate.is_error
    assert duplicate.error_type == "invalid_arguments"
    assert "not unique" in duplicate.content


async def test_bash_glob_grep_and_path_escape(tmp_path):
    sandbox, tools, context = await make_sandbox(tmp_path)
    await tools.execute("write", {"path": "notes/one.md", "content": "alpha\nbeta\n"}, context)
    await tools.execute("write", {"path": "src/main.py", "content": "print('alpha')\n"}, context)

    echo = await tools.execute("bash", {"command": "echo hello && pwd"}, context)
    assert not echo.is_error
    assert "exit_code: 0" in echo.content
    assert "hello" in echo.content
    # Commands run in the sandbox's real directory; file tools use logical paths.
    assert str(tmp_path) in echo.content

    failing = await tools.execute("bash", {"command": "echo nope >&2; exit 3"}, context)
    assert not failing.is_error  # a command's non-zero exit is a result, not a tool error
    assert "exit_code: 3" in failing.content
    assert "nope" in failing.content

    timed_out = await tools.execute("bash", {"command": "sleep 2", "timeoutMs": 100}, context)
    assert timed_out.details["timed_out"] is True
    assert "exit_code: -1" in timed_out.content

    globbed = await tools.execute("glob", {"pattern": "**/*.md"}, context)
    assert not globbed.is_error
    assert globbed.details["files"] == ["notes/one.md"]

    grepped = await tools.execute("grep", {"pattern": "alpha", "path": "src"}, context)
    assert not grepped.is_error
    assert "src/main.py" in grepped.content
    assert "1: print('alpha')" in grepped.content

    no_match = await tools.execute("grep", {"pattern": "zzz-missing"}, context)
    assert no_match.content == "No matches found"

    escape = await tools.execute("read", {"path": "../outside.txt"}, context)
    assert escape.is_error
    assert escape.error_type == "invalid_arguments"

    missing = await tools.execute("read", {"path": "nope.txt"}, context)
    assert missing.is_error
    assert missing.error_type == "not_found"


async def test_sandbox_tool_without_sandbox_is_a_clean_error():
    tools = SandboxToolProvider()
    context = ToolContext(conversation_id="conv", turn_id="t", working_dir="/workspace")
    result = await tools.execute("bash", {"command": "echo hi"}, context)
    assert result.is_error
    assert result.error_type == "sandbox_unavailable"


async def test_sandbox_tool_schemas_are_self_contained_and_validate_through_registry(tmp_path):
    from runlet.tools import ToolRegistry

    sandbox, _tools, context = await make_sandbox(tmp_path)
    registry = ToolRegistry([SandboxToolProvider()])
    definitions = await registry.snapshot(context)
    edit = next(item for item in definitions if item.name == "edit")
    # The nested EditReplacement schema is inlined (no $defs / $ref).
    assert "$defs" not in edit.input_schema
    assert "$ref" not in str(edit.input_schema)
    validated, error = registry.validate("edit", {"path": "a.txt"})
    assert error is not None and error["error_type"] == "schema_validation_error"
    assert any(item["field"] == "edits" for item in error["validation_errors"])
    valid, error = registry.validate(
        "edit", {"path": "a.txt", "edits": [{"oldText": "a", "newText": "b"}]}
    )
    assert error is None and valid["path"] == "a.txt"
    # Sandbox argument schemas also work through the OpenAI wire shape.
    bash = next(item for item in registry.definitions if item["function"]["name"] == "bash")
    assert bash["function"]["parameters"]["type"] == "object"
    assert "command" in bash["function"]["parameters"]["properties"]
