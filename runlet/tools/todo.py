"""Conversation-scoped todo list for the agent loop.

One flat list, no phases: the tool tracks what the turn set out to do and the
loop reads the open count (via ``continuation_required``) to keep the turn
going with a continuation nudge. The durable state lives in the conversation's
metadata under ``todo`` (``{version, tasks}``), read and written through
``ToolContext.state``.
"""

from __future__ import annotations

import asyncio
import copy
import re
from collections.abc import Mapping, Sequence
from typing import Any

from ..core.tools import BaseToolProvider, ToolContext, ToolDefinition, ToolResult

TODO_DESCRIPTION = """Track progress within this session with a short todo list.

Operations: init, append, start, done, drop, block, unblock, rm, view. Tasks are
referenced by exact content, never generated IDs. Omit unrelated fields. NEVER make a todo call your turn's only tool call: batch it with real work.

A list holds 1-6 tasks. Keep it coarse: one task per meaningful stage of the
work, never one per file, tool call, or test, and merge related steps instead of
enumerating them.

Initialize every multi-step plan before you start work. Mark a task done
immediately after finishing it; use block only while waiting on external input.
Keep task strings stable — use view instead of guessing the content of a task
you lost track of.
"""

TODO_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "examples": [
        {"op": "init", "items": ["Read the project structure", "Implement the change"]},
        {"op": "start", "task": "Read the project structure"},
        {"op": "done", "task": "Read the project structure"},
        {"op": "view"},
    ],
    "properties": {
        "op": {
            "type": "string",
            "enum": ["init", "append", "start", "done", "drop", "block", "unblock", "rm", "view"],
            "description": "operation to apply",
        },
        "items": {
            "type": "array",
            "minItems": 1,
            "maxItems": 6,
            "items": {"type": "string", "minLength": 1},
            "description": "1-6 flat task strings for init or append",
        },
        "task": {"type": "string", "minLength": 1, "description": "exact task content"},
        "reason": {"type": "string", "description": "blocker note"},
    },
    "required": ["op"],
    "allOf": [
        {
            "if": {"properties": {"op": {"enum": ["init", "append"]}}},
            "then": {"required": ["items"]},
        },
        {
            "if": {"properties": {"op": {"enum": ["start", "block", "unblock"]}}},
            "then": {"required": ["task"]},
        },
    ],
}

_OPS = {"init", "append", "start", "done", "drop", "block", "unblock", "rm", "view"}
_TASK_ID = re.compile(r"^task-\d+$")
_MAX_TASKS = int(TODO_SCHEMA["properties"]["items"]["maxItems"])


def _plan_size_error(count: int) -> str:
    return (
        f"A todo list holds at most {_MAX_TASKS} tasks, but this would make {count}. "
        "Merge related steps into coarser tasks, or remove finished ones with rm before adding more."
    )


def _copy_tasks(tasks: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    return copy.deepcopy(list(tasks or []))


def _normalize_in_progress(tasks: list[dict[str, Any]]) -> None:
    if not tasks:
        return
    active = [task for task in tasks if task.get("status") == "in_progress"]
    for task in active[1:]:
        task["status"] = "pending"
    if active:
        return
    for task in tasks:
        if task.get("status") == "pending":
            task["status"] = "in_progress"
            return


def _find(tasks: Sequence[dict[str, Any]], content: Any) -> dict[str, Any] | None:
    return next((task for task in tasks if task.get("content") == content), None)


def _targets(tasks: list[dict[str, Any]], args: Mapping[str, Any], errors: list[str]) -> list[dict[str, Any]]:
    task_content = args.get("task")
    if task_content is None:
        return list(tasks)
    hit = _find(tasks, str(task_content))
    if hit is None:
        suffix = " referenced by content, not by IDs" if _TASK_ID.fullmatch(str(task_content)) else ""
        errors.append(f"Task {task_content!r} not found{suffix}")
        return []
    return [hit]


def _new_items(raw: Any, *, existing: set[str], errors: list[str], label: str) -> list[dict[str, Any]]:
    if not isinstance(raw, list) or not raw:
        errors.append(f"Missing items for {label} operation")
        return []
    tasks: list[dict[str, Any]] = []
    for value in raw:
        if not isinstance(value, str) or not value.strip():
            errors.append("Todo items must be non-empty strings")
            continue
        content = value.strip()
        if content in existing:
            errors.append(f"Task {content!r} already exists")
            continue
        existing.add(content)
        tasks.append({"content": content, "status": "pending"})
    return tasks


def _init(args: Mapping[str, Any], errors: list[str]) -> list[dict[str, Any]]:
    tasks = _new_items(args.get("items"), existing=set(), errors=errors, label="init")
    if len(tasks) > _MAX_TASKS:
        errors.append(_plan_size_error(len(tasks)))
        return []
    _normalize_in_progress(tasks)
    return tasks


def _apply(before: Sequence[dict[str, Any]], args: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    errors: list[str] = []
    op = args.get("op")
    if op == "init":
        return _init(args, errors), errors
    tasks = _copy_tasks(before)
    if op == "view":
        return tasks, errors
    if op == "append":
        existing = {str(task.get("content")) for task in tasks}
        tasks.extend(_new_items(args.get("items"), existing=existing, errors=errors, label="append"))
        if errors:
            return _copy_tasks(before), errors
        if len(tasks) > _MAX_TASKS:
            errors.append(_plan_size_error(len(tasks)))
            return _copy_tasks(before), errors
    elif op in {"start", "done", "drop", "block", "unblock", "rm"}:
        if op in {"start", "block", "unblock"} and not args.get("task"):
            errors.append("Missing task content")
            return _copy_tasks(before), errors
        targets = _targets(tasks, args, errors)
        if errors:
            return _copy_tasks(before), errors
        if op == "start":
            for task in tasks:
                if task not in targets and task.get("status") == "in_progress":
                    task["status"] = "pending"
            for task in targets:
                task["status"] = "in_progress"
                task.pop("blocker", None)
        elif op == "done":
            for task in targets:
                task["status"] = "completed"
                task.pop("blocker", None)
        elif op == "drop":
            for task in targets:
                task["status"] = "abandoned"
                task.pop("blocker", None)
        elif op == "block":
            reason = re.sub(r"\s+", " ", str(args.get("reason") or "")).strip() or None
            for task in targets:
                task["status"] = "blocked"
                if reason:
                    task["blocker"] = reason
                else:
                    task.pop("blocker", None)
        elif op == "unblock":
            for task in targets:
                if task.get("status") == "blocked":
                    task["status"] = "pending"
                    task.pop("blocker", None)
        elif op == "rm":
            if args.get("task"):
                tasks[:] = [task for task in tasks if task not in targets]
            else:
                tasks.clear()
    else:
        errors.append(f"Unsupported todo operation: {op!r}")
        return _copy_tasks(before), errors
    if errors:
        return _copy_tasks(before), errors
    _normalize_in_progress(tasks)
    return tasks, errors


def _format_summary(tasks: list[dict[str, Any]], *, read_only: bool) -> str:
    if not tasks:
        return "Todo list is empty." if read_only else "Todo list cleared."
    open_tasks = [task for task in tasks if task.get("status") in {"pending", "in_progress", "blocked"}]
    lines = [f"Remaining items ({len(open_tasks)}):" if open_tasks else "Remaining items: none."]
    for task in tasks:
        status = task.get("status", "pending")
        suffix = f" (blocked: {task['blocker']})" if status == "blocked" and task.get("blocker") else ""
        lines.append(f"  - {task.get('content', '')} [{status}]{suffix}")
    return "\n".join(lines)


class TodoProvider(BaseToolProvider):
    """Expose the ``todo`` tool and keep the loop alive while tasks remain."""

    provider_id = "todo"

    def __init__(self, *, storage_key: str = "todo") -> None:
        self.storage_key = storage_key
        self._locks: dict[str, asyncio.Lock] = {}

    def _lock(self, conversation_id: str) -> asyncio.Lock:
        lock = self._locks.get(conversation_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[conversation_id] = lock
        return lock

    async def _read(self, context: ToolContext) -> tuple[int, list[dict[str, Any]]]:
        state = context.state
        if state is None:
            return 0, []
        value = await state.get(context.conversation_id, self.storage_key, default=None)
        if not isinstance(value, Mapping):
            return 0, []
        return int(value.get("version") or 0), _copy_tasks(value.get("tasks"))

    async def _write(self, context: ToolContext, version: int, tasks: list[dict[str, Any]]) -> None:
        state = context.state
        if state is None:
            return
        await state.set(
            context.conversation_id,
            self.storage_key,
            {"version": int(version), "tasks": copy.deepcopy(tasks)},
        )

    async def definitions(self, context: ToolContext) -> Sequence[ToolDefinition]:
        del context
        return (
            ToolDefinition(
                "todo",
                TODO_DESCRIPTION,
                TODO_SCHEMA,
                provider=self.provider_id,
                strict=False,
            ),
        )

    async def continuation_required(self, context: ToolContext) -> bool:
        """Keep the agent loop alive while actionable todo items remain."""

        _version, tasks = await self._read(context)
        return any(task.get("status") in {"pending", "in_progress"} for task in tasks)

    async def diagnostics(self, context: ToolContext) -> dict[str, Any]:
        version, tasks = await self._read(context)
        return {
            "version": version,
            "tasks": tasks,
            "total_count": len(tasks),
            "pending_count": sum(task.get("status") in {"pending", "in_progress"} for task in tasks),
            "completed_count": sum(task.get("status") == "completed" for task in tasks),
        }

    async def execute(
        self, name: str, arguments: Mapping[str, Any], context: ToolContext
    ) -> ToolResult:
        if name != "todo":
            return ToolResult(f"Unsupported todo tool: {name}", is_error=True, error_type="unknown_tool")
        args = dict(arguments)
        op_value = args.get("op")
        async with self._lock(context.conversation_id):
            version, current = await self._read(context)
            if op_value not in _OPS:
                details = {"op": op_value, "tasks": current, "version": version}
                return ToolResult(
                    f"Invalid todo arguments: op must be one of {', '.join(sorted(_OPS))}",
                    details=details,
                    is_error=True,
                    error_type="validation_error",
                )
            op = str(op_value)
            read_only = op == "view"
            updated, errors = _apply(current, args)
            next_version = version
            completed: list[dict[str, str]] = []
            if not read_only and not errors:
                before = {str(task.get("content")): task.get("status") for task in current}
                completed = [
                    {"content": str(task.get("content"))}
                    for task in updated
                    if task.get("status") == "completed"
                    and before.get(str(task.get("content"))) not in (None, "completed")
                ]
                next_version = version + 1
                await self._write(context, next_version, updated)
        details: dict[str, Any] = {
            "op": op,
            "tasks": updated,
            "version": next_version,
            "completed_tasks": completed,
        }
        if errors:
            return ToolResult(
                "; ".join(errors),
                details=details,
                is_error=True,
                error_type="todo_operation_error",
            )
        return ToolResult(_format_summary(updated, read_only=read_only), details=details)


__all__ = ["TODO_DESCRIPTION", "TODO_SCHEMA", "TodoProvider"]
