"""The sandbox toolbox: bash, read, write, edit, glob and grep.

Every tool works through the :class:`~runlet.sandbox.Sandbox` protocol,
so the same provider serves E2B and the local sandbox. Argument schemas are
pydantic models (sent to the model as JSON Schema via ``functions``); all paths
are resolved inside the conversation's working directory.
"""

from __future__ import annotations

import json
import posixpath
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..core.tools import BaseToolProvider, ToolContext, ToolDefinition, ToolResult
from ..ports.sandbox import MAX_TOOL_OUTPUT, resolve_workspace_path
from .registry import schema_from_pydantic

MAX_READ_LINES = 2_000
MAX_READ_CHARS = 60_000
MAX_GREP_MATCHES = 250


class ToolArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ReadArguments(ToolArguments):
    path: str = Field(min_length=1, description="file or directory path relative to the workspace")
    offset: int | None = Field(default=None, ge=0, description="one-based line number to start reading from")
    limit: int | None = Field(default=None, ge=1, le=MAX_READ_LINES, description="maximum number of lines to read")


class WriteArguments(ToolArguments):
    path: str = Field(min_length=1, description="file path relative to the workspace")
    content: str = Field(description="complete UTF-8 file content")


class EditReplacement(ToolArguments):
    oldText: str = Field(min_length=1, description="Exact text for one targeted replacement; must be unique in the original file.")
    newText: str = Field(description="Replacement text for this targeted edit.")


class EditArguments(ToolArguments):
    path: str = Field(min_length=1, description="file path relative to the workspace")
    edits: list[EditReplacement] = Field(min_length=1, description="One or more targeted replacements against the original file.")


class GlobArguments(ToolArguments):
    pattern: str | None = Field(default=None, description="Glob pattern, file, or directory name; omit for the workspace root.")
    hidden: bool = Field(default=True, description="include hidden files")
    limit: int = Field(default=200, ge=1, le=200, description="maximum number of results")


class GrepArguments(ToolArguments):
    pattern: str = Field(min_length=1, description="Regular expression to search for.")
    path: str | None = Field(default=None, description="File or directory to search; defaults to the workspace.")
    include: str | None = Field(default=None, description='One glob filter for files, e.g. "*.py".')

    @model_validator(mode="after")
    def _validate_include(self) -> "GrepArguments":
        if self.include is not None and not self.include.strip():
            raise ValueError("include must be a non-empty glob when given")
        return self


class BashArguments(ToolArguments):
    command: str = Field(min_length=1, description="The shell command to execute.")
    description: str = Field(default="", description="Short description of what the command does (shown in the UI).")
    timeoutMs: int | None = Field(default=None, ge=0, description="Timeout in milliseconds; output produced before expiry is returned.")
    workdir: str | None = Field(default=None, description="Working directory; defaults to the workspace. Prefer this over `cd`.")


_CONTRACTS: tuple[tuple[str, str, type[ToolArguments], bool], ...] = (
    (
        "read",
        "Read a file, or list a directory's entries when path is a directory. Numbered lines are returned; "
        "use offset and limit to page through a large file. Use this instead of shelling out to cat/head/tail.",
        ReadArguments,
        True,
    ),
    (
        "write",
        "Create or overwrite a complete UTF-8 file at path. Use edit for targeted changes.",
        WriteArguments,
        False,
    ),
    (
        "edit",
        "Edit one file by exact text replacement. Each edits[].oldText must match a unique, non-overlapping "
        "region of the original file; edits are matched against the original, not incrementally.",
        EditArguments,
        False,
    ),
    (
        "glob",
        "Find workspace files and directories by a glob pattern (e.g. src/**/*.py).",
        GlobArguments,
        True,
    ),
    (
        "grep",
        "Search file contents with a regular expression; returns matching lines grouped by file.",
        GrepArguments,
        True,
    ),
    (
        "bash",
        "Run a shell command. Returns its exit code, stdout and stderr. Set workdir instead of `cd`; "
        "a command that outlives timeoutMs is stopped and returns what it printed so far.",
        BashArguments,
        False,
    ),
)


def _definitions() -> tuple[ToolDefinition, ...]:
    return tuple(
        ToolDefinition(
            name=name,
            description=description,
            input_schema=schema_from_pydantic(model),
            provider="sandbox",
            read_only=read_only,
            strict=False,
        )
        for name, description, model, read_only in _CONTRACTS
    )


def _error(message: str, error_type: str, *, hint: str = "") -> ToolResult:
    content = f"{message}\n{hint}" if hint else message
    return ToolResult(
        content=content,
        details={"error": message, "error_type": error_type, **({"hint": hint} if hint else {})},
        is_error=True,
        error_type=error_type,
    )


def _apply_edits(path: str, raw: str, edits: Sequence[Mapping[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    replacements: list[tuple[int, int, str]] = []
    for edit in edits:
        old = str(edit.get("oldText") or "")
        new = str(edit.get("newText") or "")
        if not old:
            raise ValueError("oldText must not be empty")
        first = raw.find(old)
        if first == -1:
            raise ValueError(f"oldText not found in {path}: {old[:80]!r}")
        if raw.find(old, first + 1) != -1:
            raise ValueError(f"oldText is not unique in {path}: {old[:80]!r}")
        replacements.append((first, first + len(old), new))
    replacements.sort()
    for (start, end, _), (next_start, _next_end, _) in zip(replacements, replacements[1:]):
        if next_start < end:
            raise ValueError("edits overlap in the original file")
    parts: list[str] = []
    cursor = 0
    changes: list[dict[str, Any]] = []
    for start, end, new in replacements:
        parts.append(raw[cursor:start])
        line_start = raw.count("\n", 0, start) + 1
        parts.append(new)
        changes.append({"old_line_start": line_start, "new_line_start": line_start})
        cursor = end
    parts.append(raw[cursor:])
    return "".join(parts), changes


class SandboxToolProvider(BaseToolProvider):
    """Expose the sandbox toolbox to the loop; the sandbox comes from the turn's context."""

    provider_id = "sandbox"

    async def definitions(self, _context: ToolContext) -> Sequence[ToolDefinition]:
        return _definitions()

    async def execute(
        self, name: str, arguments: Mapping[str, Any], context: ToolContext
    ) -> ToolResult:
        sandbox = context.sandbox
        if sandbox is None:
            return _error("The sandbox is not ready for this turn.", "sandbox_unavailable")
        base = str(getattr(sandbox, "working_dir", "") or context.working_dir or "/workspace")
        working_dir = str(context.working_dir or base)
        handler = {
            "read": self._read,
            "write": self._write,
            "edit": self._edit,
            "glob": self._glob,
            "grep": self._grep,
            "bash": self._bash,
        }.get(name)
        if handler is None:
            return _error(f"Unsupported sandbox tool: {name}", "unknown_tool")
        try:
            return await handler(sandbox, dict(arguments), working_dir)
        except ValueError as exc:
            return _error(str(exc), "invalid_arguments")
        except FileNotFoundError:
            return _error("path not found", "not_found", hint="use read or glob to locate it")
        except IsADirectoryError:
            return _error("path is a directory", "not_a_file", hint="use read on the directory to list it")
        except Exception as exc:  # noqa: BLE001 - tool failures are results
            return _error(f"Tool {name} failed: {type(exc).__name__}: {exc}", "tool_error")

    # -- Tools -------------------------------------------------------------

    async def _read(self, sandbox: Any, args: dict[str, Any], working_dir: str) -> ToolResult:
        raw = str(args.get("path") or "")
        path = resolve_workspace_path(raw, working_dir)
        try:
            data = await sandbox.read(path)
        except IsADirectoryError:
            entries = await sandbox.list(path)
            lines = [f"{entry.name}/" if entry.is_dir else entry.name for entry in entries]
            content = "\n".join(lines) if lines else "(empty directory)"
            return ToolResult(
                content=content,
                details={"path": path, "is_directory": True, "entries": [entry.name for entry in entries]},
            )
        text = data.decode("utf-8", errors="replace")
        lines = text.splitlines()
        total = len(lines)
        offset = int(args.get("offset") or 0)
        limit = int(args.get("limit") or 400)
        limit = max(1, min(limit, MAX_READ_LINES))
        start = max(offset - 1, 0) if offset > 0 else 0
        page: list[str] = []
        used = 0
        for index in range(start, total):
            if len(page) >= limit:
                break
            line = lines[index]
            if used + len(line) + 1 > MAX_READ_CHARS and page:
                break
            page.append(line)
            used += len(line) + 1
        numbered = [f"{start + i + 1}|{line}" for i, line in enumerate(page)]
        content = "\n".join(numbered)
        truncated = start + len(page) < total
        if truncated:
            content += (
                f"\n[showing lines {start + 1}-{start + len(page)} of {total}; "
                f"call read with offset={start + len(page) + 1} to continue]"
            )
        return ToolResult(
            content=content,
            details={
                "path": path,
                "offset": start,
                "total_lines": total,
                "line_numbers": [start + i + 1 for i in range(len(page))],
                "truncated": truncated,
            },
        )

    async def _write(self, sandbox: Any, args: dict[str, Any], working_dir: str) -> ToolResult:
        path = resolve_workspace_path(args.get("path"), working_dir)
        content = str(args.get("content") or "")
        await sandbox.write(path, content)
        return ToolResult(
            content=f"Wrote {path} ({len(content.encode())} bytes).",
            details={"path": path, "bytes": len(content.encode())},
        )

    async def _edit(self, sandbox: Any, args: dict[str, Any], working_dir: str) -> ToolResult:
        path = resolve_workspace_path(args.get("path"), working_dir)
        raw = (await sandbox.read(path)).decode()
        updated, changes = _apply_edits(path, raw, args.get("edits") or [])
        await sandbox.write(path, updated)
        where = ", ".join(str(change["new_line_start"]) for change in changes)
        noun = "change" if len(changes) == 1 else "changes"
        return ToolResult(
            content=f"Edited {path} ({len(changes)} {noun} at line{'s' if len(changes) != 1 else ''} {where}).",
            details={"path": path, "changes": changes},
        )

    async def _bash(self, sandbox: Any, args: dict[str, Any], working_dir: str) -> ToolResult:
        command = str(args.get("command") or "").strip()
        if not command:
            raise ValueError("command must be a non-empty string")
        workdir = resolve_workspace_path(args.get("workdir") or working_dir, working_dir)
        raw_timeout = args.get("timeoutMs")
        timeout = None
        if raw_timeout is not None:
            timeout = max(0.0, float(raw_timeout) / 1000.0)
        result = await sandbox.run(command, cwd=workdir, timeout=timeout)
        stdout = _limit(result.stdout)
        stderr = _limit(result.stderr)
        parts = [f"exit_code: {result.exit_code}"]
        if stdout:
            parts.extend(["stdout:", stdout])
        if stderr:
            parts.extend(["stderr:", stderr])
        return ToolResult(
            content="\n".join(parts),
            details={
                "exit_code": result.exit_code,
                "stdout": stdout,
                "stderr": stderr,
                "timed_out": bool(result.timed_out),
            },
        )

    async def _glob(self, sandbox: Any, args: dict[str, Any], working_dir: str) -> ToolResult:
        pattern = str(args.get("pattern") or ".").strip() or "."
        hidden = bool(args.get("hidden", True))
        limit = max(1, min(int(args.get("limit") or 200), 200))
        script = _GLOB_SCRIPT
        command = f"python3 - <<'PY'\n{script}\nPY"
        result = await sandbox.run(
            command,
            cwd=working_dir,
            timeout=30.0,
            env={
                "AK_PATTERN": pattern,
                "AK_HIDDEN": "1" if hidden else "0",
                "AK_LIMIT": str(limit),
            },
        )
        if result.exit_code != 0:
            raise ValueError(str(result.stderr or result.stdout).strip() or "glob failed")
        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise ValueError(f"glob returned invalid output: {result.stdout[:200]}") from exc
        files = [str(item) for item in payload.get("files") or []]
        truncated = bool(payload.get("truncated"))
        lines = list(files)
        if truncated:
            lines.append("(results truncated; narrow the path)")
        content = "\n".join(lines) if lines else "No files found"
        return ToolResult(content=content, details={"files": files, "truncated": truncated})

    async def _grep(self, sandbox: Any, args: dict[str, Any], working_dir: str) -> ToolResult:
        raw_path = args.get("path")
        target = "."
        if raw_path is not None and str(raw_path).strip():
            resolved = resolve_workspace_path(raw_path, working_dir)
            target = posixpath.relpath(resolved, working_dir)
        include = str(args.get("include") or "")
        command = f"python3 - <<'PY'\n{_GREP_SCRIPT}\nPY"
        result = await sandbox.run(
            command,
            cwd=working_dir,
            timeout=30.0,
            env={
                "AK_PATTERN": str(args.get("pattern") or ""),
                "AK_PATH": target,
                "AK_INCLUDE": include,
            },
        )
        if result.exit_code != 0:
            raise ValueError(str(result.stderr or result.stdout).strip() or "grep failed")
        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise ValueError(f"grep returned invalid output: {result.stdout[:200]}") from exc
        matches = [item for item in payload.get("matches") or [] if isinstance(item, dict)]
        seen = int(payload.get("seen") or 0)
        truncated = bool(payload.get("truncated"))
        if not matches:
            content = "No matches found"
        else:
            lines: list[str] = []
            current = None
            for match in matches:
                path = str(match.get("path") or "")
                if path != current:
                    if current is not None:
                        lines.append("")
                    lines.append(f"{path}:")
                    current = path
                lines.append(f"  {match.get('line')}: {match.get('text')}")
            if truncated:
                lines.append(f"(showing {len(matches)} of {seen} matches; narrow pattern, path or include)")
            content = "\n".join(lines)
        return ToolResult(
            content=content,
            details={"matches": matches, "seen": seen, "truncated": truncated},
        )


def _limit(value: str) -> str:
    if len(value) <= MAX_TOOL_OUTPUT:
        return value
    return f"{value[:MAX_TOOL_OUTPUT]}\n[output truncated]"


_GLOB_SCRIPT = r"""
import glob, json, os
pattern = os.environ["AK_PATTERN"]
hidden = os.environ.get("AK_HIDDEN") == "1"
limit = int(os.environ.get("AK_LIMIT", "200"))
if pattern in ("", "."):
    pattern = "**/*"
elif "/" not in pattern and not any(ch in pattern for ch in "*?[]{"):
    pattern = "**/" + pattern
try:
    raw = glob.glob(pattern, recursive=True, include_hidden=hidden)
except TypeError:
    raw = glob.glob(pattern, recursive=True)
seen = set()
for path in raw:
    if path in (".", "") or path.startswith("../"):
        continue
    if path.startswith("./"):
        path = path[2:]
    seen.add(path)
ordered = sorted(seen)
print(json.dumps({"files": ordered[:limit], "truncated": len(ordered) > limit}))
"""

_GREP_SCRIPT = r"""
import fnmatch, json, os, re
pattern = os.environ.get("AK_PATTERN", "")
target = os.environ.get("AK_PATH") or "."
include = os.environ.get("AK_INCLUDE") or ""
limit = 250
try:
    regex = re.compile(pattern)
except re.error as exc:
    import sys
    print(str(exc), file=sys.stderr)
    raise SystemExit(2)
skip_dirs = {".git", "node_modules", "dist", "build", ".next", "__pycache__", ".venv"}
files = []
if os.path.isfile(target):
    files = [target]
else:
    for dirpath, dirnames, filenames in os.walk(target):
        dirnames[:] = [d for d in dirnames if d not in skip_dirs]
        for name in filenames:
            rel = os.path.relpath(os.path.join(dirpath, name), ".")
            if include and not (fnmatch.fnmatch(rel, include) or fnmatch.fnmatch(name, include)):
                continue
            files.append(rel)
files.sort()
matches = []
seen = 0
truncated = False
for path in files:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
    except (OSError, UnicodeDecodeError):
        continue
    for number, line in enumerate(text.splitlines(), 1):
        if regex.search(line):
            seen += 1
            if len(matches) < limit:
                matches.append({"path": path, "line": number, "text": line[:240]})
            else:
                truncated = True
print(json.dumps({"matches": matches, "seen": seen, "truncated": truncated}))
"""


__all__ = ["SandboxToolProvider"]
