"""The sandbox port: logical workspace paths over a filesystem and processes."""

from __future__ import annotations

import posixpath
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol


#: Bound every tool-visible command output.
MAX_TOOL_OUTPUT = 30_000


class SandboxUnavailable(RuntimeError):
    """The sandbox could not be created, connected or reached."""


@dataclass(frozen=True)
class CommandResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False


@dataclass(frozen=True)
class SandboxEntry:
    name: str
    path: str
    is_dir: bool


class Sandbox(Protocol):
    id: str
    working_dir: str

    async def run(
        self,
        command: str,
        *,
        cwd: str | None = None,
        timeout: float | None = None,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult: ...

    async def read(self, path: str) -> bytes: ...

    async def write(self, path: str, content: bytes | str) -> None: ...

    async def list(self, path: str) -> list[SandboxEntry]: ...

    async def exists(self, path: str) -> bool: ...

    async def make_dir(self, path: str) -> None: ...

    async def close(self) -> None: ...


class SandboxProvider(Protocol):
    default_working_dir: str

    async def create(
        self, *, conversation_id: str, metadata: Mapping[str, str] | None = None
    ) -> Sandbox: ...

    async def connect(self, sandbox_id: str) -> Sandbox: ...


def resolve_workspace_path(raw: Any, working_dir: str) -> str:
    """A normalized logical path, refused if it leaves the workspace."""

    base = posixpath.normpath(str(working_dir or "/workspace"))
    value = str(raw or "").strip().replace("\\", "/")
    if not value:
        raise ValueError("A path is required")
    candidate = posixpath.normpath(
        value if value.startswith("/") else posixpath.join(base, value)
    )
    if base != "/" and candidate != base and not candidate.startswith(base.rstrip("/") + "/"):
        raise ValueError("Path is outside the workspace")
    return candidate


__all__ = [
    "CommandResult",
    "MAX_TOOL_OUTPUT",
    "Sandbox",
    "SandboxEntry",
    "SandboxProvider",
    "SandboxUnavailable",
    "resolve_workspace_path",
]
