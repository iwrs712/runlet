"""Local directory sandbox provider for development and tests."""

from __future__ import annotations

import asyncio
import os
import posixpath
import signal
import tempfile
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ...ports.sandbox import (
    CommandResult,
    SandboxEntry,
    SandboxUnavailable,
    resolve_workspace_path,
)


class LocalSandbox:
    """A workspace directory on this machine with the same logical paths."""

    def __init__(self, sandbox_id: str, root: Path, *, working_dir: str = "/workspace") -> None:
        self.id = sandbox_id
        self.root = Path(root)
        self.working_dir = working_dir

    def _actual(self, logical_path: str) -> Path:
        normalized = resolve_workspace_path(logical_path, self.working_dir)
        relative = posixpath.relpath(normalized, self.working_dir)
        if relative == ".":
            return self.root
        actual = (self.root / relative).resolve()
        root_resolved = self.root.resolve()
        if actual != root_resolved and root_resolved not in actual.parents:
            raise ValueError("Path is outside the workspace")
        return actual

    def _logical(self, actual: Path) -> str:
        relative = actual.resolve().relative_to(self.root.resolve()).as_posix()
        return self.working_dir if relative == "." else posixpath.join(self.working_dir, relative)

    async def run(
        self,
        command: str,
        *,
        cwd: str | None = None,
        timeout: float | None = None,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        actual_cwd = self._actual(cwd or self.working_dir)
        actual_cwd.mkdir(parents=True, exist_ok=True)
        process = await asyncio.create_subprocess_shell(
            command,
            cwd=str(actual_cwd),
            env={**os.environ, **dict(env or {})},
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout)
        except asyncio.CancelledError:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                process.kill()
            await asyncio.gather(process.communicate(), return_exceptions=True)
            raise
        except (asyncio.TimeoutError, TimeoutError):
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                process.kill()
            stdout, stderr = await process.communicate()
            return CommandResult(
                exit_code=-1,
                stdout=stdout.decode(errors="replace"),
                stderr="process timed out",
                timed_out=True,
            )
        return CommandResult(
            exit_code=int(process.returncode if process.returncode is not None else -1),
            stdout=stdout.decode(errors="replace"),
            stderr=stderr.decode(errors="replace"),
        )

    async def read(self, path: str) -> bytes:
        actual = self._actual(path)

        def _read() -> bytes:
            if actual.is_dir():
                raise IsADirectoryError(str(actual))
            return actual.read_bytes()

        return await asyncio.to_thread(_read)

    async def write(self, path: str, content: bytes | str) -> None:
        actual = self._actual(path)
        data = content.encode() if isinstance(content, str) else bytes(content)

        def _write() -> None:
            actual.parent.mkdir(parents=True, exist_ok=True)
            actual.write_bytes(data)

        await asyncio.to_thread(_write)

    async def list(self, path: str) -> list[SandboxEntry]:
        actual = self._actual(path)

        def _list() -> list[SandboxEntry]:
            entries = []
            for item in sorted(actual.iterdir(), key=lambda entry: entry.name):
                entries.append(
                    SandboxEntry(
                        name=item.name,
                        path=self._logical(item),
                        is_dir=item.is_dir(),
                    )
                )
            return entries

        return await asyncio.to_thread(_list)

    async def exists(self, path: str) -> bool:
        try:
            actual = self._actual(path)
        except ValueError:
            return False
        return await asyncio.to_thread(actual.exists)

    async def make_dir(self, path: str) -> None:
        actual = self._actual(path)
        await asyncio.to_thread(actual.mkdir, parents=True, exist_ok=True)

    async def close(self) -> None:
        return None


class LocalSandboxProvider:
    """Create one workspace directory per conversation (optionally under ``root_dir``)."""

    default_working_dir = "/workspace"

    def __init__(self, root_dir: str | Path | None = None, *, working_dir: str = "/workspace") -> None:
        self.working_dir = working_dir
        self.default_working_dir = working_dir
        self._persistent = root_dir is not None
        self._base = Path(root_dir) if root_dir is not None else Path(tempfile.mkdtemp(prefix="runlet-"))
        self._base.mkdir(parents=True, exist_ok=True)
        self._sandboxes: dict[str, LocalSandbox] = {}

    @property
    def base_dir(self) -> Path:
        return self._base

    async def create(
        self, *, conversation_id: str, metadata: Mapping[str, str] | None = None
    ) -> LocalSandbox:
        if self._persistent:
            sandbox_id = f"local:{conversation_id}"
            root = self._base / conversation_id
        else:
            sandbox_id = f"local:{uuid.uuid4().hex[:12]}"
            root = self._base / sandbox_id.split(":", 1)[1]
        root.mkdir(parents=True, exist_ok=True)
        sandbox = LocalSandbox(sandbox_id, root, working_dir=self.working_dir)
        self._sandboxes[sandbox_id] = sandbox
        return sandbox

    async def connect(self, sandbox_id: str) -> LocalSandbox:
        existing = self._sandboxes.get(sandbox_id)
        if existing is not None:
            return existing
        if self._persistent and sandbox_id.startswith("local:"):
            name = sandbox_id.split(":", 1)[1]
            root = self._base / name
            root.mkdir(parents=True, exist_ok=True)
            sandbox = LocalSandbox(sandbox_id, root, working_dir=self.working_dir)
            self._sandboxes[sandbox_id] = sandbox
            return sandbox
        raise SandboxUnavailable(f"unknown local sandbox {sandbox_id!r}")


__all__ = ["LocalSandbox", "LocalSandboxProvider"]
