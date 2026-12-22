"""E2B sandbox provider built on the official ``e2b`` Python SDK.

Install the extra with ``pip install runlet[e2b]`` (or ``uv add
runlet[e2b]``) and set ``E2B_API_KEY``. The SDK is imported lazily, so the
package works without it (the local provider is the default for development).

One sandbox is created per conversation and its id is stored in the
conversation's metadata by the kernel; later turns (and a recovery after a
process restart) reconnect with ``AsyncSandbox.connect``. Calls are made
through ``commands.run`` and the ``files`` API; paths are logical absolute
paths inside the sandbox's filesystem (``/home/user/workspace`` by default).
"""

from __future__ import annotations

import posixpath
from collections.abc import Mapping
from typing import Any

from ...ports.sandbox import CommandResult, SandboxEntry, SandboxUnavailable


class E2BSandbox:
    """Thin adapter over one ``e2b.AsyncSandbox``."""

    def __init__(
        self,
        sdk_sandbox: Any,
        *,
        sandbox_id: str,
        working_dir: str,
        pause_on_close: bool = False,
    ) -> None:
        self._sbx = sdk_sandbox
        self.id = sandbox_id
        self.working_dir = working_dir
        self.pause_on_close = pause_on_close

    async def run(
        self,
        command: str,
        *,
        cwd: str | None = None,
        timeout: float | None = None,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        kwargs: dict[str, Any] = {
            "cwd": cwd or self.working_dir,
            "timeout": float(timeout) if timeout is not None else 60.0,
        }
        if env:
            kwargs["envs"] = dict(env)
        try:
            result = await self._sbx.commands.run(command, **kwargs)
        except Exception as exc:
            # e2b raises CommandExitException for a non-zero exit code; it
            # carries the same stdout/stderr/exit_code as a CommandResult.
            if hasattr(exc, "exit_code"):
                return CommandResult(
                    exit_code=int(getattr(exc, "exit_code") or -1),
                    stdout=str(getattr(exc, "stdout", "") or ""),
                    stderr=str(getattr(exc, "stderr", "") or ""),
                )
            raise SandboxUnavailable(f"sandbox command failed: {exc}") from exc
        return CommandResult(
            exit_code=int(getattr(result, "exit_code", -1) or 0),
            stdout=str(getattr(result, "stdout", "") or ""),
            stderr=str(getattr(result, "stderr", "") or ""),
        )

    async def read(self, path: str) -> bytes:
        info = None
        get_info = getattr(self._sbx.files, "get_info", None)
        if callable(get_info):
            try:
                info = await get_info(path)
            except Exception:
                info = None
        info_type = getattr(info, "type", None)
        info_type = getattr(info_type, "value", info_type)
        if info_type is not None and str(info_type).lower() in {"dir", "directory", "filetype.dir"}:
            raise IsADirectoryError(path)
        data = await self._sbx.files.read(path, format="bytes")
        if isinstance(data, bytes):
            return data
        if isinstance(data, bytearray):
            return bytes(data)
        return str(data).encode()

    async def write(self, path: str, content: bytes | str) -> None:
        parent = posixpath.dirname(path)
        if parent:
            try:
                await self._sbx.files.make_dir(parent)
            except Exception:
                # Already exists, or the implementation creates parents itself.
                pass
        data = content if isinstance(content, bytes) else content
        await self._sbx.files.write(path, data)

    async def list(self, path: str) -> list[SandboxEntry]:
        raw_entries = await self._sbx.files.list(path, depth=1)
        entries: list[SandboxEntry] = []
        for item in raw_entries or []:
            if isinstance(item, Mapping):
                name = str(item.get("name") or "")
                entry_path = str(item.get("path") or posixpath.join(path, name))
                raw_type = item.get("type")
            else:
                name = str(getattr(item, "name", "") or "")
                entry_path = str(getattr(item, "path", "") or posixpath.join(path, name))
                raw_type = getattr(item, "type", None)
            raw_type = getattr(raw_type, "value", raw_type)
            entries.append(
                SandboxEntry(
                    name=name,
                    path=entry_path,
                    is_dir=str(raw_type).lower() in {"dir", "directory"},
                )
            )
        return sorted(entries, key=lambda entry: entry.name)

    async def exists(self, path: str) -> bool:
        try:
            return bool(await self._sbx.files.exists(path))
        except Exception:
            return False

    async def make_dir(self, path: str) -> None:
        try:
            await self._sbx.files.make_dir(path)
        except Exception:
            pass

    async def pause(self) -> None:
        pause = getattr(self._sbx, "pause", None) or getattr(self._sbx, "beta_pause", None)
        if callable(pause):
            await pause()

    async def close(self) -> None:
        if self.pause_on_close:
            try:
                await self.pause()
                return
            except Exception:
                pass
        await self._sbx.kill()


class E2BSandboxProvider:
    """Create or reconnect to E2B sandboxes; one per conversation."""

    def __init__(
        self,
        *,
        template: str | None = None,
        timeout: int = 1800,
        working_dir: str = "/home/user/workspace",
        api_key: str | None = None,
        domain: str | None = None,
        api_url: str | None = None,
        envs: Mapping[str, str] | None = None,
        pause_on_close: bool = False,
        sdk: Any | None = None,
    ) -> None:
        self.template = template
        self.timeout = int(timeout)
        self.working_dir = working_dir
        self.default_working_dir = working_dir
        self.api_key = api_key
        self.domain = domain
        self.api_url = api_url
        self.envs = dict(envs or {})
        self.pause_on_close = pause_on_close
        #: Tests inject a fake SDK module; production imports e2b lazily.
        self._sdk = sdk

    def _sandbox_class(self) -> Any:
        if self._sdk is not None:
            return getattr(self._sdk, "AsyncSandbox", self._sdk)
        try:
            from e2b import AsyncSandbox  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - exercised only without the extra
            raise SandboxUnavailable(
                "the e2b package is not installed; install runlet[e2b]"
            ) from exc
        return AsyncSandbox

    def _connection_opts(self) -> dict[str, Any]:
        opts: dict[str, Any] = {}
        if self.api_key is not None:
            opts["api_key"] = self.api_key
        if self.domain is not None:
            opts["domain"] = self.domain
        if self.api_url is not None:
            opts["api_url"] = self.api_url
        return opts

    async def create(
        self, *, conversation_id: str, metadata: Mapping[str, str] | None = None
    ) -> E2BSandbox:
        cls = self._sandbox_class()
        create_kwargs: dict[str, Any] = {"template": self.template, "timeout": self.timeout}
        create_kwargs.update(self._connection_opts())
        meta = {str(key): str(value) for key, value in dict(metadata or {}).items()}
        meta.setdefault("conversation_id", str(conversation_id))
        create_kwargs["metadata"] = meta
        if self.envs:
            create_kwargs["envs"] = dict(self.envs)
        sandbox = await cls.create(**create_kwargs)
        sandbox_id = str(getattr(sandbox, "sandbox_id", "") or getattr(sandbox, "id", "") or "")
        adapter = E2BSandbox(
            sandbox,
            sandbox_id=sandbox_id,
            working_dir=self.working_dir,
            pause_on_close=self.pause_on_close,
        )
        await adapter.make_dir(self.working_dir)
        return adapter

    async def connect(self, sandbox_id: str) -> E2BSandbox:
        cls = self._sandbox_class()
        connect = getattr(cls, "connect", None)
        if not callable(connect):
            raise SandboxUnavailable("the e2b SDK does not support reconnecting")
        sandbox = await connect(sandbox_id, timeout=self.timeout, **self._connection_opts())
        return E2BSandbox(
            sandbox,
            sandbox_id=sandbox_id,
            working_dir=self.working_dir,
            pause_on_close=self.pause_on_close,
        )


__all__ = ["E2BSandbox", "E2BSandboxProvider"]
