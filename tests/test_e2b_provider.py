from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from runlet.e2b_sandbox import E2BSandboxProvider
from runlet.sandbox import SandboxUnavailable


@dataclass
class FakeInfo:
    name: str
    path: str
    type: str


class FakeExit(Exception):
    def __init__(self) -> None:
        super().__init__("exit")
        self.exit_code = 2
        self.stdout = "partial out"
        self.stderr = "command failed"


class FakeCommands:
    def __init__(self, sandbox: "FakeSandbox") -> None:
        self.sandbox = sandbox

    async def run(self, cmd: str, **kwargs: Any) -> Any:
        self.sandbox.commands_seen.append((cmd, kwargs))
        if "fail" in cmd:
            raise FakeExit()
        return type("Result", (), {"exit_code": 0, "stdout": f"ran: {cmd}", "stderr": ""})()


class FakeFiles:
    def __init__(self, sandbox: "FakeSandbox") -> None:
        self.sandbox = sandbox

    async def make_dir(self, path: str) -> None:
        self.sandbox.dirs.add(path)

    async def write(self, path: str, data: Any) -> None:
        self.sandbox.files_store[path] = data.encode() if isinstance(data, str) else bytes(data)

    async def read(self, path: str, format: str = "text") -> Any:
        if path not in self.sandbox.files_store:
            raise FileNotFoundError(path)
        return self.sandbox.files_store[path]

    async def list(self, path: str, depth: int = 1) -> list[FakeInfo]:
        return [FakeInfo(name="a.txt", path=f"{path}/a.txt", type="file")]

    async def get_info(self, path: str) -> Any:
        return type("Entry", (), {"type": "dir" if path.endswith("/dir") else "file"})()

    async def exists(self, path: str) -> bool:
        return path in self.sandbox.files_store


class FakeSandbox:
    created: list[dict[str, Any]] = []
    connected: list[tuple[str, dict[str, Any]]] = []

    def __init__(self, sandbox_id: str = "sbx-1") -> None:
        self.sandbox_id = sandbox_id
        self.files_store: dict[str, bytes] = {}
        self.dirs: set[str] = set()
        self.commands_seen: list[tuple[str, dict[str, Any]]] = []
        self.files = FakeFiles(self)
        self.commands = FakeCommands(self)
        self.killed = False
        self.paused = False

    @classmethod
    async def create(cls, **kwargs: Any) -> "FakeSandbox":
        cls.created.append(kwargs)
        return cls("sbx-created")

    @classmethod
    async def connect(cls, sandbox_id: str, **kwargs: Any) -> "FakeSandbox":
        cls.connected.append((sandbox_id, kwargs))
        return cls(sandbox_id)

    async def kill(self) -> None:
        self.killed = True

    async def pause(self) -> None:
        self.paused = True


class FakeSdk:
    AsyncSandbox = FakeSandbox


@pytest.fixture(autouse=True)
def _reset_fake_sdk():
    FakeSandbox.created.clear()
    FakeSandbox.connected.clear()


async def test_create_connect_and_operations():
    provider = E2BSandboxProvider(
        template="base",
        timeout=600,
        working_dir="/home/user/workspace",
        api_key="key-1",
        envs={"A": "1"},
        sdk=FakeSdk,
    )
    sandbox = await provider.create(conversation_id="conv-1", metadata={"conversation_id": "conv-1"})
    assert sandbox.id == "sbx-created"
    assert sandbox.working_dir == "/home/user/workspace"
    created = FakeSandbox.created[-1]
    assert created["template"] == "base"
    assert created["timeout"] == 600
    assert created["api_key"] == "key-1"
    assert created["envs"] == {"A": "1"}
    assert created["metadata"]["conversation_id"] == "conv-1"
    # The working directory is created at start.
    assert "/home/user/workspace" in sandbox._sbx.dirs

    await sandbox.write("/home/user/workspace/a.txt", "hello")
    assert await sandbox.read("/home/user/workspace/a.txt") == b"hello"
    with pytest.raises(IsADirectoryError):
        await sandbox.read("/home/user/workspace/dir")
    entries = await sandbox.list("/home/user/workspace")
    assert [entry.name for entry in entries] == ["a.txt"]
    assert await sandbox.exists("/home/user/workspace/a.txt") is True

    result = await sandbox.run("echo hi", timeout=30)
    assert result.exit_code == 0
    assert result.stdout == "ran: echo hi"
    assert sandbox._sbx.commands_seen[-1][1]["cwd"] == "/home/user/workspace"
    assert sandbox._sbx.commands_seen[-1][1]["timeout"] == 30.0

    failed = await sandbox.run("fail now")
    assert failed.exit_code == 2
    assert failed.stdout == "partial out"
    assert failed.stderr == "command failed"

    await sandbox.close()
    assert sandbox._sbx.killed is True

    reconnected = await provider.connect("sbx-created")
    assert reconnected.id == "sbx-created"
    assert FakeSandbox.connected[-1] == (
        "sbx-created",
        {"timeout": 600, "api_key": "key-1"},
    )


async def test_pause_on_close_pauses_instead_of_killing():
    provider = E2BSandboxProvider(sdk=FakeSdk, pause_on_close=True)
    sandbox = await provider.create(conversation_id="conv-1")
    await sandbox.close()
    assert sandbox._sbx.paused is True
    assert sandbox._sbx.killed is False


async def test_missing_e2b_package_is_a_clear_error(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "e2b":
            raise ImportError("no e2b")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    provider = E2BSandboxProvider()
    with pytest.raises(SandboxUnavailable, match="e2b"):
        await provider.create(conversation_id="conv-1")
