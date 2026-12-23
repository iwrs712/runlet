"""Architecture guards: the dependency direction between layers stays one-way.

    core -> (nothing outward)      pure domain contracts and the loop state machine
    ports -> core                  interfaces, records and errors
    tools -> core, ports           registry, executor, providers
    adapters -> core, ports        (http may also import runtime)
    runtime -> core, ports, tools, adapters (composition root)
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Iterator

PACKAGE = Path(__file__).resolve().parent.parent / "runlet"


def _module_path(path: Path) -> tuple[str, ...]:
    return path.relative_to(PACKAGE.parent).with_suffix("").parts


def _imports(path: Path) -> Iterator[tuple[int, str]]:
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            yield node.level, node.module or ""
        elif isinstance(node, ast.Import):
            for alias in node.names:
                yield 0, alias.name


def _resolved_imports(path: Path) -> set[str]:
    parts = _module_path(path)
    package = parts[:-1]
    result: set[str] = set()
    for level, module in _imports(path):
        if level == 0:
            target = module
        else:
            base = list(package[: len(package) - (level - 1)])
            if module:
                base.extend(module.split("."))
            target = ".".join(base)
        if target.startswith("runlet"):
            result.add(target)
    return result


def _modules(layer: str) -> list[Path]:
    return sorted((PACKAGE / layer).rglob("*.py"))


def test_core_depends_only_on_core():
    for path in _modules("core"):
        targets = _resolved_imports(path)
        wrong = {t for t in targets if not t.startswith("runlet.core")}
        assert not wrong, f"{path.relative_to(PACKAGE)} imports outward: {wrong}"


def test_ports_depend_only_on_core_and_ports():
    allowed = ("runlet.core", "runlet.ports")
    for path in _modules("ports"):
        targets = _resolved_imports(path)
        wrong = {t for t in targets if not t.startswith(allowed)}
        assert not wrong, f"{path.relative_to(PACKAGE)} imports outward: {wrong}"


def test_tools_depend_only_on_core_ports_and_tools():
    allowed = ("runlet.core", "runlet.ports", "runlet.tools")
    for path in _modules("tools"):
        targets = _resolved_imports(path)
        wrong = {t for t in targets if not t.startswith(allowed)}
        assert not wrong, f"{path.relative_to(PACKAGE)} imports upward: {wrong}"


def test_adapters_depend_only_on_inward_layers():
    for path in _modules("adapters"):
        targets = _resolved_imports(path)
        allowed = ("runlet.core", "runlet.ports", "runlet.adapters")
        if "adapters/http" in path.as_posix():
            allowed = allowed + ("runlet.runtime",)
        wrong = {t for t in targets if not t.startswith(allowed)}
        assert not wrong, f"{path.relative_to(PACKAGE)} imports outward: {wrong}"


def test_public_facade_exports_the_extension_points():
    import runlet

    for name in (
        "Runlet",
        "RunletConfig",
        "Hooks",
        "OpenAIChatClient",
        "ModelClient",
        "LocalSandboxProvider",
        "E2BSandboxProvider",
        "SandboxProvider",
        "ToolRegistry",
        "ToolProvider",
        "FunctionToolProvider",
        "tool",
        "EventBus",
        "InMemoryEventBus",
        "RedisEventBus",
        "RunletStore",
        "create_app",
        "suspend",
        "events",
        "Agent",
        "ModelSpec",
        "SandboxSpec",
        "TodoProvider",
        "MCPToolProvider",
        "MCPServerConfig",
        "create_otel_hooks",
        "create_langfuse_hooks",
        "combine_hooks",
        "BASIC_TOOLS",
        "BUILTIN_TOOLS",
    ):
        assert hasattr(runlet, name), f"runlet.{name} is missing from the public facade"
