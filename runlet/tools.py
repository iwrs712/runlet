"""Tool contracts, the canonical registry and small authoring helpers.

A tool is one JSON Schema contract sent to the model and enforced before the
provider runs. Providers receive only validated arguments. ``pydantic`` models
can be passed as ``args_model`` to generate the schema; plain JSON Schema and
zero-argument tools work too.

This mirrors the production kernel's boundary: the registry composes providers
deterministically, validates with the same schema the model saw, and turns any
provider failure into a normal failed :class:`ToolResult` so the loop never
loses a tool lifecycle.
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from jsonschema import Draft202012Validator

from .control import ControlFlow, TurnCancelled

EventCallback = Callable[[dict[str, Any]], Awaitable[None]]


@dataclass(frozen=True)
class ToolCall:
    """A validated model request to execute one visible tool."""

    id: str
    name: str
    arguments: Mapping[str, Any]


@dataclass
class ToolContext:
    """Identity and cancellation boundary passed to every provider call."""

    conversation_id: str
    turn_id: str = ""
    working_dir: str = "/workspace"
    tool_call_id: str | None = None
    signal: Any | None = None
    #: The conversation's sandbox, attached once preparation finished.
    sandbox: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def is_cancelled(self) -> bool:
        signal = self.signal
        return bool(signal is not None and callable(getattr(signal, "is_set", None)) and signal.is_set())

    def with_call(self, tool_call_id: str | None) -> "ToolContext":
        return replace(self, tool_call_id=tool_call_id)


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """Provider-neutral tool descriptor."""

    name: str
    description: str
    input_schema: Mapping[str, Any]
    provider: str = "core"
    read_only: bool = False
    strict: bool = True

    def as_openai(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": copy.deepcopy(dict(self.input_schema)),
                "strict": self.strict,
            },
        }


@dataclass(frozen=True, slots=True)
class ToolResult:
    """Structured result returned to the agent loop."""

    content: str | list[dict[str, Any]]
    details: Mapping[str, Any] = field(default_factory=dict)
    is_error: bool = False
    error_type: str | None = None
    defer_completion: bool = False

    def as_dict(self) -> dict[str, Any]:
        content: str | list[dict[str, Any]] = self.content
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        return {
            "content": content,
            "details": copy.deepcopy(dict(self.details)),
            **({"is_error": True} if self.is_error else {}),
            **({"error_type": self.error_type} if self.error_type else {}),
        }

    def as_model_message(self) -> str:
        """The tool message the model reads: its text, plus the error contract."""

        content = self.content
        if isinstance(content, str):
            text = content
        else:
            text = "".join(
                str(item.get("text") or "")
                for item in content
                if isinstance(item, Mapping) and str(item.get("type") or "text") == "text"
            )
        payload: dict[str, Any] = {"content": text}
        if self.is_error:
            payload["is_error"] = True
            payload["error_type"] = self.error_type or "tool_error"
        return json.dumps(payload, ensure_ascii=False)


def result_from_value(value: Any) -> ToolResult:
    """Normalize whatever a provider returned into a ToolResult."""

    if isinstance(value, ToolResult):
        return value
    if isinstance(value, Mapping):
        content = value.get("content")
        if isinstance(content, str):
            content_value: str | list[dict[str, Any]] = content
        elif isinstance(content, list):
            content_value = content
        else:
            content_value = json.dumps(_plain(value), ensure_ascii=False)
        details = value.get("details") if isinstance(value.get("details"), Mapping) else {}
        is_error = bool(value.get("is_error") or value.get("isError") or value.get("error"))
        return ToolResult(
            content=content_value,
            details=details,
            is_error=is_error,
            error_type=str(value.get("error_type")) if value.get("error_type") else None,
        )
    if isinstance(value, str):
        return ToolResult(content=value)
    if value is None:
        return ToolResult(content="")
    return ToolResult(content=json.dumps(_plain(value), ensure_ascii=False))


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(child) for child in value]
    return value


class ToolProvider(Protocol):
    provider_id: str

    async def definitions(self, context: ToolContext) -> Sequence[ToolDefinition]: ...

    async def execute(self, name: str, arguments: Mapping[str, Any], context: ToolContext) -> ToolResult: ...

    async def close(self) -> None: ...


class BaseToolProvider:
    """Convenience base for providers with no shutdown work."""

    provider_id = "provider"

    async def close(self) -> None:
        return None

    async def continuation_required(self, _context: ToolContext) -> bool:
        """Whether the loop must request another model decision."""

        return False


def _coerce_model_values(schema: Mapping[str, Any], value: Any) -> Any:
    """Normalize harmless scalar coercions before strict schema validation."""

    alternatives = schema.get("anyOf") or schema.get("oneOf")
    if isinstance(alternatives, list):
        for branch in alternatives:
            if not isinstance(branch, Mapping):
                continue
            candidate = _coerce_model_values(branch, value)
            if Draft202012Validator(branch).is_valid(candidate):
                return candidate

    schema_type = schema.get("type")
    if isinstance(value, str) and schema_type in {"integer", "number", "boolean"}:
        stripped = value.strip()
        if schema_type == "integer" and stripped and stripped.lstrip("+-").isdigit():
            return int(stripped)
        if schema_type == "number":
            try:
                return float(stripped)
            except ValueError:
                pass
        if schema_type == "boolean" and stripped.lower() in {"true", "false"}:
            return stripped.lower() == "true"

    if isinstance(value, Mapping) and schema_type == "object":
        properties = schema.get("properties")
        if isinstance(properties, Mapping):
            return {
                key: _coerce_model_values(properties[key], child)
                if key in properties and isinstance(properties[key], Mapping)
                else child
                for key, child in value.items()
            }
    if isinstance(value, list) and schema_type == "array" and isinstance(schema.get("items"), Mapping):
        item_schema = schema["items"]
        return [_coerce_model_values(item_schema, child) for child in value]
    return value


async def _await_with_cancellation(awaitable: Awaitable[Any], signal: Any | None) -> Any:
    if signal is None or not callable(getattr(signal, "wait", None)):
        return await awaitable
    if callable(getattr(signal, "is_set", None)) and signal.is_set():
        if inspect.iscoroutine(awaitable):
            awaitable.close()
        raise TurnCancelled("tool execution cancelled")
    operation = asyncio.ensure_future(awaitable)
    cancellation = asyncio.ensure_future(signal.wait())
    done, _pending = await asyncio.wait({operation, cancellation}, return_when=asyncio.FIRST_COMPLETED)
    if cancellation in done and signal.is_set():
        operation.cancel()
        await asyncio.gather(operation, return_exceptions=True)
        raise TurnCancelled("tool execution cancelled")
    cancellation.cancel()
    await asyncio.gather(cancellation, return_exceptions=True)
    return await operation


class ToolRegistry:
    """Compose providers into a deterministic, per-turn tool catalog."""

    def __init__(self, providers: Sequence[ToolProvider] = ()) -> None:
        self.providers = tuple(providers)
        self._snapshot: tuple[ToolDefinition, ...] = ()
        self._by_name: dict[str, ToolProvider] = {}
        self._validators: dict[str, Draft202012Validator] = {}

    async def snapshot(self, context: ToolContext) -> tuple[ToolDefinition, ...]:
        definitions: list[ToolDefinition] = []
        owners: dict[str, str] = {}
        by_name: dict[str, ToolProvider] = {}
        for provider in self.providers:
            provider_id = str(getattr(provider, "provider_id", type(provider).__name__))
            for definition in await provider.definitions(context):
                Draft202012Validator.check_schema(_plain(definition.input_schema))
                owner = owners.get(definition.name)
                if owner is not None:
                    raise ValueError(
                        f"Duplicate tool name {definition.name!r} exposed by {owner!r} and {provider_id!r}"
                    )
                owners[definition.name] = provider_id
                by_name[definition.name] = provider
                definitions.append(definition)
        definitions.sort(key=lambda item: item.name)
        self._snapshot = tuple(definitions)
        self._by_name = {definition.name: by_name[definition.name] for definition in self._snapshot}
        self._validators = {
            definition.name: Draft202012Validator(_plain(definition.input_schema))
            for definition in self._snapshot
        }
        return self._snapshot

    @property
    def definitions(self) -> list[dict[str, Any]]:
        return [definition.as_openai() for definition in self._snapshot]

    @property
    def snapshot_definitions(self) -> tuple[ToolDefinition, ...]:
        return self._snapshot

    def validate(
        self, name: str, arguments: Mapping[str, Any]
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        provider = self._by_name.get(name)
        if provider is None:
            return None, {
                "error": f"Unsupported tool: {name}",
                "error_type": "unknown_tool",
                "validation_errors": [],
                "is_error": True,
            }
        validator = self._validators.get(name)
        if validator is None:
            return None, {
                "error": f"Tool {name!r} has not been snapshotted",
                "error_type": "schema_validation_error",
                "validation_errors": [],
                "is_error": True,
            }
        prepare = getattr(provider, "prepare", None)
        if callable(prepare):
            prepared = prepare(name, dict(arguments))
            if not isinstance(prepared, Mapping):
                return None, {
                    "error": f"Invalid arguments for tool {name}",
                    "error_type": "schema_validation_error",
                    "validation_errors": [{"field": "$", "message": "arguments must be an object"}],
                    "is_error": True,
                }
            arguments = prepared
        normalized = _coerce_model_values(validator.schema, arguments)
        errors = sorted(
            validator.iter_errors(normalized), key=lambda error: tuple(str(part) for part in error.path)
        )
        if errors:
            validation_errors: list[dict[str, Any]] = []
            for error in errors:
                path = ".".join(str(part) for part in error.path)
                if error.validator == "required" and isinstance(error.instance, Mapping):
                    required = error.validator_value if isinstance(error.validator_value, list) else []
                    for field_name in required:
                        if field_name not in error.instance:
                            validation_errors.append(
                                {
                                    "field": f"{path}.{field_name}" if path else str(field_name),
                                    "message": "Field required",
                                    "type": "missing",
                                    "validator": "required",
                                }
                            )
                    continue
                validation_errors.append(
                    {
                        "field": path or "$",
                        "message": error.message,
                        "validator": error.validator,
                        "validator_value": _plain(error.validator_value),
                    }
                )
            return None, {
                "error": f"Invalid arguments for tool {name}",
                "error_type": "schema_validation_error",
                "validation_errors": validation_errors,
                "is_error": True,
            }
        check = getattr(provider, "validate", None)
        if callable(check):
            result = check(name, dict(normalized))
            if not isinstance(result, tuple) or len(result) != 2:
                raise TypeError("Provider validate() must return (arguments, error)")
            validated, error = result
            return validated, error
        return dict(normalized), None

    async def continuation_required(self, context: ToolContext) -> bool:
        for provider in self.providers:
            check = getattr(provider, "continuation_required", None)
            if check is not None and await check(context):
                return True
        return False

    async def diagnostics(self, context: ToolContext) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for provider in self.providers:
            diagnostics = getattr(provider, "diagnostics", None)
            if diagnostics is None:
                continue
            value = await diagnostics(context)
            provider_id = str(getattr(provider, "provider_id", type(provider).__name__))
            if isinstance(value, Mapping):
                result[provider_id] = dict(value)
        return result

    async def call(
        self, name: str, arguments: Mapping[str, Any], context: ToolContext
    ) -> ToolResult:
        provider = self._by_name.get(name)
        if provider is None:
            return ToolResult(
                content=f"Unsupported tool: {name}",
                details={"tool_name": name},
                is_error=True,
                error_type="unknown_tool",
            )
        if context.is_cancelled():
            raise TurnCancelled("tool execution cancelled")
        provider_id = str(getattr(provider, "provider_id", type(provider).__name__))
        try:
            result = await _await_with_cancellation(
                provider.execute(name, arguments, context), context.signal
            )
        except (ControlFlow, asyncio.CancelledError):
            raise
        except Exception as exc:  # provider boundary normalizes failures
            return ToolResult(
                content=f"Tool {name} failed: {exc}",
                details={"provider": provider_id, "exception": type(exc).__name__},
                is_error=True,
                error_type="provider_error",
            )
        return result_from_value(result)

    async def close(self) -> None:
        for provider in reversed(self.providers):
            close = getattr(provider, "close", None)
            if close is not None:
                await close()


# -- Ergonomic authoring ---------------------------------------------------



def schema_from_pydantic(model: Any) -> dict[str, Any]:
    """A pydantic model's JSON Schema with local $defs inlined.

    Inlining keeps ``parameters`` self-contained for providers that do not
    resolve ``$ref`` in function schemas.
    """

    raw = copy.deepcopy(model.model_json_schema())
    definitions = raw.pop("$defs", {})

    def resolve(node: Any) -> Any:
        if isinstance(node, Mapping):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/$defs/"):
                target = copy.deepcopy(definitions.get(ref.split("/")[-1], {}))
                target.update({key: resolve(value) for key, value in node.items() if key != "$ref"})
                return resolve(target)
            return {key: resolve(value) for key, value in node.items()}
        if isinstance(node, list):
            return [resolve(item) for item in node]
        return node

    resolved = resolve(raw)
    resolved.setdefault("additionalProperties", False)
    return resolved


@dataclass
class Tool:
    """A function-backed tool definition and handler."""

    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[[dict[str, Any], ToolContext], Awaitable[Any] | Any]
    read_only: bool = False
    strict: bool = True

    def definition(self, provider: str = "functions") -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            input_schema=self.input_schema,
            provider=provider,
            read_only=self.read_only,
            strict=self.strict,
        )


def tool(
    func: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    args_model: Any | None = None,
    input_schema: Mapping[str, Any] | None = None,
    read_only: bool = False,
    strict: bool = True,
) -> Any:
    """Decorate a function ``fn(arguments: dict, context) -> result`` as a Tool."""

    def decorate(fn: Callable[..., Any]) -> Tool:
        schema: dict[str, Any]
        if input_schema is not None:
            schema = copy.deepcopy(dict(input_schema))
        elif args_model is not None:
            schema = schema_from_pydantic(args_model)
        else:
            schema = {"type": "object", "properties": {}, "additionalProperties": False}
        tool_name = name or fn.__name__
        tool_description = description or (inspect.getdoc(fn) or "").strip()

        async def handler(arguments: dict[str, Any], context: ToolContext) -> Any:
            values = dict(arguments)
            if args_model is not None:
                model = args_model.model_validate(values)
                values = model.model_dump()
            outcome = fn(values, context)
            if inspect.isawaitable(outcome):
                outcome = await outcome
            return outcome

        async def async_handler(arguments: dict[str, Any], context: ToolContext) -> Any:
            return await handler(arguments, context)

        return Tool(
            name=tool_name,
            description=tool_description,
            input_schema=schema,
            handler=async_handler,
            read_only=read_only,
            strict=strict,
        )

    if func is not None:
        return decorate(func)
    return decorate


class FunctionToolProvider(BaseToolProvider):
    """A provider exposing a list of :class:`Tool` objects."""

    def __init__(self, tools: Sequence[Tool], *, provider_id: str = "functions") -> None:
        self.provider_id = provider_id
        self._tools = {item.name: item for item in tools}

    async def definitions(self, context: ToolContext) -> Sequence[ToolDefinition]:
        return tuple(item.definition(self.provider_id) for item in self._tools.values())

    async def execute(
        self, name: str, arguments: Mapping[str, Any], context: ToolContext
    ) -> ToolResult:
        item = self._tools.get(name)
        if item is None:
            return ToolResult(
                content=f"Unsupported tool: {name}", is_error=True, error_type="unknown_tool"
            )
        value = item.handler(dict(arguments), context)
        if inspect.isawaitable(value):
            value = await value
        return result_from_value(value)


__all__ = [
    "BaseToolProvider",
    "EventCallback",
    "FunctionToolProvider",
    "Tool",
    "ToolCall",
    "ToolContext",
    "ToolDefinition",
    "ToolProvider",
    "ToolRegistry",
    "ToolResult",
    "result_from_value",
    "schema_from_pydantic",
    "tool",
]
