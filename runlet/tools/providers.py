"""Human-in-the-loop tools: structured questions/fields and typed input."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from ..core.control import suspend
from ..core.tools import BaseToolProvider, ToolContext, ToolDefinition, ToolResult

ASK_USER_KIND = "ask_user"
MAX_QUESTIONS = 5
MAX_FIELDS = 10
MAX_OPTIONS = 10

_OPTION_SCHEMA: dict[str, Any] = {
    "oneOf": [
        {"type": "string", "minLength": 1},
        {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "label": {"type": "string", "minLength": 1, "description": "Short option text."},
                "description": {"type": "string", "description": "Optional explanation of this option."},
            },
            "required": ["label"],
        },
    ]
}

_QUESTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "question": {"type": "string", "minLength": 1, "description": "One question, in the user's language."},
        "header": {"type": "string", "description": "Short label for the question (optional)."},
        "key": {
            "type": "string",
            "description": "Stable key for the structured answer map (defaults to header or q1/q2...).",
        },
        "options": {
            "type": "array",
            "minItems": 1,
            "maxItems": MAX_OPTIONS,
            "items": _OPTION_SCHEMA,
            "description": "Preset choices; the user may still type a custom answer unless allow_custom is false.",
        },
        "multi_select": {"type": "boolean", "description": "Allow selecting more than one option."},
        "allow_custom": {"type": "boolean", "description": "Allow a typed answer beyond the options (default true)."},
        "required": {"type": "boolean", "description": "Whether an answer is required (default true)."},
    },
    "required": ["question"],
}

_FIELD_TYPES = ("str", "int", "float", "bool", "list", "dict")
_FIELD_TYPE_ALIASES = {
    "str": "str",
    "string": "str",
    "text": "str",
    "int": "int",
    "integer": "int",
    "float": "float",
    "number": "float",
    "bool": "bool",
    "boolean": "bool",
    "list": "list",
    "array": "list",
    "dict": "dict",
    "object": "dict",
}

_FIELD_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "name": {"type": "string", "minLength": 1, "description": "Field key in the structured answer map."},
        "type": {
            "type": "string",
            "enum": list(_FIELD_TYPES) + ["string", "integer", "number", "boolean", "array", "object", "text"],
            "description": "Value type the answer is coerced into (default str).",
        },
        "description": {"type": "string", "description": "What the user should enter."},
        "required": {"type": "boolean", "description": "Whether the field is required (default true)."},
        "default": {"description": "Value used when the field is omitted."},
        "options": {
            "type": "array",
            "minItems": 1,
            "maxItems": MAX_OPTIONS,
            "items": {"type": "string", "minLength": 1},
            "description": "Optional allowed values for the field.",
        },
    },
    "required": ["name"],
}

ASK_USER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "questions": {
            "type": "array",
            "description": "Questions to ask the user, in their language, in order.",
            "minItems": 1,
            "maxItems": MAX_QUESTIONS,
            "items": _QUESTION_SCHEMA,
        },
        "fields": {
            "type": "array",
            "description": "Typed structured fields to collect from the user as a form.",
            "minItems": 1,
            "maxItems": MAX_FIELDS,
            "items": _FIELD_SCHEMA,
        },
        # Legacy single-question shorthand.
        "question": {"type": "string", "description": "Shorthand for a single question."},
        "options": {"type": "array", "minItems": 1, "maxItems": MAX_OPTIONS, "items": _OPTION_SCHEMA},
        "multi_select": {"type": "boolean"},
        "allow_custom": {"type": "boolean"},
    },
}

ASK_USER_DESCRIPTION = (
    "Ask the human user clarifying questions and SUSPEND the current turn until they reply. "
    "Use `questions` for choice/feedback prompts (options with optional descriptions, "
    "multi_select, allow_custom) and `fields` for typed form fields (name, type: "
    "str/int/float/bool/list/dict, description, required, default, options). Ask several "
    "things in ONE call; the answers come back as a structured JSON object keyed by each "
    "question key / field name. Call this only when genuinely blocked and you cannot obtain "
    "or safely default the information. Never use it to greet, report progress or deliver a result."
)


def _invalid(message: str) -> ToolResult:
    return ToolResult(message, is_error=True, error_type="validation_error")


def _normalize_options(raw: Any, *, label: str) -> list[dict[str, str]] | ToolResult:
    if not isinstance(raw, (list, tuple)) or not raw:
        return _invalid(f"{label} must be a non-empty list")
    if len(raw) > MAX_OPTIONS:
        return _invalid(f"{label} supports at most {MAX_OPTIONS} options")
    options: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in raw:
        if isinstance(item, str):
            text = item.strip()
            if not text:
                return _invalid(f"{label} options must be non-empty")
            entry: dict[str, str] = {"label": text}
        elif isinstance(item, Mapping):
            text = str(item.get("label") or "").strip()
            if not text:
                return _invalid(f"each option in {label} needs a non-empty label")
            entry = {"label": text}
            description = item.get("description")
            if description is not None and str(description).strip():
                entry["description"] = str(description).strip()
        else:
            return _invalid(f"{label} options must be strings or {{label, description}} objects")
        if text in seen:
            return _invalid(f"duplicate option {text!r} in {label}")
        seen.add(text)
        options.append(entry)
    return options


def _parse_questions(arguments: Mapping[str, Any], default_allow_custom: bool) -> list[dict[str, Any]] | ToolResult:
    raw = arguments.get("questions")
    if raw is None and arguments.get("question") is not None:
        raw = [
            {
                "question": arguments.get("question"),
                "options": arguments.get("options"),
                "multi_select": arguments.get("multi_select"),
                "allow_custom": arguments.get("allow_custom"),
            }
        ]
    elif raw is not None and any(
        key in arguments for key in ("question", "options", "multi_select")
    ):
        return _invalid("ask_user takes either `questions` or `question`/`options`, not both")
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)) or not raw:
        return _invalid("ask_user `questions` must be a non-empty list")
    if len(raw) > MAX_QUESTIONS:
        return _invalid(f"ask_user supports at most {MAX_QUESTIONS} questions per call")
    questions: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, Mapping):
            return _invalid("each question must be an object")
        text = str(item.get("question") or "").strip()
        if not text:
            return _invalid("ask_user requires a non-empty question")
        options_raw = item.get("options")
        options: list[dict[str, str]] = []
        if options_raw is not None:
            normalized = _normalize_options(options_raw, label=f"question {index + 1}")
            if isinstance(normalized, ToolResult):
                return normalized
            options = normalized
        multi_select = bool(item.get("multi_select", False))
        if multi_select and not options:
            return _invalid(f"question {index + 1}: multi_select requires options")
        allow_custom = item.get("allow_custom")
        if allow_custom is None:
            allow_custom = default_allow_custom
        header = str(item.get("header") or "").strip()
        explicit_key = str(item.get("key") or "").strip()
        question: dict[str, Any] = {
            "question": text,
            "options": options,
            "multi_select": multi_select,
            "allow_custom": bool(allow_custom),
            "required": bool(item.get("required", True)),
            "type": "choice" if options else "str",
        }
        if header:
            question["header"] = header
        if explicit_key:
            question["key"] = explicit_key
        questions.append(question)
    return questions


def _parse_fields(arguments: Mapping[str, Any]) -> list[dict[str, Any]] | ToolResult:
    raw = arguments.get("fields")
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)) or not raw:
        return _invalid("ask_user `fields` must be a non-empty list")
    if len(raw) > MAX_FIELDS:
        return _invalid(f"ask_user supports at most {MAX_FIELDS} fields per call")
    fields: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, Mapping):
            return _invalid("each field must be an object")
        name = str(item.get("name") or "").strip()
        if not name:
            return _invalid(f"field {index + 1} needs a non-empty name")
        raw_type = str(item.get("type") or "str").strip().lower()
        type_name = _FIELD_TYPE_ALIASES.get(raw_type)
        if type_name is None:
            return _invalid(f"field {name!r} has unsupported type {raw_type!r}; use one of {', '.join(_FIELD_TYPES)}")
        field: dict[str, Any] = {
            "name": name,
            "type": type_name,
            "required": bool(item.get("required", True)),
        }
        description = item.get("description")
        if description is not None and str(description).strip():
            field["description"] = str(description).strip()
        if "default" in item and item.get("default") is not None:
            field["default"] = item.get("default")
        options = item.get("options")
        if options is not None:
            if not isinstance(options, (list, tuple)) or not options:
                return _invalid(f"field {name!r} options must be a non-empty list")
            labels = [str(option).strip() for option in options if str(option).strip()]
            if not labels or len(labels) > MAX_OPTIONS:
                return _invalid(f"field {name!r} supports 1-{MAX_OPTIONS} non-empty options")
            field["options"] = labels
        fields.append(field)
    return fields


def _parse_ask_user(arguments: Mapping[str, Any]) -> tuple[dict[str, Any] | None, ToolResult | None]:
    default_allow_custom = bool(arguments.get("allow_custom", True))
    questions = _parse_questions(arguments, default_allow_custom)
    if isinstance(questions, ToolResult):
        return None, questions
    fields = _parse_fields(arguments)
    if isinstance(fields, ToolResult):
        return None, fields
    if not questions and not fields:
        return None, _invalid("ask_user requires at least one question or field")
    used: set[str] = set()

    def unique(base: str) -> str:
        key = base
        counter = 2
        while key in used:
            key = f"{base}_{counter}"
            counter += 1
        used.add(key)
        return key

    total = len(questions) + len(fields)
    for index, question in enumerate(questions):
        explicit = str(question.pop("key", "") or "").strip()
        header = str(question.get("header") or "").strip()
        if explicit:
            base = explicit
        elif header:
            base = header
        elif total == 1:
            base = "answer"
        else:
            base = f"q{index + 1}"
        question["key"] = unique(base)
    for field in fields:
        field["name"] = unique(str(field["name"]))
    payload = {
        "kind": ASK_USER_KIND,
        "allow_custom": default_allow_custom,
        "questions": questions,
        "fields": fields,
    }
    return payload, None


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, tuple, dict, set)):
        return len(value) == 0
    return False


def _coerce_value(name: str, value: Any, type_name: str, options: list[str] | None) -> tuple[Any, str | None]:
    if type_name == "bool":
        if isinstance(value, bool):
            coerced: Any = value
        elif isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"true", "yes", "y", "1", "on", "t"}:
                coerced = True
            elif lowered in {"false", "no", "n", "0", "off", "f", ""}:
                coerced = False
            else:
                return None, f"{name} must be a boolean (true/false)"
        else:
            return None, f"{name} must be a boolean"
    elif type_name == "int":
        if isinstance(value, bool):
            return None, f"{name} must be an integer"
        if isinstance(value, int):
            coerced = value
        elif isinstance(value, float) and value.is_integer():
            coerced = int(value)
        elif isinstance(value, str):
            try:
                coerced = int(value.strip())
            except ValueError:
                return None, f"{name} must be an integer"
        else:
            return None, f"{name} must be an integer"
    elif type_name == "float":
        if isinstance(value, bool):
            return None, f"{name} must be a number"
        if isinstance(value, (int, float)):
            coerced = float(value)
        elif isinstance(value, str):
            try:
                coerced = float(value.strip())
            except ValueError:
                return None, f"{name} must be a number"
        else:
            return None, f"{name} must be a number"
    elif type_name == "list":
        if isinstance(value, (list, tuple)):
            coerced = list(value)
        elif isinstance(value, str):
            try:
                parsed = json.loads(value)
            except json.JSONDecodeError:
                return None, f"{name} must be a JSON list"
            if not isinstance(parsed, list):
                return None, f"{name} must be a JSON list"
            coerced = parsed
        else:
            return None, f"{name} must be a list"
    elif type_name == "dict":
        if isinstance(value, Mapping):
            coerced = dict(value)
        elif isinstance(value, str):
            try:
                parsed = json.loads(value)
            except json.JSONDecodeError:
                return None, f"{name} must be a JSON object"
            if not isinstance(parsed, dict):
                return None, f"{name} must be a JSON object"
            coerced = parsed
        else:
            return None, f"{name} must be an object"
    else:
        coerced = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else str(value)
    if options and str(coerced) not in options:
        return None, f"{name} must be one of: {', '.join(options)}"
    return coerced, None


def _normalize_answer(raw: Any, payload: Mapping[str, Any]) -> dict[str, Any] | ToolResult:
    questions: list[dict[str, Any]] = list(payload.get("questions") or [])
    fields: list[dict[str, Any]] = list(payload.get("fields") or [])
    prompts: list[Mapping[str, Any]] = [*questions, *fields]
    keys = [str(item["key"]) for item in questions] + [str(item["name"]) for item in fields]

    answers: dict[str, Any]
    if isinstance(raw, Mapping):
        answers = dict(raw)
    elif isinstance(raw, (list, tuple)):
        if len(prompts) == 1 and questions and questions[0].get("multi_select"):
            answers = {keys[0]: list(raw)}
        elif len(raw) == len(prompts) and prompts:
            answers = dict(zip(keys, raw))
        elif len(raw) == 0:
            answers = {}
        else:
            return _invalid(
                "Expected an object of answers keyed by "
                + ", ".join(keys)
                + f" (got {len(raw)} positional values)"
            )
    elif isinstance(raw, str):
        if len(prompts) == 1:
            answers = {keys[0]: raw}
        else:
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, Mapping):
                answers = dict(parsed)
            else:
                return _invalid(
                    "Expected a JSON object of answers keyed by " + ", ".join(keys)
                )
    elif raw is None:
        answers = {}
    else:
        return _invalid("Unsupported answer payload; expected an object keyed by question/field")

    structured: dict[str, Any] = {}
    errors: list[str] = []
    used: set[str] = set()

    for question in questions:
        key = str(question["key"])
        aliases = [key, str(question.get("question") or ""), str(question.get("header") or "")]
        value: Any = None
        found = False
        for alias in aliases:
            if alias and alias in answers:
                value = answers[alias]
                used.add(alias)
                found = True
                break
        if not found:
            value = None
        options = [str(option.get("label")) for option in question.get("options") or []]
        multi_select = bool(question.get("multi_select"))
        allow_custom = bool(question.get("allow_custom", True))
        if multi_select:
            if value is None or (isinstance(value, str) and not value.strip()):
                normalized: Any = []
            elif isinstance(value, str):
                normalized = [value]
            elif isinstance(value, (list, tuple)):
                normalized = [str(item) for item in value]
            else:
                normalized = [str(value)]
            if not allow_custom and options:
                unknown = [item for item in normalized if item not in options]
                if unknown:
                    errors.append(f"{key} has unknown option(s): {', '.join(unknown)}")
            if question.get("required", True) and not normalized:
                errors.append(f"{key} is required")
            structured[key] = normalized
        else:
            if value is None:
                text_value = ""
            elif isinstance(value, str):
                text_value = value
            else:
                text_value = str(value)
            if options and not allow_custom and text_value and text_value not in options:
                errors.append(f"{key} must be one of: {', '.join(options)}")
            if question.get("required", True) and not text_value.strip():
                errors.append(f"{key} is required")
            structured[key] = text_value

    for field in fields:
        name = str(field["name"])
        value = answers.get(name)
        if value is not None:
            used.add(name)
        type_name = str(field.get("type") or "str")
        if _is_missing(value):
            if "default" in field:
                value = field["default"]
            elif field.get("required", True):
                errors.append(f"{name} is required")
                structured[name] = None
                continue
            else:
                structured[name] = [] if type_name == "list" else {} if type_name == "dict" else None
                continue
        coerced, error = _coerce_value(name, value, type_name, field.get("options"))
        if error:
            errors.append(error)
            structured[name] = value
        else:
            structured[name] = coerced

    for key, value in answers.items():
        if key not in used and key not in structured:
            structured[key] = value

    if errors:
        return ToolResult(
            "; ".join(errors),
            details={"errors": errors, "answers": structured},
            is_error=True,
            error_type="validation_error",
        )
    return structured


class AskUserProvider(BaseToolProvider):
    provider_id = "ask_user"

    async def definitions(self, _context: ToolContext):
        return (
            ToolDefinition(
                name="ask_user",
                description=ASK_USER_DESCRIPTION,
                input_schema=ASK_USER_SCHEMA,
                provider=self.provider_id,
                read_only=False,
                strict=False,
            ),
        )

    async def execute(
        self, name: str, arguments: Mapping[str, Any], context: ToolContext
    ) -> ToolResult:
        if name != "ask_user":
            return ToolResult(f"Unsupported tool: {name}", is_error=True, error_type="unknown_tool")
        payload, error = _parse_ask_user(arguments)
        if error is not None or payload is None:
            return error or _invalid("Invalid ask_user arguments")
        answer = suspend(context.tool_call_id, payload)
        normalized = _normalize_answer(answer, payload)
        if isinstance(normalized, ToolResult):
            return normalized
        content = "The user answered:\n" + json.dumps(normalized, ensure_ascii=False, indent=2)
        return ToolResult(
            content=content,
            details={"answers": normalized, "structured": True},
        )


__all__ = ["ASK_USER_KIND", "AskUserProvider"]
