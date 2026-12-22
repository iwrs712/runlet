"""Small built-in tool providers.

``ask_user`` is the suspension showcase: the tool parks the turn with a
``question`` event, ends it as ``awaiting_input``, and the answer resumes the
same tool call in the next turn.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from ..core.control import suspend
from ..core.tools import BaseToolProvider, ToolContext, ToolDefinition, ToolResult

ASK_USER_KIND = "ask_user"
MAX_QUESTIONS = 5
MAX_OPTIONS = 5

_OPTIONS_SCHEMA = {
    "type": "array",
    "description": "Optional preset answers; the user may still type a custom one.",
    "items": {"type": "string"},
    "maxItems": MAX_OPTIONS,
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
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "question": {"type": "string", "description": "One question, in the user's language."},
                    "options": _OPTIONS_SCHEMA,
                },
                "required": ["question"],
            },
        },
        "question": {"type": "string", "description": "Shorthand for a single question."},
        "options": _OPTIONS_SCHEMA,
    },
}

ASK_USER_DESCRIPTION = (
    "Ask the human user clarifying questions and SUSPEND the current turn until "
    "they reply. Call this only when you are genuinely blocked and need input you "
    "cannot obtain yourself or safely default. Never use it to greet, report "
    "progress or deliver a result: reply with text instead. Ask several questions "
    "in ONE call via `questions`; the answers come back together as this tool's result."
)


def _parse_questions(arguments: Mapping[str, Any]) -> list[dict[str, Any]] | ToolResult:
    raw = arguments.get("questions")
    if raw is None and arguments.get("question") is not None:
        raw = [{"question": arguments.get("question"), "options": arguments.get("options")}]
    elif raw is not None and (arguments.get("question") is not None or arguments.get("options") is not None):
        return ToolResult(
            "ask_user takes either `questions` or `question`/`options`, not both",
            is_error=True,
            error_type="validation_error",
        )
    if not isinstance(raw, (list, tuple)) or not raw:
        return ToolResult("ask_user requires at least one question", is_error=True, error_type="validation_error")
    if len(raw) > MAX_QUESTIONS:
        return ToolResult(
            f"ask_user supports at most {MAX_QUESTIONS} questions per call",
            is_error=True,
            error_type="validation_error",
        )
    questions: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, Mapping):
            return ToolResult("each question must be an object", is_error=True, error_type="validation_error")
        text = str(item.get("question") or "").strip()
        if not text:
            return ToolResult("ask_user requires a non-empty question", is_error=True, error_type="validation_error")
        options_raw = item.get("options")
        options: list[str] = []
        if options_raw is not None:
            if not isinstance(options_raw, (list, tuple)):
                return ToolResult("options must be a list of strings", is_error=True, error_type="validation_error")
            options = [str(option).strip() for option in options_raw if str(option).strip()]
            if len(options) > MAX_OPTIONS:
                return ToolResult(
                    f"ask_user supports at most {MAX_OPTIONS} options per question",
                    is_error=True,
                    error_type="validation_error",
                )
        questions.append({"question": text, "options": options})
    return questions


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
        questions = _parse_questions(arguments)
        if isinstance(questions, ToolResult):
            return questions
        payload = {
            "kind": ASK_USER_KIND,
            "questions": questions,
            "allow_custom": True,
        }
        answer = suspend(context.tool_call_id, payload)
        if isinstance(answer, (dict, list)):
            rendered = json.dumps(answer, ensure_ascii=False)
        else:
            rendered = str(answer if answer is not None else "")
        return ToolResult(content=f"The user answered:\n{rendered}", details={"answer": answer})


__all__ = ["ASK_USER_KIND", "AskUserProvider"]
