"""Langfuse hooks: one trace per turn, one generation per model call.

Langfuse is optional: with no keys (``LANGFUSE_PUBLIC_KEY`` /
``LANGFUSE_SECRET_KEY``) and no injected client the hooks are disabled and
every callback is ``None``. A Langfuse outage never fails a turn: every
callback catches its own errors and logs a warning.

    from runlet import RunletConfig, combine_hooks, create_langfuse_hooks

    kernel = Runlet(RunletConfig(
        model=...,
        hooks=combine_hooks(create_langfuse_hooks(environment="dev"), my_hooks),
    ))
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping
from typing import Any

from ...core.hooks import Hooks

logger = logging.getLogger(__name__)

_MAX_IO_CHARS = 8000


def _clip(value: Any, limit: int = _MAX_IO_CHARS) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + "…"
    if isinstance(value, (Mapping, list, tuple)):
        try:
            text = json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            text = str(value)
        if len(text) <= limit:
            return value
        return text[:limit] + "…"
    return value


def _usage_details(usage: Any) -> dict[str, int]:
    """Translate Runlet usage names into Langfuse's usage-detail names."""

    if not isinstance(usage, Mapping):
        return {}
    aliases = {"input_tokens": "input", "output_tokens": "output", "total_tokens": "total"}
    details: dict[str, int] = {}
    for key, value in usage.items():
        if not isinstance(value, int) or isinstance(value, bool):
            continue
        name = str(key)
        if name in aliases:
            details[aliases[name]] = value
        elif "cache" in name or "reasoning" in name:
            details[name] = value
    return details


def create_langfuse_hooks(
    *,
    public_key: str | None = None,
    secret_key: str | None = None,
    base_url: str | None = None,
    host: str | None = None,
    environment: str | None = None,
    tags: list[str] | None = None,
    client: Any | None = None,
    **client_kwargs: Any,
) -> Hooks:
    """Build Hooks that trace turns and model calls to Langfuse.

    ``client`` injects a Langfuse-compatible client (tests use a fake); without
    it the keys come from the arguments or the ``LANGFUSE_*`` environment.
    """

    if client is None:
        public_key = public_key or os.environ.get("LANGFUSE_PUBLIC_KEY")
        secret_key = secret_key or os.environ.get("LANGFUSE_SECRET_KEY")
        base_url = base_url or host or os.environ.get("LANGFUSE_BASE_URL") or os.environ.get("LANGFUSE_HOST")
        environment = environment or os.environ.get("LANGFUSE_ENVIRONMENT")
        if not (public_key and secret_key):
            logger.info("Langfuse hooks disabled: LANGFUSE_PUBLIC_KEY/SECRET_KEY are not set")
            return Hooks()
        try:
            from langfuse import Langfuse
        except ImportError as exc:  # pragma: no cover - optional extra
            raise RuntimeError("install runlet[langfuse] to use Langfuse hooks") from exc
        client = Langfuse(
            public_key=public_key,
            secret_key=secret_key,
            base_url=base_url or None,
            environment=environment,
            **client_kwargs,
        )

    trace_tags = list(tags) if tags is not None else ["runlet"]
    turns: dict[str, dict[str, Any]] = {}
    tool_observations: dict[tuple[str, str], Any] = {}

    async def on_turn_start(**kwargs: Any) -> None:
        turn_id = str(kwargs.get("turn_id") or "")
        span_cm: Any = None
        attr_cm: Any = None
        try:
            span_cm = client.start_as_current_observation(
                name="runlet.turn",
                as_type="agent",
                input=_clip(kwargs.get("input")),
                metadata={
                    "conversation_id": kwargs.get("conversation_id"),
                    "turn_id": turn_id,
                    "recovering": bool(kwargs.get("recovering", False)),
                },
            )
            span = span_cm.__enter__()
            try:
                from langfuse import propagate_attributes

                attr_cm = propagate_attributes(
                    session_id=str(kwargs.get("conversation_id") or ""),
                    tags=trace_tags,
                    trace_name="runlet.turn",
                )
                attr_cm.__enter__()
            except Exception:  # noqa: BLE001 - trace grouping is best effort
                logger.debug("Langfuse propagate_attributes unavailable", exc_info=True)
                attr_cm = None
            trace_id = str(getattr(span, "trace_id", "") or "")
            span_id = str(getattr(span, "id", "") or "")
            context = {"trace_id": trace_id, "parent_span_id": span_id} if trace_id else None
            turns[turn_id] = {
                "span": span,
                "span_cm": span_cm,
                "attr_cm": attr_cm,
                "context": context,
            }
        except Exception:  # noqa: BLE001
            logger.warning("Langfuse turn tracing unavailable", exc_info=True)
            if span_cm is not None and turn_id not in turns:
                try:
                    span_cm.__exit__(None, None, None)
                except Exception:  # noqa: BLE001
                    pass

    async def on_model_call(**kwargs: Any) -> None:
        entry = turns.get(str(kwargs.get("turn_id") or ""))
        if entry is None:
            return
        try:
            options: dict[str, Any] = {
                "trace_context": entry.get("context"),
                "name": "runlet.model",
                "as_type": "generation",
                "input": _clip(kwargs.get("input")),
                "output": _clip(kwargs.get("output")),
                "model": kwargs.get("model") or None,
                "metadata": {
                    "call_id": kwargs.get("call_id"),
                    "duration_ms": kwargs.get("duration_ms"),
                },
                "usage_details": _usage_details(kwargs.get("usage")) or None,
            }
            observation = client.start_observation(
                **{key: value for key, value in options.items() if value is not None}
            )
            observation.end()
        except Exception:  # noqa: BLE001
            logger.warning("Langfuse generation failed", exc_info=True)

    async def on_tool_start(**kwargs: Any) -> None:
        turn_id = str(kwargs.get("turn_id") or "")
        entry = turns.get(turn_id)
        if entry is None:
            return
        try:
            observation = client.start_observation(
                trace_context=entry.get("context"),
                name=str(kwargs.get("name") or "tool"),
                as_type="tool",
                input=_clip(kwargs.get("arguments")),
                metadata={
                    "call_id": kwargs.get("call_id"),
                    "read_only": bool(kwargs.get("read_only", False)),
                },
            )
            tool_observations[(turn_id, str(kwargs.get("call_id") or ""))] = observation
        except Exception:  # noqa: BLE001
            logger.warning("Langfuse tool span failed", exc_info=True)

    async def on_tool_end(**kwargs: Any) -> None:
        turn_id = str(kwargs.get("turn_id") or "")
        call_id = str(kwargs.get("call_id") or "")
        observation = tool_observations.pop((turn_id, call_id), None)
        if observation is None:
            return
        try:
            status = str(kwargs.get("status") or "")
            error_type = kwargs.get("error_type")
            update_options: dict[str, Any] = {
                "output": _clip(kwargs.get("output")),
                "metadata": {
                    "call_id": call_id,
                    "status": status,
                    "duration_ms": kwargs.get("duration_ms"),
                    "error_type": error_type,
                },
            }
            if status in {"error", "rejected"}:
                update_options["level"] = "ERROR"
                update_options["status_message"] = str(error_type or status)
            observation.update(**{key: value for key, value in update_options.items() if value is not None})
            observation.end()
        except Exception:  # noqa: BLE001
            logger.warning("Langfuse tool update failed", exc_info=True)

    async def on_turn_end(**kwargs: Any) -> None:
        turn_id = str(kwargs.get("turn_id") or "")
        entry = turns.pop(turn_id, None)
        for key in [item for item in tool_observations if item[0] == turn_id]:
            observation = tool_observations.pop(key, None)
            if observation is not None:
                try:
                    observation.end()
                except Exception:  # noqa: BLE001
                    pass
        if entry is None:
            return
        try:
            outcome = str(kwargs.get("outcome") or "")
            reason = kwargs.get("reason")
            update_options: dict[str, Any] = {
                "output": {
                    "outcome": outcome,
                    "reason": reason,
                    "detail": _clip(kwargs.get("detail")),
                    "usage": kwargs.get("usage"),
                    "timings": kwargs.get("timings"),
                },
                "metadata": {
                    "outcome": outcome,
                    "reason": reason,
                    "timings": kwargs.get("timings"),
                },
            }
            if outcome == "failed":
                update_options["level"] = "ERROR"
                update_options["status_message"] = str(reason or "failed")
            entry["span"].update(**{key: value for key, value in update_options.items() if value is not None})
        except Exception:  # noqa: BLE001
            logger.warning("Langfuse turn update failed", exc_info=True)
        for cm in (entry.get("attr_cm"), entry.get("span_cm")):
            if cm is None:
                continue
            try:
                cm.__exit__(None, None, None)
            except Exception:  # noqa: BLE001
                logger.warning("Langfuse turn context exit failed", exc_info=True)

    async def on_shutdown(**_kwargs: Any) -> None:
        for turn_id in list(turns):
            await on_turn_end(turn_id=turn_id, outcome="cancelled")
        try:
            client.flush()
        except Exception:  # noqa: BLE001
            logger.warning("Langfuse flush failed", exc_info=True)

    return Hooks(
        on_turn_start=on_turn_start,
        on_model_call=on_model_call,
        on_tool_start=on_tool_start,
        on_tool_end=on_tool_end,
        on_turn_end=on_turn_end,
        on_shutdown=on_shutdown,
    )


__all__ = ["create_langfuse_hooks"]
