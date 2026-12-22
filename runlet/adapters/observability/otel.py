"""OpenTelemetry hooks: spans and metrics for turns, model calls and tools.

All OpenTelemetry imports are lazy so the base package works without the
``runlet[otel]`` extra. Install it and pass the hooks::

    from runlet import RunletConfig, combine_hooks, create_otel_hooks

    hooks = create_otel_hooks(service_name="my-agent")   # endpoint from OTEL_EXPORTER_OTLP_ENDPOINT
    kernel = Runlet(RunletConfig(model=..., hooks=combine_hooks(hooks, my_hooks)))

Spans (parented under one ``runlet.turn`` span per turn):
``runlet.turn``, ``runlet.model``, ``runlet.tool``.
Metrics: ``runlet.turns``, ``runlet.turn.duration`` (ms), ``runlet.model.calls``,
``runlet.model.tokens``, ``runlet.model.duration`` (ms), ``runlet.tool.calls``,
``runlet.tool.duration`` (ms).
"""

from __future__ import annotations

import logging
import os
import socket
import time
from collections.abc import Mapping
from typing import Any

from ...core.hooks import Hooks

logger = logging.getLogger(__name__)


def _set_attributes(span: Any, values: Mapping[str, Any]) -> None:
    for key, value in values.items():
        if value is None:
            continue
        if isinstance(value, (str, bool, int, float)):
            span.set_attribute(key, value)


def create_otel_hooks(
    *,
    service_name: str | None = None,
    endpoint: str | None = None,
    environment: str | None = None,
    trace_sample_ratio: float = 1.0,
    tracer_provider: Any | None = None,
    meter_provider: Any | None = None,
) -> Hooks:
    """Build Hooks that emit OpenTelemetry spans and metrics.

    With no endpoint (argument or ``OTEL_EXPORTER_OTLP_ENDPOINT``) and no
    injected providers the hooks are disabled and every callback is ``None``.
    A collector outage never fails a turn: every callback swallows its errors.
    """

    endpoint = (
        endpoint
        if endpoint is not None
        else os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "")
    ).strip().rstrip("/")
    service_name = service_name or os.environ.get("OTEL_SERVICE_NAME") or "runlet"
    environment = environment if environment is not None else os.environ.get("OTEL_ENVIRONMENT")

    if tracer_provider is None and meter_provider is None and not endpoint:
        logger.info("OpenTelemetry hooks disabled: OTEL_EXPORTER_OTLP_ENDPOINT is not set")
        return Hooks()

    try:
        from opentelemetry import metrics as metrics_api
        from opentelemetry import trace as trace_api
        from opentelemetry.trace import Status, StatusCode
    except ImportError as exc:  # pragma: no cover - optional extra
        raise RuntimeError("install runlet[otel] to use OpenTelemetry hooks") from exc

    owned_providers: list[Any] = []
    resource = None
    if tracer_provider is None or meter_provider is None:
        try:
            from opentelemetry.sdk.resources import (
                DEPLOYMENT_ENVIRONMENT,
                SERVICE_NAME,
                Resource,
            )

            attributes: dict[str, Any] = {SERVICE_NAME: service_name}
            if environment:
                attributes[DEPLOYMENT_ENVIRONMENT] = environment
            attributes["service.instance.id"] = socket.gethostname()
            resource = Resource.create(attributes)
        except ImportError as exc:  # pragma: no cover - optional extra
            raise RuntimeError("install runlet[otel] to use OpenTelemetry hooks") from exc

    if tracer_provider is None:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor
            from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
        except ImportError as exc:  # pragma: no cover - optional extra
            raise RuntimeError("install runlet[otel] to use OpenTelemetry hooks") from exc
        tracer_provider = TracerProvider(
            resource=resource,
            sampler=ParentBased(TraceIdRatioBased(max(0.0, min(1.0, float(trace_sample_ratio))))),
        )
        if endpoint:
            tracer_provider.add_span_processor(
                BatchSpanProcessor(
                    OTLPSpanExporter(endpoint=f"{endpoint}/v1/traces", timeout=10),
                    schedule_delay_millis=2000,
                )
            )
        owned_providers.append(tracer_provider)

    if meter_provider is None:
        if endpoint:
            try:
                from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
                from opentelemetry.sdk.metrics import MeterProvider
                from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
            except ImportError as exc:  # pragma: no cover - optional extra
                raise RuntimeError("install runlet[otel] to use OpenTelemetry hooks") from exc
            reader = PeriodicExportingMetricReader(
                OTLPMetricExporter(endpoint=f"{endpoint}/v1/metrics", timeout=10),
                export_interval_millis=15_000,
            )
            meter_provider = MeterProvider(resource=resource, metric_readers=[reader])
            owned_providers.append(meter_provider)
        else:
            meter_provider = metrics_api.get_meter_provider()

    tracer = tracer_provider.get_tracer("runlet")
    meter = meter_provider.get_meter("runlet")

    turns_counter = meter.create_counter("runlet.turns", unit="1", description="Agent turns by outcome")
    turn_duration = meter.create_histogram("runlet.turn.duration", unit="ms", description="Turn wall-clock duration")
    model_counter = meter.create_counter("runlet.model.calls", unit="1", description="Model calls")
    model_duration = meter.create_histogram("runlet.model.duration", unit="ms", description="Model call duration")
    token_counter = meter.create_counter("runlet.model.tokens", unit="1", description="Model tokens by kind")
    tool_counter = meter.create_counter("runlet.tool.calls", unit="1", description="Tool calls by status")
    tool_duration = meter.create_histogram("runlet.tool.duration", unit="ms", description="Tool call duration")

    turn_spans: dict[str, Any] = {}
    tool_spans: dict[tuple[str, str], tuple[Any, int]] = {}

    def parent_context(turn_id: str) -> Any:
        span = turn_spans.get(turn_id)
        if span is None:
            return None
        return trace_api.set_span_in_context(span)

    async def on_turn_start(**kwargs: Any) -> None:
        try:
            turn_id = str(kwargs.get("turn_id") or "")
            span = tracer.start_span("runlet.turn")
            _set_attributes(
                span,
                {
                    "runlet.conversation_id": kwargs.get("conversation_id"),
                    "runlet.turn_id": turn_id,
                    "runlet.turn.recovering": bool(kwargs.get("recovering", False)),
                },
            )
            turn_spans[turn_id] = span
        except Exception:  # noqa: BLE001
            logger.warning("OTel on_turn_start failed", exc_info=True)

    async def on_model_call(**kwargs: Any) -> None:
        try:
            turn_id = str(kwargs.get("turn_id") or "")
            model = str(kwargs.get("model") or "")
            usage = kwargs.get("usage") if isinstance(kwargs.get("usage"), Mapping) else {}
            duration_ms = kwargs.get("duration_ms")
            end_ns = time.time_ns()
            start_ns = end_ns - int(float(duration_ms or 0.0) * 1_000_000)
            span = tracer.start_span(
                "runlet.model",
                context=parent_context(turn_id),
                start_time=start_ns,
            )
            _set_attributes(
                span,
                {
                    "runlet.conversation_id": kwargs.get("conversation_id"),
                    "runlet.turn_id": turn_id,
                    "runlet.model.call_id": kwargs.get("call_id"),
                    "runlet.model.name": model,
                    "runlet.model.duration_ms": duration_ms,
                },
            )
            for key, value in usage.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    span.set_attribute(f"runlet.usage.{key}", int(value))
                    token_counter.add(
                        int(value),
                        {"runlet.model.name": model, "runlet.model.token_type": str(key)},
                    )
            span.end(end_time=end_ns)
            model_counter.add(1, {"runlet.model.name": model})
            if isinstance(duration_ms, (int, float)):
                model_duration.record(float(duration_ms), {"runlet.model.name": model})
        except Exception:  # noqa: BLE001
            logger.warning("OTel on_model_call failed", exc_info=True)

    async def on_tool_start(**kwargs: Any) -> None:
        try:
            turn_id = str(kwargs.get("turn_id") or "")
            call_id = str(kwargs.get("call_id") or "")
            span = tracer.start_span("runlet.tool", context=parent_context(turn_id))
            _set_attributes(
                span,
                {
                    "runlet.conversation_id": kwargs.get("conversation_id"),
                    "runlet.turn_id": turn_id,
                    "runlet.tool.call_id": call_id,
                    "runlet.tool.name": kwargs.get("name"),
                    "runlet.tool.read_only": bool(kwargs.get("read_only", False)),
                },
            )
            tool_spans[(turn_id, call_id)] = (span, time.time_ns())
        except Exception:  # noqa: BLE001
            logger.warning("OTel on_tool_start failed", exc_info=True)

    async def on_tool_end(**kwargs: Any) -> None:
        try:
            turn_id = str(kwargs.get("turn_id") or "")
            call_id = str(kwargs.get("call_id") or "")
            entry = tool_spans.pop((turn_id, call_id), None)
            if entry is None:
                return
            span, _started_ns = entry
            status = str(kwargs.get("status") or "")
            error_type = kwargs.get("error_type")
            duration_ms = kwargs.get("duration_ms")
            tool_name = str(kwargs.get("name") or "")
            _set_attributes(
                span,
                {
                    "runlet.tool.status": status,
                    "runlet.tool.error_type": error_type,
                    "runlet.tool.duration_ms": duration_ms,
                },
            )
            if status in {"error", "rejected"}:
                span.set_status(Status(StatusCode.ERROR, str(error_type or status)))
            else:
                span.set_status(Status(StatusCode.OK))
            span.end()
            attributes = {"runlet.tool.name": tool_name, "runlet.tool.status": status}
            tool_counter.add(1, attributes)
            if isinstance(duration_ms, (int, float)):
                tool_duration.record(float(duration_ms), attributes)
        except Exception:  # noqa: BLE001
            logger.warning("OTel on_tool_end failed", exc_info=True)

    async def on_turn_end(**kwargs: Any) -> None:
        try:
            turn_id = str(kwargs.get("turn_id") or "")
            span = turn_spans.pop(turn_id, None)
            outcome = str(kwargs.get("outcome") or "")
            reason = kwargs.get("reason")
            timings = kwargs.get("timings") if isinstance(kwargs.get("timings"), Mapping) else {}
            usage = kwargs.get("usage") if isinstance(kwargs.get("usage"), Mapping) else {}
            if span is not None:
                _set_attributes(
                    span,
                    {
                        "runlet.turn.outcome": outcome,
                        "runlet.turn.reason": reason,
                        "runlet.turn.duration_ms": timings.get("duration_ms"),
                        "runlet.turn.llm_ms": timings.get("llm_ms"),
                        "runlet.turn.tool_ms": timings.get("tool_ms"),
                        "runlet.turn.model_calls": timings.get("model_calls"),
                        "runlet.turn.tool_calls": timings.get("tool_calls"),
                    },
                )
                for key, value in usage.items():
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        span.set_attribute(f"runlet.usage.{key}", int(value))
                if outcome == "failed":
                    span.set_status(Status(StatusCode.ERROR, str(reason or "failed")))
                else:
                    span.set_status(Status(StatusCode.OK))
                span.end()
            attributes = {"runlet.turn.outcome": outcome}
            if reason:
                attributes["runlet.turn.reason"] = str(reason)
            turns_counter.add(1, attributes)
            if isinstance(timings.get("duration_ms"), (int, float)):
                turn_duration.record(float(timings["duration_ms"]), attributes)
        except Exception:  # noqa: BLE001
            logger.warning("OTel on_turn_end failed", exc_info=True)

    async def on_shutdown(**_kwargs: Any) -> None:
        for span in list(turn_spans.values()):
            try:
                span.end()
            except Exception:  # noqa: BLE001
                pass
        turn_spans.clear()
        for span, _started in list(tool_spans.values()):
            try:
                span.end()
            except Exception:  # noqa: BLE001
                pass
        tool_spans.clear()
        for provider in owned_providers:
            try:
                flush = getattr(provider, "force_flush", None)
                if callable(flush):
                    flush(timeout_millis=5000)
                shutdown = getattr(provider, "shutdown", None)
                if callable(shutdown):
                    shutdown()
            except Exception:  # noqa: BLE001
                logger.warning("OpenTelemetry provider shutdown failed", exc_info=True)
        for provider in (tracer_provider, meter_provider):
            if provider is None or provider in owned_providers:
                continue
            try:
                flush = getattr(provider, "force_flush", None)
                if callable(flush):
                    flush(timeout_millis=5000)
            except Exception:  # noqa: BLE001
                pass

    return Hooks(
        on_turn_start=on_turn_start,
        on_model_call=on_model_call,
        on_tool_start=on_tool_start,
        on_tool_end=on_tool_end,
        on_turn_end=on_turn_end,
        on_shutdown=on_shutdown,
    )


__all__ = ["create_otel_hooks"]
