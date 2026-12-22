from __future__ import annotations

import pytest

from runlet import (
    FunctionToolProvider,
    Hooks,
    Runlet,
    RunletConfig,
    combine_hooks,
    create_langfuse_hooks,
    create_otel_hooks,
    tool,
)
from runlet.testing import ScriptedModel, wait_for_turn


@tool(
    name="echo",
    description="Echo text",
    input_schema={
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
        "additionalProperties": False,
    },
)
async def echo(args, context):
    return args["text"]


async def test_otel_hooks_emit_spans_and_metrics(db_url):
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    metric_reader = InMemoryMetricReader()
    meter_provider = MeterProvider(metric_readers=[metric_reader])
    hooks = create_otel_hooks(
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        service_name="test-agent",
    )
    model = ScriptedModel(
        [
            {"tool_calls": [{"id": "call-echo", "name": "echo", "arguments": {"text": "hello"}}]},
            {"content": "done"},
        ]
    )
    kernel = Runlet(
        RunletConfig(
            database_url=db_url,
            model=model,
            providers=[FunctionToolProvider([echo])],
            allow_ask_user=False,
            hooks=hooks,
            recovery_interval=None,
        )
    )
    await kernel.setup()
    conversation_id = (await kernel.create_conversation())["id"]
    await kernel.submit_turn(conversation_id, "say hello")
    await wait_for_turn(kernel, conversation_id)
    await kernel.close()

    spans = exporter.get_finished_spans()
    by_name: dict[str, list] = {}
    for span in spans:
        by_name.setdefault(span.name, []).append(span)
    assert "runlet.turn" in by_name
    assert len(by_name["runlet.model"]) == 2
    assert len(by_name["runlet.tool"]) == 1

    turn = by_name["runlet.turn"][0]
    assert turn.attributes["runlet.turn.outcome"] == "completed"
    assert turn.attributes["runlet.conversation_id"] == conversation_id
    assert turn.attributes["runlet.turn.model_calls"] == 2
    assert turn.attributes["runlet.turn.tool_calls"] == 1

    model_span = by_name["runlet.model"][0]
    assert model_span.parent is not None
    assert model_span.parent.span_id == turn.context.span_id
    assert model_span.attributes["runlet.model.name"] == "scripted-model"
    assert model_span.attributes["runlet.usage.input_tokens"] == 10
    assert model_span.attributes["runlet.model.duration_ms"] >= 0

    tool_span = by_name["runlet.tool"][0]
    assert tool_span.parent is not None and tool_span.parent.span_id == turn.context.span_id
    assert tool_span.attributes["runlet.tool.name"] == "echo"
    assert tool_span.attributes["runlet.tool.status"] == "ok"

    metrics = metric_reader.get_metrics_data()
    metric_names = {
        metric.name
        for resource in metrics.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
    }
    assert {
        "runlet.turns",
        "runlet.turn.duration",
        "runlet.model.calls",
        "runlet.model.tokens",
        "runlet.model.duration",
        "runlet.tool.calls",
        "runlet.tool.duration",
    } <= metric_names


def test_otel_hooks_disable_without_endpoint(monkeypatch):
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    hooks = create_otel_hooks()
    assert hooks.on_turn_start is None
    assert hooks.on_model_call is None


async def test_langfuse_hooks_trace_turns_generations_and_tools(db_url):
    class FakeObservation:
        def __init__(self, name: str, *, trace_id: str = "trace-1", obs_id: str = "span-1") -> None:
            self.name = name
            self.trace_id = trace_id
            self.id = obs_id
            self.updates: list[dict] = []
            self.ended = False

        def update(self, **kwargs):
            self.updates.append(kwargs)

        def end(self):
            self.ended = True

    class FakeContext:
        def __init__(self, observation: FakeObservation) -> None:
            self.observation = observation
            self.entered = False
            self.exited = False

        def __enter__(self):
            self.entered = True
            return self.observation

        def __exit__(self, *args):
            self.exited = True
            self.observation.ended = True

    class FakeLangfuse:
        def __init__(self) -> None:
            self.turn_calls: list[tuple[dict, FakeContext]] = []
            self.observations: list[tuple[dict, FakeObservation]] = []
            self.flushes = 0

        def start_as_current_observation(self, **kwargs):
            observation = FakeObservation(kwargs["name"])
            context = FakeContext(observation)
            self.turn_calls.append((kwargs, context))
            return context

        def start_observation(self, **kwargs):
            observation = FakeObservation(kwargs["name"], trace_id="trace-1", obs_id="child-1")
            self.observations.append((kwargs, observation))
            return observation

        def flush(self):
            self.flushes += 1

    fake = FakeLangfuse()
    hooks = create_langfuse_hooks(client=fake)
    model = ScriptedModel(
        [
            {"tool_calls": [{"id": "call-echo", "name": "echo", "arguments": {"text": "hi"}}]},
            {"content": "all good"},
        ]
    )
    kernel = Runlet(
        RunletConfig(
            database_url=db_url,
            model=model,
            providers=[FunctionToolProvider([echo])],
            allow_ask_user=False,
            hooks=hooks,
            recovery_interval=None,
        )
    )
    await kernel.setup()
    conversation_id = (await kernel.create_conversation())["id"]
    await kernel.submit_turn(conversation_id, "do it")
    await wait_for_turn(kernel, conversation_id)
    await kernel.close()

    assert len(fake.turn_calls) == 1
    turn_kwargs, turn_context = fake.turn_calls[0]
    assert turn_kwargs["name"] == "runlet.turn"
    assert turn_kwargs["as_type"] == "agent"
    assert turn_context.entered and turn_context.exited
    assert turn_context.observation.ended
    turn_output = [u for u in turn_context.observation.updates if "output" in u][-1]["output"]
    assert turn_output["outcome"] == "completed"

    generations = [kwargs for kwargs, _ in fake.observations if kwargs.get("as_type") == "generation"]
    assert len(generations) == 2
    assert generations[0]["trace_context"] == {"trace_id": "trace-1", "parent_span_id": "span-1"}
    assert generations[0]["model"] == "scripted-model"
    assert generations[0]["usage_details"] == {"input": 10, "output": 5}
    assert all(obs.ended for _, obs in fake.observations)

    tools = [kwargs for kwargs, _ in fake.observations if kwargs.get("as_type") == "tool"]
    assert len(tools) == 1
    assert tools[0]["name"] == "echo"
    assert tools[0]["trace_context"] == {"trace_id": "trace-1", "parent_span_id": "span-1"}
    assert fake.flushes == 1


def test_langfuse_hooks_disable_without_keys(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    hooks = create_langfuse_hooks()
    assert hooks.on_turn_start is None
    assert hooks.on_shutdown is None


async def test_combine_hooks_fans_out_and_isolates_failures():
    calls: list[str] = []

    async def first(**_kwargs):
        calls.append("first")

    async def broken(**_kwargs):
        raise RuntimeError("boom")

    async def last(**_kwargs):
        calls.append("last")

    combined = combine_hooks(
        Hooks(on_turn_end=first),
        Hooks(on_turn_end=broken),
        Hooks(on_turn_end=last),
    )
    assert combined.on_turn_end is not None
    await combined.on_turn_end(conversation_id="c", turn_id="t", outcome="completed")
    assert calls == ["first", "last"]
    assert combine_hooks(None).on_turn_end is None
