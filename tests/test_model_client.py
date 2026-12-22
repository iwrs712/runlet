from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from runlet.model import (
    ModelRequestError,
    ModelThrottledError,
    ModelTransportError,
    OpenAIChatClient,
    RetryPolicy,
    normalize_usage,
    retry_budget,
    retry_delay_seconds,
)


def sse(events: list[dict[str, Any] | str]) -> bytes:
    lines = []
    for event in events:
        if isinstance(event, str):
            lines.append(event)
        else:
            lines.append("data: " + json.dumps(event))
    lines.append("data: [DONE]")
    return ("\n\n".join(lines) + "\n\n").encode()


async def test_stream_assembles_text_reasoning_tool_calls_and_usage():
    captured: dict[str, Any] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        captured["json"] = json.loads(request.content.decode())
        captured["headers"] = dict(request.headers)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse(
                [
                    {"model": "served-model", "choices": [{"delta": {"reasoning_content": "thinking"}, "finish_reason": None}]},
                    {"choices": [{"delta": {"content": "Hel"}, "finish_reason": None}]},
                    {"choices": [{"delta": {"content": "lo"}, "finish_reason": None}]},
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_a",
                                            "function": {"name": "bash", "arguments": '{"comm'},
                                        }
                                    ]
                                },
                                "finish_reason": None,
                            }
                        ]
                    },
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {"index": 0, "function": {"arguments": 'and":"ls"}'}}
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ]
                    },
                    {
                        "choices": [],
                        "usage": {
                            "prompt_tokens": 12,
                            "completion_tokens": 8,
                            "prompt_tokens_details": {"cached_tokens": 3},
                            "completion_tokens_details": {"reasoning_tokens": 4},
                        },
                    },
                ]
            ),
        )

    client = OpenAIChatClient(
        base_url="http://model.test/v1",
        api_key="secret",
        model="test-model",
        transport=httpx.MockTransport(handler),
    )
    events = []
    async for item in client.stream(
        [{"role": "user", "content": "hi"}],
        [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}],
        system_prompt="be helpful",
    ):
        events.append(item)
    await client.aclose()

    types = [item["type"] for item in events]
    assert types[0] == "reasoning_delta"
    assert types.count("text_delta") == 2
    assert types.count("tool_call_delta") == 2
    assert types[-1] == "done"

    done = events[-1]
    message = done["message"]
    assert message["role"] == "assistant"
    assert message["content"] == "Hello"
    assert message["tool_calls"] == [
        {
            "id": "call_a",
            "type": "function",
            "function": {"name": "bash", "arguments": '{"command":"ls"}'},
        }
    ]
    assert message["finish_reason"] == "tool_calls"
    assert done["usage"] == {
        "input_tokens": 12,
        "output_tokens": 8,
        "total_tokens": 20,
        "cache_read_tokens": 3,
        "reasoning_tokens": 4,
    }
    assert done["model"] == "served-model"
    assert done["requested_model"] == "test-model"

    body = captured["json"]
    assert body["model"] == "test-model"
    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}
    assert body["messages"][0] == {"role": "system", "content": "be helpful"}
    assert body["tools"][0]["function"]["name"] == "bash"
    assert captured["headers"]["authorization"] == "Bearer secret"


async def test_error_classification_and_retry_after():
    def make_client(status: int, headers: dict[str, str] | None = None):
        async def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(status, headers=headers or {}, content=b'{"error":"nope"}')

        return OpenAIChatClient(base_url="http://model.test/v1", transport=httpx.MockTransport(handler))

    throttled = make_client(429, {"retry-after": "2"})
    with pytest.raises(ModelThrottledError) as caught:
        async for _ in throttled.stream([{"role": "user", "content": "hi"}], []):
            pass
    assert caught.value.retry_after == 2.0
    assert caught.value.status_code == 429
    await throttled.aclose()

    transient = make_client(503)
    with pytest.raises(ModelTransportError):
        async for _ in transient.stream([{"role": "user", "content": "hi"}], []):
            pass
    await transient.aclose()

    refused = make_client(400)
    with pytest.raises(ModelRequestError):
        async for _ in refused.stream([{"role": "user", "content": "hi"}], []):
            pass
    await refused.aclose()


async def test_empty_stream_is_a_transport_error():
    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=b"data: [DONE]\n\n")

    client = OpenAIChatClient(base_url="http://model.test/v1", transport=httpx.MockTransport(handler))
    with pytest.raises(ModelTransportError, match="no assistant message"):
        async for _ in client.stream([{"role": "user", "content": "hi"}], []):
            pass
    await client.aclose()


def test_retry_policy_helpers():
    policy = RetryPolicy(throttle_attempts=4, transient_attempts=2, throttle_base_delay=1.0, throttle_max_delay=10.0, transient_delay=0.5)
    throttle = ModelThrottledError("slow down", retry_after=3.0)
    transient = ModelTransportError("dropped")
    assert retry_budget(throttle, policy) == 4
    assert retry_budget(transient, policy) == 2
    throttled_delay = retry_delay_seconds(throttle, attempt=1, policy=policy)
    assert 3.0 <= throttled_delay <= 10.0
    assert retry_delay_seconds(transient, attempt=2, policy=policy) == 0.5
    assert normalize_usage({"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12}) == {
        "input_tokens": 5,
        "output_tokens": 7,
        "total_tokens": 12,
    }
    assert normalize_usage(None) == {}
