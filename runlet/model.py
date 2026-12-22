"""Model client protocol, retry policy and an OpenAI-compatible streaming client.

The client speaks the Chat Completions streaming protocol over ``httpx``: one
POST per model round, yielding text/reasoning deltas, tool-call argument deltas
and a final ``done`` event carrying the assembled assistant message and usage.
It works against OpenAI, any OpenAI-compatible gateway, or a self-hosted proxy;
``base_url`` is the only thing that changes.

Tests can inject ``transport`` (an ``httpx.AsyncBaseTransport``) or a ready
``httpx.AsyncClient``; nothing here reads the network at import time.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import time
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import httpx


class ModelError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


class ModelThrottledError(ModelError):
    """429: the provider asked us to slow down."""


class ModelTransportError(ModelError):
    """Dropped connection, timed-out stream, or a provider 5xx."""


class ModelRequestError(ModelError):
    """A 4xx the provider will answer the same way again."""


class ModelClient(Protocol):
    def stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        model: str | None = None,
        system_prompt: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]: ...


@dataclass(frozen=True)
class RetryPolicy:
    """Throttling and upstream failures each get their own budget."""

    throttle_attempts: int = 5
    transient_attempts: int = 3
    throttle_base_delay: float = 2.0
    throttle_max_delay: float = 30.0
    transient_delay: float = 2.0


def is_throttled(exc: BaseException) -> bool:
    return isinstance(exc, ModelThrottledError)


def is_retryable(exc: BaseException) -> bool:
    return isinstance(exc, (ModelThrottledError, ModelTransportError))


def retry_budget(exc: BaseException, policy: RetryPolicy | None = None) -> int:
    policy = policy or RetryPolicy()
    return policy.throttle_attempts if is_throttled(exc) else policy.transient_attempts


def retry_delay_seconds(exc: BaseException, attempt: int, policy: RetryPolicy | None = None) -> float:
    policy = policy or RetryPolicy()
    if not is_throttled(exc):
        return policy.transient_delay
    delay = min(policy.throttle_max_delay, policy.throttle_base_delay * (2 ** max(0, attempt - 1)))
    delay *= random.uniform(0.75, 1.25)
    asked = getattr(exc, "retry_after", None)
    if isinstance(asked, (int, float)) and asked >= 0:
        delay = max(delay, min(float(asked), policy.throttle_max_delay))
    return max(0.0, delay)


_USAGE_ALIASES: dict[str, tuple[str, ...]] = {
    "input_tokens": ("input_tokens", "prompt_tokens"),
    "output_tokens": ("output_tokens", "completion_tokens"),
    "cache_read_tokens": ("cache_read_tokens", "cache_read_input_tokens", "prompt_cache_hit_tokens"),
    "cache_write_tokens": ("cache_write_tokens", "cache_creation_input_tokens", "prompt_cache_write_tokens"),
    "reasoning_tokens": ("reasoning_tokens", "reasoning"),
    "total_tokens": ("total_tokens",),
}


def normalize_usage(raw: Any) -> dict[str, int]:
    """Normalize the provider-specific usage names into one dictionary."""

    if not isinstance(raw, Mapping):
        return {}
    usage: dict[str, int] = {}
    for target, keys in _USAGE_ALIASES.items():
        for key in keys:
            value = raw.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                usage[target] = int(value)
                break
    groups = (
        ("cache_read_tokens", raw.get("prompt_tokens_details"), ("cached_tokens",)),
        ("cache_write_tokens", raw.get("prompt_tokens_details"), ("cache_write_tokens",)),
        ("reasoning_tokens", raw.get("completion_tokens_details"), ("reasoning_tokens",)),
        ("cache_read_tokens", raw.get("input_token_details"), ("cache_read", "cache_read_tokens")),
        ("cache_write_tokens", raw.get("input_token_details"), ("cache_creation", "cache_write_tokens")),
        ("reasoning_tokens", raw.get("output_token_details"), ("reasoning", "reasoning_tokens")),
    )
    for target, details, keys in groups:
        if target in usage or not isinstance(details, Mapping):
            continue
        for key in keys:
            value = details.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                usage[target] = int(value)
                break
    if "total_tokens" not in usage and "input_tokens" in usage and "output_tokens" in usage:
        usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]
    return usage


def _retry_after_from_headers(headers: Mapping[str, str]) -> float | None:
    for name, divisor in (("retry-after-ms", 1000.0), ("retry-after", 1.0)):
        value = headers.get(name) or headers.get(name.title())
        if value is None:
            continue
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            continue
        if parsed >= 0:
            return parsed / divisor
    return None


def _delta_text_and_reasoning(delta: Mapping[str, Any]) -> tuple[str, str]:
    visible: list[str] = []
    reasoning: list[str] = []
    content = delta.get("content")
    if isinstance(content, str):
        visible.append(content)
    elif isinstance(content, list):
        for part in content:
            if not isinstance(part, Mapping):
                continue
            part_type = str(part.get("type") or "").lower()
            value = part.get("text") or part.get("content") or part.get("reasoning")
            if not isinstance(value, str) or not value:
                continue
            if "reasoning" in part_type or "thinking" in part_type:
                reasoning.append(value)
            else:
                visible.append(value)
    for key in ("reasoning_content", "reasoning", "thinking"):
        value = delta.get(key)
        if isinstance(value, str) and value:
            reasoning.append(value)
    return "".join(visible), "".join(reasoning)


class OpenAIChatClient:
    """Stream one model round through an OpenAI-compatible ``/chat/completions``."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float = 300.0,
        first_token_timeout: float = 300.0,
        idle_timeout: float = 120.0,
        headers: Mapping[str, str] | None = None,
        extra_body: Mapping[str, Any] | None = None,
        client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = (
            base_url or os.environ.get("RUNLET_MODEL_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        ).rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.model = model or os.environ.get("RUNLET_MODEL") or "gpt-4o-mini"
        self.first_token_timeout = float(first_token_timeout)
        self.idle_timeout = float(idle_timeout)
        self.headers = {"content-type": "application/json", **dict(headers or {})}
        if self.api_key:
            self.headers.setdefault("authorization", f"Bearer {self.api_key}")
        self.extra_body = dict(extra_body or {})
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(float(timeout), connect=30.0),
            transport=transport,
        )
        self._owns_client = client is None

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        model: str | None = None,
        system_prompt: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        payload_messages = list(messages)
        if system_prompt:
            payload_messages.insert(0, {"role": "system", "content": system_prompt})
        body: dict[str, Any] = {
            "model": model or self.model,
            "messages": payload_messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            body["tools"] = tools
        body.update(self.extra_body)
        url = f"{self.base_url}/chat/completions"
        try:
            async with self._client.stream("POST", url, headers=self.headers, json=body) as response:
                if response.status_code >= 400:
                    await response.aread()
                    text = response.text[:500] if response.text else ""
                    if response.status_code == 429:
                        raise ModelThrottledError(
                            f"model gateway throttled the call: {text}",
                            status_code=429,
                            retry_after=_retry_after_from_headers(dict(response.headers)),
                        )
                    if response.status_code >= 500:
                        raise ModelTransportError(
                            f"model gateway answered {response.status_code}: {text}",
                            status_code=response.status_code,
                        )
                    raise ModelRequestError(
                        f"model gateway refused the request: {response.status_code}: {text}",
                        status_code=response.status_code,
                    )
                async for event in self._parse_stream(response, requested_model=body["model"]):
                    yield event
        except ModelError:
            raise
        except httpx.TimeoutException as exc:
            raise ModelTransportError(f"model request timed out: {exc}") from exc
        except httpx.HTTPError as exc:
            raise ModelTransportError(f"model connection failed: {exc}") from exc

    async def _parse_stream(
        self, response: httpx.Response, *, requested_model: str
    ) -> AsyncIterator[dict[str, Any]]:
        lines = response.aiter_lines().__aiter__()
        visible: list[str] = []
        reasoning: list[str] = []
        calls: dict[int, dict[str, str]] = {}
        usage: dict[str, int] = {}
        finish_reason = ""
        served_model = ""
        first = True
        while True:
            timeout = self.first_token_timeout if first else self.idle_timeout
            try:
                line = await asyncio.wait_for(lines.__anext__(), timeout=timeout)
            except StopAsyncIteration:
                break
            except (asyncio.TimeoutError, TimeoutError) as exc:
                stage = "first token" if first else "stream idle"
                raise ModelTransportError(f"model {stage} timed out after {timeout:.0f}s") from exc
            except httpx.HTTPError as exc:
                raise ModelTransportError(f"model stream broke: {exc}") from exc

            stripped = line.strip()
            if not stripped or not stripped.startswith("data:"):
                continue
            data = stripped[len("data:") :].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            if not isinstance(chunk, Mapping):
                continue
            if isinstance(chunk.get("model"), str) and chunk["model"] and not served_model:
                served_model = str(chunk["model"])
            chunk_usage = normalize_usage(chunk.get("usage"))
            if chunk_usage:
                usage = chunk_usage
            choices = chunk.get("choices")
            if not isinstance(choices, list) or not choices:
                continue
            choice = choices[0] if isinstance(choices[0], Mapping) else {}
            delta = choice.get("delta")
            if isinstance(delta, Mapping):
                text, thinking = _delta_text_and_reasoning(delta)
                if thinking:
                    reasoning.append(thinking)
                    yield {"type": "reasoning_delta", "content": thinking}
                if text:
                    visible.append(text)
                    yield {"type": "text_delta", "content": text}
                raw_calls = delta.get("tool_calls")
                if isinstance(raw_calls, list):
                    for item in raw_calls:
                        if not isinstance(item, Mapping):
                            continue
                        index = item.get("index", 0)
                        index = index if isinstance(index, int) else 0
                        call = calls.setdefault(index, {"id": "", "name": "", "arguments": ""})
                        observed_id = str(item.get("id") or "")
                        function = item.get("function") if isinstance(item.get("function"), Mapping) else {}
                        name = str(function.get("name") or "")
                        arguments = function.get("arguments")
                        if observed_id:
                            call["id"] = observed_id
                        if name:
                            call["name"] = name
                        if isinstance(arguments, str) and arguments:
                            call["arguments"] += arguments
                            yield {
                                "type": "tool_call_delta",
                                "index": index,
                                "id": call["id"] or f"call-{index}",
                                "name": call["name"],
                                "arguments": arguments,
                            }
                if text or thinking or raw_calls:
                    first = False
            reason = choice.get("finish_reason")
            if isinstance(reason, str) and reason:
                finish_reason = reason

        content = "".join(visible)
        if not content and not calls:
            raise ModelTransportError("model returned no assistant message")
        message: dict[str, Any] = {"role": "assistant", "content": content}
        if calls:
            message["tool_calls"] = [
                {
                    "id": call["id"] or f"call-{index}",
                    "type": "function",
                    "function": {"name": call["name"], "arguments": call["arguments"]},
                }
                for index, call in sorted(calls.items())
            ]
        if usage:
            message["usage"] = dict(usage)
        if finish_reason:
            message["finish_reason"] = finish_reason
        event: dict[str, Any] = {
            "type": "done",
            "message": message,
            "usage": dict(usage),
            "model": served_model or requested_model,
            "requested_model": requested_model,
        }
        yield event


__all__ = [
    "ModelClient",
    "ModelError",
    "ModelRequestError",
    "ModelThrottledError",
    "ModelTransportError",
    "OpenAIChatClient",
    "RetryPolicy",
    "is_retryable",
    "is_throttled",
    "normalize_usage",
    "retry_budget",
    "retry_delay_seconds",
]
