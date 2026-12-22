"""Model failure vocabulary and retry policy (pure domain logic)."""

from __future__ import annotations

import random
from dataclasses import dataclass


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


__all__ = [
    "ModelError",
    "ModelRequestError",
    "ModelThrottledError",
    "ModelTransportError",
    "RetryPolicy",
    "is_retryable",
    "is_throttled",
    "retry_budget",
    "retry_delay_seconds",
]
