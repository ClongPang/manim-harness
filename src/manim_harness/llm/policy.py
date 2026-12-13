"""Transport-layer retry policy, telemetry, and exponential backoff execution."""

from __future__ import annotations

import random
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar

import litellm

litellm.suppress_debug_info = True

T = TypeVar("T")

NON_RETRYABLE_EXCEPTIONS: tuple[type[BaseException], ...] = (
    litellm.AuthenticationError,
    litellm.BadRequestError,
    ValueError,
    TypeError,
)

_NON_RETRYABLE_SUBSTRINGS = (
    "insufficient balance",
    "insufficient_quota",
    "invalid api key",
)


@dataclass(frozen=True)
class TransportRetryPolicy:
    """Per-request transport retry policy (network jitter, 429, 5xx, timeout)."""

    max_retries: int = 3
    base_delay: float = 2.0
    max_delay: float = 30.0
    jitter: float = 0.0
    timeout: float = 180.0


@dataclass(frozen=True)
class CallTelemetry:
    """Telemetry record emitted for a single model gateway request."""

    operation: str
    model: str
    attempts: int
    prompt_tokens: int
    completion_tokens: int
    elapsed_ms: float
    succeeded: bool
    error: str = ""
    task_id: str | None = None
    scene_id: str | None = None
    attempt: int | None = None
    stage: str | None = None


@dataclass(frozen=True)
class GatewayCallContext:
    task_id: str | None = None
    scene_id: str | None = None
    attempt: int | None = None
    stage: str | None = None
    calls: list[CallTelemetry] = field(default_factory=list, compare=False, repr=False)


def is_non_retryable(exc: BaseException) -> bool:
    """Return True if an exception indicates a permanent auth/billing/request error."""
    if isinstance(exc, NON_RETRYABLE_EXCEPTIONS):
        return True
    msg = str(exc).lower()
    return any(s in msg for s in _NON_RETRYABLE_SUBSTRINGS)


_is_non_retryable = is_non_retryable


def execute_with_retry(
    fn: Callable[[], T],
    *,
    policy: TransportRetryPolicy,
    operation: str = "llm",
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[T, int]:
    """Execute a callable with capped exponential backoff and fail-fast error guards.

    Returns ``(result, attempts_used)``.
    """
    attempts = max(1, policy.max_retries + 1)
    last_exc: BaseException | None = None
    for attempt in range(attempts):
        try:
            return fn(), attempt + 1
        except Exception as exc:
            if is_non_retryable(exc):
                raise
            last_exc = exc
            if attempt >= attempts - 1:
                raise
            delay = min(policy.max_delay, policy.base_delay * (2**attempt))
            if policy.jitter > 0:
                delay += random.uniform(0.0, policy.jitter)
            print(
                f"[{operation}-retry] attempt {attempt + 1}/{policy.max_retries} "
                f"failed ({type(exc).__name__}), retrying in {delay:.1f}s...",
                file=sys.stderr,
            )
            if delay > 0:
                sleep_fn(delay)
    assert last_exc is not None
    raise last_exc


def complete_with_retry(
    completion_fn: Callable[..., Any],
    kwargs: dict[str, Any],
    *,
    max_retries: int = 3,
    base_delay: float = 2.0,
    max_delay: float = 30.0,
    jitter: float = 0.0,
) -> tuple[str, int, int]:
    """Call a LiteLLM-compatible completion function with exponential backoff."""
    policy = TransportRetryPolicy(
        max_retries=max_retries,
        base_delay=base_delay,
        max_delay=max_delay,
        jitter=jitter,
    )
    response, _ = execute_with_retry(
        lambda: completion_fn(**kwargs),
        policy=policy,
        operation="llm",
    )
    content = response.choices[0].message.content or ""
    usage = getattr(response, "usage", None)
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    return content, prompt_tokens, completion_tokens
