"""Shared transient retry helper for LiteLLM API calls."""

from __future__ import annotations

import sys
import time
from typing import Any, Callable

import litellm

litellm.suppress_debug_info = True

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


def _is_non_retryable(exc: BaseException) -> bool:
    if isinstance(exc, NON_RETRYABLE_EXCEPTIONS):
        return True
    msg = str(exc).lower()
    return any(s in msg for s in _NON_RETRYABLE_SUBSTRINGS)


def complete_with_retry(
    completion_fn: Callable[..., Any],
    kwargs: dict[str, Any],
    *,
    max_retries: int = 3,
    base_delay: float = 2.0,
) -> tuple[str, int, int]:
    """Call a LiteLLM-compatible completion function with exponential backoff.

    Retries transient connection, timeout, rate-limit, and server errors up to
    ``max_retries`` times while immediately re-raising non-retryable auth,
    balance/quota, or invalid-request errors.
    """
    attempts = max(1, max_retries + 1)
    last_exc: BaseException | None = None
    for attempt in range(attempts):
        try:
            response = completion_fn(**kwargs)
            content = response.choices[0].message.content or ""
            usage = getattr(response, "usage", None)
            prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
            completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
            return content, prompt_tokens, completion_tokens
        except Exception as exc:  # noqa: BLE001
            if _is_non_retryable(exc):
                raise
            last_exc = exc
            if attempt >= attempts - 1:
                raise
            delay = base_delay * (2**attempt)
            print(
                f"[llm-retry] attempt {attempt + 1}/{max_retries} failed ({type(exc).__name__}), "
                f"retrying in {delay:.1f}s...",
                file=sys.stderr,
            )
            if delay > 0:
                time.sleep(delay)
    assert last_exc is not None
    raise last_exc
