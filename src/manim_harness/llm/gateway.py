"""Unified L1 ModelGateway managing chat, vision, and embedding requests."""

from __future__ import annotations

import threading
import time
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from typing import Any

import litellm

from manim_harness.llm.policy import (
    CallTelemetry,
    GatewayCallContext,
    TransportRetryPolicy,
    execute_with_retry,
)

_CALL_CONTEXT: ContextVar[GatewayCallContext | None] = ContextVar(
    "gateway_call_context", default=None
)


@contextmanager
def gateway_call_context(
    *,
    task_id: str | None = None,
    scene_id: str | None = None,
    attempt: int | None = None,
    stage: str | None = None,
):
    """Collect calls made in one node, isolated across concurrent tasks."""
    context = GatewayCallContext(task_id=task_id, scene_id=scene_id, attempt=attempt, stage=stage)
    token = _CALL_CONTEXT.set(context)
    try:
        yield context.calls
    finally:
        _CALL_CONTEXT.reset(token)


class ModelGateway:
    """Centralized L1 gateway with per-modality transport retry and thread-safe telemetry."""

    def __init__(
        self,
        *,
        chat_policy: TransportRetryPolicy | None = None,
        vision_policy: TransportRetryPolicy | None = None,
        embedding_policy: TransportRetryPolicy | None = None,
        max_telemetry: int = 1000,
    ) -> None:
        self.chat_policy = chat_policy or TransportRetryPolicy(
            max_retries=3,
            base_delay=2.0,
            timeout=180.0,
        )
        self.vision_policy = vision_policy or TransportRetryPolicy(
            max_retries=3,
            base_delay=2.0,
            timeout=120.0,
        )
        self.embedding_policy = embedding_policy or TransportRetryPolicy(
            max_retries=2,
            base_delay=1.0,
            timeout=30.0,
        )
        self._lock = threading.Lock()
        self._telemetry: deque[CallTelemetry] = deque(maxlen=max(1, max_telemetry))
        self._total_calls = 0
        self._total_retries = 0
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0
        self._total_elapsed_ms = 0.0
        self._by_operation: dict[str, dict[str, Any]] = {}

    def record(self, item: CallTelemetry) -> None:
        """Append a telemetry record and update O(1) running totals thread-safely."""
        context = _CALL_CONTEXT.get()
        if context is not None:
            item = replace(
                item,
                task_id=context.task_id,
                scene_id=context.scene_id,
                attempt=context.attempt,
                stage=context.stage,
            )
            context.calls.append(item)
        retries = max(0, item.attempts - 1)
        with self._lock:
            self._telemetry.append(item)
            self._total_calls += 1
            self._total_retries += retries
            self._total_prompt_tokens += item.prompt_tokens
            self._total_completion_tokens += item.completion_tokens
            self._total_elapsed_ms += item.elapsed_ms
            bucket = self._by_operation.setdefault(
                item.operation,
                {
                    "calls": 0,
                    "succeeded": 0,
                    "failed": 0,
                    "retries": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "elapsed_ms": 0.0,
                },
            )
            bucket["calls"] += 1
            bucket["succeeded" if item.succeeded else "failed"] += 1
            bucket["retries"] += retries
            bucket["prompt_tokens"] += item.prompt_tokens
            bucket["completion_tokens"] += item.completion_tokens
            bucket["elapsed_ms"] = round(bucket["elapsed_ms"] + item.elapsed_ms, 2)

    @property
    def telemetry(self) -> list[CallTelemetry]:
        """Return a snapshot list of recent call telemetry."""
        with self._lock:
            return list(self._telemetry)

    def stats(self) -> dict[str, Any]:
        """Return O(1) aggregated call counts, retries, token totals, and latency."""
        with self._lock:
            return {
                "total_calls": self._total_calls,
                "total_retries": self._total_retries,
                "total_prompt_tokens": self._total_prompt_tokens,
                "total_completion_tokens": self._total_completion_tokens,
                "total_elapsed_ms": round(self._total_elapsed_ms, 2),
                "by_operation": {k: dict(v) for k, v in self._by_operation.items()},
            }

    def chat(
        self,
        messages: list[dict[str, Any]],
        model: str,
        *,
        api_key: str | None = None,
        api_base: str | None = None,
        temperature: float = 0.2,
        policy: TransportRetryPolicy | None = None,
    ) -> tuple[str, int, int]:
        """Execute a chat completion with independent transport retry and telemetry."""
        eff = policy or self.chat_policy
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "timeout": eff.timeout,
        }
        if api_key:
            kwargs["api_key"] = api_key
        if api_base:
            kwargs["api_base"] = api_base
        return self._run_completion(
            operation="chat",
            model=model,
            kwargs=kwargs,
            policy=eff,
        )

    def vision(
        self,
        messages: list[dict[str, Any]],
        model: str,
        *,
        api_key: str,
        api_base: str | None = None,
        temperature: float = 0.1,
        policy: TransportRetryPolicy | None = None,
    ) -> tuple[str, int, int]:
        """Execute a multimodal vision completion with independent transport retry and telemetry."""
        eff = policy or self.vision_policy
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "api_key": api_key,
            "temperature": temperature,
            "timeout": eff.timeout,
        }
        if api_base:
            kwargs["api_base"] = api_base
        return self._run_completion(
            operation="vision",
            model=model,
            kwargs=kwargs,
            policy=eff,
        )

    def _run_completion(
        self,
        *,
        operation: str,
        model: str,
        kwargs: dict[str, Any],
        policy: TransportRetryPolicy,
    ) -> tuple[str, int, int]:
        t0 = time.perf_counter()
        attempt_count = 0

        def _call() -> Any:
            nonlocal attempt_count
            attempt_count += 1
            return litellm.completion(**kwargs)

        try:
            response, attempts = execute_with_retry(
                _call,
                policy=policy,
                operation=operation,
            )
            content = response.choices[0].message.content or ""
            usage = getattr(response, "usage", None)
            p_toks = int(getattr(usage, "prompt_tokens", 0) or 0)
            c_toks = int(getattr(usage, "completion_tokens", 0) or 0)
            self.record(
                CallTelemetry(
                    operation=operation,
                    model=model,
                    attempts=attempts,
                    prompt_tokens=p_toks,
                    completion_tokens=c_toks,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    succeeded=True,
                )
            )
            return content, p_toks, c_toks
        except Exception as exc:
            self.record(
                CallTelemetry(
                    operation=operation,
                    model=model,
                    attempts=max(1, attempt_count),
                    prompt_tokens=0,
                    completion_tokens=0,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    succeeded=False,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            raise

    def embed(
        self,
        text: str,
        model: str,
        *,
        api_key: str,
        api_base: str | None = None,
        policy: TransportRetryPolicy | None = None,
    ) -> list[float] | None:
        """Execute an embedding request with transport retry; return None on unrecoverable failure."""
        if not text.strip() or not api_key.strip():
            return None
        eff = policy or self.embedding_policy
        kwargs: dict[str, Any] = {
            "model": model,
            "input": [text[:4000]],
            "api_key": api_key,
            "timeout": eff.timeout,
        }
        if api_base:
            kwargs["api_base"] = api_base
        t0 = time.perf_counter()
        attempt_count = 0

        def _call() -> Any:
            nonlocal attempt_count
            attempt_count += 1
            return litellm.embedding(**kwargs)

        try:
            resp, attempts = execute_with_retry(
                _call,
                policy=eff,
                operation="embedding",
            )
            data = resp.data[0]
            emb = data["embedding"] if isinstance(data, dict) else data.embedding
            vec = [float(x) for x in emb]
            usage = getattr(resp, "usage", None)
            p_toks = int(getattr(usage, "prompt_tokens", 0) or 0)
            self.record(
                CallTelemetry(
                    operation="embedding",
                    model=model,
                    attempts=attempts,
                    prompt_tokens=p_toks,
                    completion_tokens=0,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    succeeded=True,
                )
            )
            return vec
        except Exception as exc:  # noqa: BLE001
            self.record(
                CallTelemetry(
                    operation="embedding",
                    model=model,
                    attempts=max(1, attempt_count),
                    prompt_tokens=0,
                    completion_tokens=0,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    succeeded=False,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            return None
