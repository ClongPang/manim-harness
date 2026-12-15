"""LLM client protocol and default LiteLLM implementation backed by ModelGateway."""

from __future__ import annotations

from typing import Protocol

from manim_harness.llm import ModelGateway, TransportRetryPolicy


class LLMClient(Protocol):
    """Minimal chat completion interface so graph tests can inject fake clients."""

    def complete(self, messages: list[dict[str, str]], model: str) -> tuple[str, int, int]:
        """Return (text, prompt_tokens, completion_tokens)."""
        ...


class LiteLLMClient:
    """Default LLM client delegating transport retry and telemetry to ModelGateway."""

    def __init__(
        self,
        temperature: float = 0.2,
        max_api_retries: int = 3,
        retry_base_delay: float = 2.0,
        timeout: float = 180.0,
        gateway: ModelGateway | None = None,
        retry_policy: TransportRetryPolicy | None = None,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> None:
        self.temperature = temperature
        self.max_api_retries = max_api_retries
        self.retry_base_delay = retry_base_delay
        self.timeout = timeout
        self.api_key = api_key
        self.api_base = api_base
        if gateway is None:
            default_policy = retry_policy or TransportRetryPolicy(
                max_retries=max_api_retries,
                base_delay=retry_base_delay,
                timeout=timeout,
            )
            self.gateway = ModelGateway(chat_policy=default_policy)
        else:
            self.gateway = gateway
        self.retry_policy = retry_policy

    def complete(self, messages: list[dict[str, str]], model: str) -> tuple[str, int, int]:
        return self.gateway.chat(
            messages,
            model,
            api_key=self.api_key,
            api_base=self.api_base,
            temperature=self.temperature,
            policy=self.retry_policy,
        )
