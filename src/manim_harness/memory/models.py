"""Data models and embedding client for dual-channel episodic memory."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, Field

from manim_harness.llm import ModelGateway, TransportRetryPolicy


class MemoryEntry(BaseModel):
    """Single episodic memory item stored in M+ or M-."""

    id: int
    channel: Literal["positive", "negative"]
    topic: str
    error_type: str = ""
    rule_or_pattern: str
    code_snippet: str = ""
    score: int = 8
    hits: int = 0
    used_success: int = 0
    used_fail: int = 0
    created_at: str


class CandidateMemory(BaseModel, frozen=True):
    """A read-only retrieval result before the injection decision."""

    entry: MemoryEntry
    gate_relevance: float
    rank_score: float


AcceptedMemory = tuple[MemoryEntry, bool]  # entry, include_code


Embedder = Callable[[str], list[float] | None]


class LiteLLMEmbedder:
    """OpenAI-compatible embedding client backed by ModelGateway transport retry."""

    def __init__(
        self,
        model: str,
        api_key: str,
        api_base: str | None = None,
        timeout: float = 30.0,
        max_api_retries: int = 2,
        retry_base_delay: float = 1.0,
        gateway: ModelGateway | None = None,
        retry_policy: TransportRetryPolicy | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.api_base = api_base
        self.timeout = timeout
        if gateway is None:
            default_policy = retry_policy or TransportRetryPolicy(
                max_retries=max_api_retries,
                base_delay=retry_base_delay,
                timeout=timeout,
            )
            self.gateway = ModelGateway(embedding_policy=default_policy)
        else:
            self.gateway = gateway
        self.retry_policy = retry_policy

    def __call__(self, text: str) -> list[float] | None:
        return self.gateway.embed(
            text,
            self.model,
            api_key=self.api_key,
            api_base=self.api_base,
            policy=self.retry_policy,
        )


class RetrievedMemories(BaseModel):
    """Top-K retrieved positive references and negative pitfalls."""

    positives: list[MemoryEntry] = Field(default_factory=list)
    negatives: list[MemoryEntry] = Field(default_factory=list)
    formatted_context: str = ""
