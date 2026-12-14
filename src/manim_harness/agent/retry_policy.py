"""L2 per-stage semantic repair budgets and L3 global run-cost circuit breaker."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

RetryStage = Literal["precheck", "render", "layout", "vlm", "duration"]


@dataclass(frozen=True)
class StageRetryPolicy:
    """Decoupled semantic repair budget per verification stage + global run fuse.

    When stage-specific limits are ``None``, only ``max_total_attempts`` (and optional
    ``max_total_tokens``) apply, preserving legacy single-counter behavior.
    """

    max_total_attempts: int = 3
    precheck_max_retries: int | None = None
    render_max_retries: int | None = None
    layout_max_retries: int | None = None
    vlm_max_retries: int | None = None
    duration_max_retries: int | None = None
    max_total_tokens: int | None = None

    @classmethod
    def decoupled_default(
        cls,
        *,
        max_total_attempts: int = 6,
        max_total_tokens: int | None = None,
    ) -> StageRetryPolicy:
        """Return recommended decoupled budgets so cheap AST prechecks never starve render/VLM."""
        return cls(
            max_total_attempts=max_total_attempts,
            precheck_max_retries=2,
            render_max_retries=3,
            layout_max_retries=2,
            vlm_max_retries=2,
            duration_max_retries=1,
            max_total_tokens=max_total_tokens,
        )

    def stage_limit(self, stage: RetryStage) -> int | None:
        """Return configured retry budget for a given stage, or None if unbounded."""
        return {
            "precheck": self.precheck_max_retries,
            "render": self.render_max_retries,
            "layout": self.layout_max_retries,
            "vlm": self.vlm_max_retries,
            "duration": self.duration_max_retries,
        }[stage]

    def token_budget_reason(self, total_tokens: int) -> str:
        """Check the run budget before starting another model request."""
        if self.max_total_tokens is not None and total_tokens >= self.max_total_tokens:
            return f"token_budget_exceeded ({total_tokens}/{self.max_total_tokens})"
        return ""

    def can_retry(
        self,
        *,
        stage: RetryStage,
        stage_failures: int,
        total_attempts: int,
        total_tokens: int = 0,
    ) -> tuple[bool, str]:
        """Evaluate L3 token/attempt fuses and L2 stage budget; return (allowed, reason)."""
        reason = self.token_budget_reason(total_tokens)
        if reason:
            return False, reason

        limit = self.stage_limit(stage)
        if limit is not None and stage_failures > limit:
            retries_used = 0 if limit == 0 else stage_failures - 1
            return False, f"{stage}_retry_budget_exhausted ({retries_used}/{limit} retries)"

        if total_attempts >= self.max_total_attempts:
            return False, f"max_total_attempts_reached ({total_attempts}/{self.max_total_attempts})"

        return True, ""
