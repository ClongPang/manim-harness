"""Public evaluation facade for deterministic trajectory attribution."""

from enum import StrEnum

from manim_harness.agent.trajectory import build_attribution


class FailureCategory(StrEnum):
    AST_PRECHECK = "ast_precheck"
    LATEX_COMPILE = "latex_compile"
    MANIM_RUNTIME = "manim_runtime"
    SANDBOX_TIMEOUT = "sandbox_timeout"
    LAYOUT_OVERLAP = "layout_overlap"
    DURATION_OVERFLOW = "duration_overflow"
    VLM_REJECT = "vlm_reject"
    TOKEN_BUDGET_EXCEEDED = "token_budget_exceeded"
    INFRA_OR_LLM = "infra_or_llm"
    CANCELLED = "cancelled"
    UNKNOWN = "unknown"


__all__ = ["FailureCategory", "build_attribution"]
