"""Batch evaluation runner and comparison reporting for manim-harness."""

from manim_harness.eval.runner import (
    BenchmarkTask,
    EvalSummary,
    TaskEvalResult,
    load_benchmark,
    render_comparison_markdown,
    run_benchmark,
)

__all__ = [
    "BenchmarkTask",
    "EvalSummary",
    "TaskEvalResult",
    "load_benchmark",
    "render_comparison_markdown",
    "run_benchmark",
]
