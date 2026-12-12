"""Batch evaluation runner, metrics, offline judging, and reporting for manim-harness."""

from manim_harness.eval.runner import (
    BenchmarkTask,
    EvalSummary,
    TaskEvalResult,
    TaskJudgeResult,
    VariantJudgeSummary,
    effective_avg_visual_score,
    effective_render_pass_stats,
    effective_visual_pass_stats,
    grade_summary_with_vlm,
    load_benchmark,
    load_eval_summaries,
    load_variant_judge,
    render_ablation_markdown,
    render_comparison_markdown,
    run_benchmark,
    wilson_ci,
)

__all__ = [
    "BenchmarkTask",
    "EvalSummary",
    "TaskEvalResult",
    "TaskJudgeResult",
    "VariantJudgeSummary",
    "effective_avg_visual_score",
    "effective_render_pass_stats",
    "effective_visual_pass_stats",
    "grade_summary_with_vlm",
    "load_benchmark",
    "load_eval_summaries",
    "load_variant_judge",
    "render_ablation_markdown",
    "render_comparison_markdown",
    "run_benchmark",
    "wilson_ci",
]
