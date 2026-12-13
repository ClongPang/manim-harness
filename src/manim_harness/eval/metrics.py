"""Pure statistical and summary aggregation helpers for benchmark evaluation."""

from __future__ import annotations

import math

from manim_harness.eval.models import EvalSummary, TaskEvalResult


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Compute Wilson score confidence interval (lo, hi) in [0.0, 1.0]."""
    if total <= 0:
        return 0.0, 0.0
    p = max(0.0, min(1.0, successes / total))
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def effective_render_pass_stats(summary: EvalSummary) -> tuple[int, int, float]:
    """Compute (passed_count, total, rate) for renderability across old or new summaries."""
    total = summary.total_tasks or len(summary.results)
    if not summary.results:
        rate = summary.render_pass_rate or 0.0
        return round(rate * total), total, rate
    cnt = sum(
        1
        for r in summary.results
        if (
            r.render_passed
            if r.render_passed is not None
            else (bool(r.video_path) and r.status != "error")
        )
    )
    return cnt, total, round(cnt / (total or 1), 4)


def effective_visual_pass_stats(summary: EvalSummary) -> tuple[int, int, float] | None:
    """Compute (passed_count, total_tasks, rate) with denominator locked to all N tasks."""
    total = summary.total_tasks or len(summary.results)
    if not summary.results:
        if summary.visual_pass_rate is not None:
            return round(summary.visual_pass_rate * total), total, summary.visual_pass_rate
        return None
    has_any_grade = any(
        r.visual_passed is not None or r.vlm_score is not None for r in summary.results
    )
    if not has_any_grade:
        if summary.visual_pass_rate is not None:
            return round(summary.visual_pass_rate * total), total, summary.visual_pass_rate
        return None
    cnt = sum(
        1
        for r in summary.results
        if (
            r.visual_passed
            if r.visual_passed is not None
            else (r.passed if r.vlm_score is not None else False)
        )
    )
    return cnt, total, round(cnt / (total or 1), 4)


def effective_avg_visual_score(summary: EvalSummary) -> float | None:
    """Compute average VLM score with denominator locked to all N tasks (unscored = 0)."""
    if effective_visual_pass_stats(summary) is None:
        return None
    if not summary.results:
        return summary.avg_vlm_score
    total = summary.total_tasks or len(summary.results)
    return round(sum((r.vlm_score or 0) for r in summary.results) / (total or 1), 2)


def refresh_summary_aggregates(summary: EvalSummary) -> None:
    """Recompute render_pass_rate, visual_pass_rate, and avg_vlm_score in place."""
    _, _, r_rate = effective_render_pass_stats(summary)
    summary.render_pass_rate = r_rate
    v_stats = effective_visual_pass_stats(summary)
    summary.visual_pass_rate = v_stats[2] if v_stats is not None else None
    summary.avg_vlm_score = effective_avg_visual_score(summary)


def build_eval_summary(
    resolved_variant: str,
    model: str,
    results: list[TaskEvalResult],
    *,
    benchmark_name: str | None = None,
    memory_frozen: bool | None = None,
    memory_entries_at_start: int | None = None,
    expected_total: int | None = None,
) -> EvalSummary:
    """Construct an EvalSummary from per-task evaluation results."""
    total = expected_total if expected_total is not None else len(results)
    passed_count = sum(1 for r in results if r.passed)
    pass_at_1_count = sum(1 for r in results if r.passed_at_1)
    probed = [r for r in results if r.zero_overlap is not None]
    zero_overlap_rate = (
        round(sum(1 for r in probed if r.zero_overlap) / len(probed), 4) if probed else None
    )
    denom = total or 1
    summary = EvalSummary(
        variant=resolved_variant,
        model=model,
        total_tasks=total,
        passed_count=passed_count,
        pass_at_1_count=pass_at_1_count,
        pass_at_1_rate=round(pass_at_1_count / denom, 4),
        pass_overall_rate=round(passed_count / denom, 4),
        avg_attempts=round(sum(r.attempts for r in results) / denom, 3),
        total_precheck_catches=sum(r.precheck_catches for r in results),
        avg_precheck_ms=round(sum(r.precheck_ms_total for r in results) / denom, 3),
        total_layout_probe_catches=sum(r.layout_probe_catches for r in results),
        zero_overlap_rate=zero_overlap_rate,
        total_vlm_rejections=sum(r.vlm_rejections for r in results),
        avg_vlm_score=None,
        total_memory_hits=sum(r.memory_hits for r in results),
        total_memory_saved=sum(r.memory_saved for r in results),
        avg_render_seconds=round(sum(r.render_seconds for r in results) / denom, 3),
        total_prompt_tokens=sum(r.prompt_tokens for r in results),
        total_completion_tokens=sum(r.completion_tokens for r in results),
        benchmark_name=benchmark_name,
        memory_frozen=memory_frozen,
        memory_entries_at_start=memory_entries_at_start,
        results=list(results),
    )
    refresh_summary_aggregates(summary)
    for r in results:
        attr = r.attribution
        if attr is not None:
            if not r.passed and attr.terminal_failure_category:
                key = attr.terminal_failure_category
                summary.failure_category_counts[key] = (
                    summary.failure_category_counts.get(key, 0) + 1
                )
            for key in attr.recovered_stages:
                summary.recovered_stage_counts[key] = summary.recovered_stage_counts.get(key, 0) + 1
            for key in attr.diagnostic_flags:
                summary.diagnostic_flag_counts[key] = summary.diagnostic_flag_counts.get(key, 0) + 1
        for key, value in r.stage_latency_ms.items():
            summary.stage_latency_ms[key] = round(summary.stage_latency_ms.get(key, 0) + value, 3)
        for key, value in r.stage_tokens.items():
            summary.stage_tokens[key] = summary.stage_tokens.get(key, 0) + value
    return summary


_refresh_summary_aggregates = refresh_summary_aggregates
_build_eval_summary = build_eval_summary
