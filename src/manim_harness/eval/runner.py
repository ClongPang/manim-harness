"""Stratified benchmark loader, batch evaluator, and facade re-exports."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from manim_harness.agent.graph import LLMClient, StageRetryPolicy, run_pipeline
from manim_harness.eval.judge import (
    _apply_variant_judge,
    grade_summary_with_vlm,
    load_eval_summaries,
    load_variant_judge,
)
from manim_harness.eval.metrics import (
    _build_eval_summary,
    _refresh_summary_aggregates,
    build_eval_summary,
    effective_avg_visual_score,
    effective_render_pass_stats,
    effective_visual_pass_stats,
    wilson_ci,
)
from manim_harness.eval.models import (
    BenchmarkTask,
    EvalSummary,
    TaskEvalResult,
    TaskJudgeResult,
    VariantJudgeSummary,
)
from manim_harness.eval.reporting import (
    _render_single_variant_markdown,
    render_ablation_markdown,
    render_comparison_markdown,
    render_single_variant_markdown,
)
from manim_harness.memory.episodic_memory import DualChannelMemoryBank
from manim_harness.sandbox.docker_runner import DockerSandboxRunner
from manim_harness.verify.vlm_reviewer import VLMVisualReviewer


def load_benchmark(
    path: Path,
    limit: int | None = None,
    difficulties: list[str] | None = None,
    categories: list[str] | None = None,
    offset: int = 0,
    task_ids: list[str] | None = None,
) -> list[BenchmarkTask]:
    """Load benchmark tasks from JSON with difficulty/category/id/offset/count filters."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    tasks = [BenchmarkTask.model_validate(item) for item in raw]
    if difficulties:
        allowed = {d.strip().lower() for d in difficulties if d.strip()}
        tasks = [t for t in tasks if t.difficulty.lower() in allowed]
    if categories:
        allowed_cats = {c.strip().lower() for c in categories if c.strip()}
        tasks = [t for t in tasks if t.category.lower() in allowed_cats]
    if task_ids:
        wanted = {i.strip() for i in task_ids if i.strip()}
        tasks = [t for t in tasks if t.id in wanted]
    if offset > 0:
        tasks = tasks[offset:]
    if limit is not None and limit >= 0:
        tasks = tasks[:limit]
    return tasks


def _persist_eval_summary(variant_dir: Path, summary: EvalSummary) -> None:
    variant_dir.mkdir(parents=True, exist_ok=True)
    (variant_dir / "summary.json").write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    (variant_dir / "report.md").write_text(
        render_single_variant_markdown(summary),
        encoding="utf-8",
    )


def _resolve_variant_name(
    variant: str | None,
    *,
    enable_precheck: bool,
    enable_layout_probe: bool,
    enable_vlm_review: bool,
    enable_memory: bool,
) -> str:
    if variant:
        return variant
    if enable_memory:
        return "v3"
    if enable_layout_probe or enable_vlm_review:
        return "v2"
    if enable_precheck:
        return "v1"
    return "v0"


def _error_task_result(
    task: BenchmarkTask,
    exc: Exception,
    *,
    enable_vlm_review: bool,
) -> TaskEvalResult:
    return TaskEvalResult(
        task_id=task.id,
        difficulty=task.difficulty,
        category=task.category,
        status="error",
        passed=False,
        passed_at_1=False,
        attempts=0,
        precheck_catches=0,
        precheck_ms_total=0.0,
        layout_probe_catches=0,
        zero_overlap=None,
        vlm_rejections=0,
        vlm_score=None,
        memory_hits=0,
        memory_saved=0,
        render_seconds=0.0,
        prompt_tokens=0,
        completion_tokens=0,
        video_path=None,
        last_error=f"{type(exc).__name__}: {exc}",
        render_passed=False,
        visual_passed=False if enable_vlm_review else None,
    )


def _state_to_task_result(task: BenchmarkTask, state: dict[str, Any]) -> TaskEvalResult:
    history = state.get("history", [])
    render_seconds = sum(
        float(step.get("duration_seconds", 0.0) or 0.0)
        for step in history
        if step.get("stage", "render") == "render"
    )
    status = str(state.get("status", "unknown"))
    attempts = int(state.get("attempt", 0) or 0)
    passed = status == "succeeded"
    passed_at_1 = passed and attempts == 1

    layout_passed = state.get("layout_passed")
    zero_overlap: bool | None
    if layout_passed is None:
        zero_overlap = None
    else:
        zero_overlap = passed and bool(layout_passed)

    raw_vlm_score = state.get("last_vlm_score")
    render_passed = bool(state.get("video_path")) and status != "error"
    visual_passed: bool | None = passed if raw_vlm_score is not None else None
    mem_hits = int(state.get("memory_pos_hits", 0) or 0) + int(
        state.get("memory_neg_hits", 0) or 0
    )
    mem_saved = int(state.get("memory_saved_pos", 0) or 0) + int(
        state.get("memory_saved_neg", 0) or 0
    )

    return TaskEvalResult(
        task_id=task.id,
        difficulty=task.difficulty,
        category=task.category,
        status=status,
        passed=passed,
        passed_at_1=passed_at_1,
        attempts=attempts,
        precheck_catches=int(state.get("precheck_catches", 0) or 0),
        precheck_ms_total=round(float(state.get("precheck_ms_total", 0.0) or 0.0), 3),
        layout_probe_catches=int(state.get("layout_probe_catches", 0) or 0),
        zero_overlap=zero_overlap,
        vlm_rejections=int(state.get("vlm_rejections", 0) or 0),
        vlm_score=int(raw_vlm_score) if raw_vlm_score is not None else None,
        memory_hits=mem_hits,
        memory_saved=mem_saved,
        render_seconds=round(render_seconds, 3),
        prompt_tokens=int(state.get("total_prompt_tokens", 0) or 0),
        completion_tokens=int(state.get("total_completion_tokens", 0) or 0),
        video_path=state.get("video_path"),
        last_error=str(state.get("last_error", "") or ""),
        render_passed=render_passed,
        visual_passed=visual_passed,
    )


def run_benchmark(
    tasks: list[BenchmarkTask],
    output_dir: Path,
    runner: DockerSandboxRunner,
    llm_client: LLMClient | None = None,
    vlm_reviewer: VLMVisualReviewer | None = None,
    memory_bank: DualChannelMemoryBank | None = None,
    model: str = "deepseek/deepseek-chat",
    max_retries: int = 3,
    enable_precheck: bool = False,
    enable_layout_probe: bool = False,
    enable_vlm_review: bool = False,
    enable_memory: bool = False,
    memory_top_k_pos: int = 2,
    memory_top_k_neg: int = 3,
    memory_min_relevance: float = 0.25,
    variant: str | None = None,
    pipeline_fn: Callable[..., dict[str, Any]] | None = None,
    resume: bool = False,
    freeze_memory: bool = False,
    benchmark_name: str | None = None,
    retry_policy: StageRetryPolicy | None = None,
) -> EvalSummary:
    """Execute a list of benchmark tasks and write summary.json and report.md."""
    resolved_variant = _resolve_variant_name(
        variant,
        enable_precheck=enable_precheck,
        enable_layout_probe=enable_layout_probe,
        enable_vlm_review=enable_vlm_review,
        enable_memory=enable_memory,
    )

    variant_dir = output_dir / resolved_variant
    variant_dir.mkdir(parents=True, exist_ok=True)

    cached_by_id: dict[str, TaskEvalResult] = {}
    summary_path = variant_dir / "summary.json"
    if resume and summary_path.exists():
        prev = EvalSummary.model_validate_json(summary_path.read_text(encoding="utf-8"))
        cached_by_id = {r.task_id: r for r in prev.results if r.status != "error"}

    memory_entries_at_start = (
        int(memory_bank.stats().get("total_count", 0))
        if (enable_memory and memory_bank is not None)
        else None
    )
    memory_frozen_flag: bool | None = freeze_memory if enable_memory else None

    def _summarize(res_list: list[TaskEvalResult]) -> EvalSummary:
        return build_eval_summary(
            resolved_variant,
            model,
            res_list,
            benchmark_name=benchmark_name,
            memory_frozen=memory_frozen_flag,
            memory_entries_at_start=memory_entries_at_start,
        )

    results: list[TaskEvalResult] = []
    for task in tasks:
        if task.id in cached_by_id:
            results.append(cached_by_id[task.id])
            continue
        task_dir = variant_dir / task.id
        try:
            if pipeline_fn is not None:
                state = pipeline_fn(
                    prompt=task.prompt,
                    output_dir=task_dir,
                    runner=runner,
                    llm_client=llm_client,
                    model=model,
                    max_retries=max_retries,
                    enable_precheck=enable_precheck,
                    enable_layout_probe=enable_layout_probe,
                    enable_vlm_review=enable_vlm_review,
                    enable_memory=enable_memory,
                )
            else:
                state = run_pipeline(
                    prompt=task.prompt,
                    output_dir=task_dir,
                    runner=runner,
                    llm_client=llm_client,
                    vlm_reviewer=vlm_reviewer,
                    memory_bank=memory_bank,
                    model=model,
                    max_retries=max_retries,
                    enable_precheck=enable_precheck,
                    enable_layout_probe=enable_layout_probe,
                    enable_vlm_review=enable_vlm_review,
                    enable_memory=enable_memory,
                    memory_top_k_pos=memory_top_k_pos,
                    memory_top_k_neg=memory_top_k_neg,
                    memory_min_relevance=memory_min_relevance,
                    freeze_memory=freeze_memory,
                    retry_policy=retry_policy,
                )
        except Exception as exc:  # noqa: BLE001
            results.append(_error_task_result(task, exc, enable_vlm_review=enable_vlm_review))
            _persist_eval_summary(variant_dir, _summarize(results))
            continue

        results.append(_state_to_task_result(task, state))
        _persist_eval_summary(variant_dir, _summarize(results))

    summary = _summarize(results)
    _persist_eval_summary(variant_dir, summary)
    return summary


__all__ = [
    "BenchmarkTask",
    "EvalSummary",
    "TaskEvalResult",
    "TaskJudgeResult",
    "VariantJudgeSummary",
    "_apply_variant_judge",
    "_build_eval_summary",
    "_refresh_summary_aggregates",
    "_render_single_variant_markdown",
    "effective_avg_visual_score",
    "effective_render_pass_stats",
    "effective_visual_pass_stats",
    "grade_summary_with_vlm",
    "load_benchmark",
    "load_eval_summaries",
    "load_variant_judge",
    "render_ablation_markdown",
    "render_comparison_markdown",
    "render_single_variant_markdown",
    "run_benchmark",
    "wilson_ci",
]
