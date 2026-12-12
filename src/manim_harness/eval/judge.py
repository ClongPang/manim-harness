"""Offline unified VLM judging and summary overlay persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from manim_harness.eval.models import (
    BenchmarkTask,
    EvalSummary,
    TaskJudgeResult,
    VariantJudgeSummary,
)
from manim_harness.eval.reporting import render_single_variant_markdown
from manim_harness.verify.vlm_reviewer import VLMVisualReviewer


def load_variant_judge(eval_dir: Path, variant: str) -> VariantJudgeSummary | None:
    """Load cached external judge.json for a variant if present."""
    judge_path = eval_dir / variant / "judge.json"
    if judge_path.exists():
        return VariantJudgeSummary.model_validate_json(judge_path.read_text(encoding="utf-8"))
    return None


def apply_variant_judge(summary: EvalSummary, judge: VariantJudgeSummary) -> EvalSummary:
    """Overlay external judge.json metrics onto an in-memory EvalSummary without altering raw run fields."""
    by_id = {j.task_id: j for j in judge.results}
    for r in summary.results:
        j = by_id.get(r.task_id)
        if j is not None:
            r.render_passed = j.render_passed
            r.visual_passed = j.visual_passed
            r.vlm_score = j.vlm_score
    summary.judge_model = judge.judge_model
    summary.render_pass_rate = judge.render_pass_rate
    summary.visual_pass_rate = judge.visual_pass_rate
    summary.avg_vlm_score = judge.avg_vlm_score
    return summary


_apply_variant_judge = apply_variant_judge


def grade_summary_with_vlm(
    summary: EvalSummary,
    tasks_by_id: dict[str, BenchmarkTask],
    vlm_reviewer: VLMVisualReviewer,
    eval_dir: Path,
    force: bool = False,
    judge_model: str | None = None,
) -> EvalSummary:
    """Offline unified VLM grading saved to judge.json without overwriting raw summary.json."""
    graded_summary = summary.model_copy(deep=True)
    existing_judge = None if force else load_variant_judge(eval_dir, graded_summary.variant)
    existing_by_id = {j.task_id: j for j in existing_judge.results} if existing_judge else {}

    judge_results: list[TaskJudgeResult] = []
    for r in graded_summary.results:
        if r.status == "error":
            r.render_passed = False
            judge_results.append(
                TaskJudgeResult(
                    task_id=r.task_id,
                    render_passed=False,
                    visual_passed=False,
                    vlm_score=0,
                    reason="Task infrastructure error",
                )
            )
            continue

        cached = existing_by_id.get(r.task_id)
        if cached is not None and not force:
            judge_results.append(cached)
            continue

        if r.vlm_score is not None and not force:
            vp = r.visual_passed if r.visual_passed is not None else r.passed
            render_ok = (
                r.render_passed
                if r.render_passed is not None
                else (bool(r.video_path) or r.passed)
            )
            judge_results.append(
                TaskJudgeResult(
                    task_id=r.task_id,
                    render_passed=render_ok,
                    visual_passed=bool(vp),
                    vlm_score=int(r.vlm_score),
                )
            )
            continue

        if not r.video_path:
            r.render_passed = False
            judge_results.append(
                TaskJudgeResult(
                    task_id=r.task_id,
                    render_passed=False,
                    visual_passed=False,
                    vlm_score=0,
                    reason="No rendered video",
                )
            )
            continue

        candidates = [
            Path(r.video_path),
            eval_dir.parent / r.video_path,
            eval_dir / graded_summary.variant / r.task_id / Path(r.video_path).name,
        ]
        resolved_vp = next((p for p in candidates if p.is_file()), None)
        if resolved_vp is None:
            judge_results.append(
                TaskJudgeResult(
                    task_id=r.task_id,
                    render_passed=False,
                    visual_passed=False,
                    vlm_score=0,
                    reason="Video file missing on disk",
                )
            )
            continue

        task = tasks_by_id.get(r.task_id)
        prompt = task.prompt if task is not None else r.task_id
        rubric = task.format_vlm_rubric() if task is not None else ""
        extra: dict[str, Any] = {"rubric": rubric} if rubric else {}
        review = vlm_reviewer.review(
            prompt=prompt,
            video_path=resolved_vp,
            output_dir=resolved_vp.parent,
            **extra,
        )
        if not review.skipped:
            judge_results.append(
                TaskJudgeResult(
                    task_id=r.task_id,
                    render_passed=True,
                    visual_passed=bool(review.passed),
                    vlm_score=int(review.score),
                    reason=getattr(review, "feedback", "") or "",
                )
            )
        else:
            judge_results.append(
                TaskJudgeResult(
                    task_id=r.task_id,
                    render_passed=True,
                    visual_passed=False,
                    vlm_score=0,
                    reason="VLM review skipped",
                )
            )

    total = graded_summary.total_tasks or len(graded_summary.results)
    denom = total or 1
    raw_judge = judge_model if judge_model is not None else getattr(vlm_reviewer, "model", None)
    resolved_judge = raw_judge.strip() if isinstance(raw_judge, str) and raw_judge.strip() else None
    render_pass_count = sum(1 for j in judge_results if j.render_passed)
    visual_pass_count = sum(1 for j in judge_results if j.visual_passed)
    judge_summary = VariantJudgeSummary(
        variant=graded_summary.variant,
        judge_model=resolved_judge,
        total_tasks=total,
        render_pass_count=render_pass_count,
        visual_pass_count=visual_pass_count,
        render_pass_rate=round(render_pass_count / denom, 4),
        visual_pass_rate=round(visual_pass_count / denom, 4),
        avg_vlm_score=round(sum(j.vlm_score for j in judge_results) / denom, 2),
        results=judge_results,
    )

    variant_dir = eval_dir / graded_summary.variant
    variant_dir.mkdir(parents=True, exist_ok=True)
    (variant_dir / "judge.json").write_text(
        judge_summary.model_dump_json(indent=2),
        encoding="utf-8",
    )
    apply_variant_judge(graded_summary, judge_summary)
    (variant_dir / "report.md").write_text(
        render_single_variant_markdown(graded_summary),
        encoding="utf-8",
    )
    return graded_summary


def load_eval_summaries(
    eval_dir: Path,
    variants: list[str] | None = None,
) -> list[EvalSummary]:
    """Load persisted variant summary.json files and overlay cached judge.json when available."""
    order = variants or ["v0", "v1", "v2", "v3"]
    summaries: list[EvalSummary] = []
    for variant in order:
        summary_path = eval_dir / variant / "summary.json"
        if summary_path.exists():
            summary = EvalSummary.model_validate_json(summary_path.read_text(encoding="utf-8"))
            judge = load_variant_judge(eval_dir, variant)
            if judge is not None:
                apply_variant_judge(summary, judge)
            summaries.append(summary)
    return summaries
