"""Offline unified VLM judging and summary overlay persistence."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from manim_harness.agent.trajectory import TaskTrajectory
from manim_harness.eval.models import (
    BenchmarkTask,
    EvalSummary,
    TaskJudgeResult,
    VariantJudgeSummary,
)
from manim_harness.eval.reporting import render_run_markdown, render_single_variant_markdown
from manim_harness.verify.vlm_reviewer import VLMVisualReviewer


def load_variant_judge(eval_dir: Path, variant: str) -> VariantJudgeSummary | None:
    """Load cached external judge.json for a variant if present."""
    judge_path = eval_dir / variant / "judge.json"
    if judge_path.exists():
        return VariantJudgeSummary.model_validate_json(judge_path.read_text(encoding="utf-8"))
    return None


def load_run_judge(run_dir: Path) -> VariantJudgeSummary | None:
    path = run_dir / "judge.json"
    return (
        VariantJudgeSummary.model_validate_json(path.read_text(encoding="utf-8"))
        if path.is_file()
        else None
    )


def load_run_summary(run_dir: Path) -> EvalSummary:
    path = run_dir / "summary.json"
    summary = EvalSummary.model_validate_json(path.read_text(encoding="utf-8"))
    judge = load_run_judge(run_dir)
    return apply_variant_judge(summary, judge) if judge else summary


def apply_variant_judge(summary: EvalSummary, judge: VariantJudgeSummary) -> EvalSummary:
    """Overlay external judge.json metrics onto an in-memory EvalSummary without altering raw run fields."""
    by_id = {j.task_id: j for j in judge.results}
    inloop_passed = {r.task_id for r in summary.results if r.visual_status == "passed"}
    for r in summary.results:
        j = by_id.get(r.task_id)
        if j is not None:
            r.render_passed = j.render_passed
            r.visual_passed = j.visual_passed
            r.vlm_score = j.vlm_score
            r.judge_reason = j.reason or None
            r.visual_status = (
                "ungraded"
                if j.reason
                in {
                    "VLM review skipped",
                    "Task infrastructure error",
                    "No rendered video",
                    "Video file missing on disk",
                }
                else "passed"
                if j.visual_passed
                else "failed"
            )
    summary.judge_model = judge.judge_model
    summary.render_pass_rate = judge.render_pass_rate
    summary.visual_pass_rate = judge.visual_pass_rate
    summary.avg_vlm_score = judge.avg_vlm_score
    summary.config_snapshot = dict(summary.config_snapshot)
    summary.config_snapshot["judge_protocol_hash"] = judge.judge_protocol_hash
    summary.config_snapshot["judge_min_score"] = judge.min_score
    for r in summary.results:
        if (
            r.task_id in inloop_passed
            and r.visual_passed is False
            and r.attribution
            and "inloop_pass_offline_fail" not in r.attribution.diagnostic_flags
        ):
            r.attribution.diagnostic_flags.append("inloop_pass_offline_fail")
            summary.diagnostic_flag_counts["inloop_pass_offline_fail"] = (
                summary.diagnostic_flag_counts.get("inloop_pass_offline_fail", 0) + 1
            )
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
    is_run = bool(graded_summary.run_id)
    existing_judge = (
        None
        if force
        else (
            load_run_judge(eval_dir)
            if is_run
            else load_variant_judge(eval_dir, graded_summary.variant or "")
        )
    )
    existing_by_id = {j.task_id: j for j in existing_judge.results} if existing_judge else {}

    judge_results: list[TaskJudgeResult] = []
    for r in graded_summary.results:
        if r.status == "error" and not r.video_path:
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

        task = tasks_by_id.get(r.task_id)
        prompt = task.prompt if task is not None else r.task_id
        rubric = task.format_vlm_rubric() if task is not None else ""
        if is_run:
            trace_path = eval_dir / r.task_id / "trajectory.json"
            if trace_path.is_file():
                trajectory = TaskTrajectory.model_validate_json(
                    trace_path.read_text(encoding="utf-8")
                )
                prompt = trajectory.prompt or prompt
                rubric = trajectory.eval_rubric or rubric
        prompt_hash = hashlib.sha256(f"{prompt}\n{rubric}".encode()).hexdigest()
        video_candidates = [Path(r.video_path)] if r.video_path else []
        if r.video_path:
            video_candidates += [
                eval_dir / r.task_id / Path(r.video_path).name,
                eval_dir.parent / r.video_path,
            ]
        resolved_vp = next((p for p in video_candidates if p.is_file()), None)
        video_hash = hashlib.sha256(resolved_vp.read_bytes()).hexdigest() if resolved_vp else None
        cached = existing_by_id.get(r.task_id)
        if (
            is_run
            and cached is not None
            and not force
            and existing_judge is not None
            and existing_judge.judge_model == (judge_model or vlm_reviewer.model)
            and existing_judge.judge_protocol_hash == vlm_reviewer.judge_protocol_hash
            and existing_judge.min_score == vlm_reviewer.min_score
            and cached.video_sha256 == video_hash
            and cached.prompt_rubric_hash == prompt_hash
        ):
            judge_results.append(cached)
            continue
        if not is_run and cached is not None and not force:
            judge_results.append(cached)
            continue

        if r.vlm_score is not None and not force and not is_run:
            vp = r.visual_passed if r.visual_passed is not None else r.passed
            render_ok = (
                r.render_passed if r.render_passed is not None else (bool(r.video_path) or r.passed)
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

        if not is_run:
            candidates = [
                Path(r.video_path),
                eval_dir.parent / r.video_path,
                eval_dir / (graded_summary.variant or "") / r.task_id / Path(r.video_path).name,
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

        extra: dict[str, Any] = {"rubric": rubric} if rubric else {}
        review = vlm_reviewer.review(
            prompt=prompt,
            video_path=resolved_vp,
            output_dir=resolved_vp.parent,
            **extra,
        )
        if not review.skipped and review.score is not None:
            judge_results.append(
                TaskJudgeResult(
                    task_id=r.task_id,
                    render_passed=True,
                    visual_passed=bool(review.passed),
                    vlm_score=int(review.score),
                    reason=review.formatted_feedback or "; ".join(review.issues),
                    video_sha256=video_hash,
                    prompt_rubric_hash=prompt_hash,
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
        variant=graded_summary.variant or "full",
        judge_model=resolved_judge,
        total_tasks=total,
        render_pass_count=render_pass_count,
        visual_pass_count=visual_pass_count,
        render_pass_rate=round(render_pass_count / denom, 4),
        visual_pass_rate=round(visual_pass_count / denom, 4),
        avg_vlm_score=round(sum(j.vlm_score for j in judge_results) / denom, 2),
        results=judge_results,
        judge_protocol_hash=(
            vlm_reviewer.judge_protocol_hash
            if isinstance(getattr(vlm_reviewer, "judge_protocol_hash", None), str)
            else None
        ),
        min_score=(
            vlm_reviewer.min_score
            if isinstance(getattr(vlm_reviewer, "min_score", None), int)
            else None
        ),
    )

    variant_dir = eval_dir if is_run else eval_dir / (graded_summary.variant or "")
    variant_dir.mkdir(parents=True, exist_ok=True)
    (variant_dir / "judge.json").write_text(
        judge_summary.model_dump_json(indent=2),
        encoding="utf-8",
    )
    apply_variant_judge(graded_summary, judge_summary)
    (variant_dir / "report.md").write_text(
        render_run_markdown(graded_summary)
        if is_run
        else render_single_variant_markdown(graded_summary),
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
