"""Stratified benchmark loader, batch evaluator, and facade re-exports."""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from manim_harness.agent.graph import LLMClient, StageRetryPolicy, run_pipeline
from manim_harness.agent.trajectory import TaskTrajectory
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
    render_run_markdown,
    render_single_variant_markdown,
)
from manim_harness.eval.run_meta import make_run_meta, prepare_run_dir
from manim_harness.memory.episodic_memory import DualChannelMemoryBank
from manim_harness.memory.judge import MemoryRelevanceJudge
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
        render_run_markdown(summary) if summary.run_id else render_single_variant_markdown(summary),
        encoding="utf-8",
    )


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
    visual_status = state.get("visual_status") or (
        "passed"
        if passed and raw_vlm_score is not None
        else "failed"
        if raw_vlm_score is not None
        else "ungraded"
    )
    visual_passed: bool | None = (
        (False if state.get("enable_vlm_review") and not passed else None)
        if visual_status == "ungraded"
        else visual_status == "passed"
    )
    mem_hits = int(state.get("memory_pos_hits", 0) or 0) + int(state.get("memory_neg_hits", 0) or 0)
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
        visual_status=visual_status,
    )


def _attach_trajectory(
    result: TaskEvalResult, task_dir: Path, run_dir: Path, code_identity: str
) -> None:
    path = task_dir / "trajectory.json"
    result.code_identity = code_identity
    if not path.is_file():
        return
    trajectory = TaskTrajectory.model_validate_json(path.read_text(encoding="utf-8"))
    result.trajectory_path = str(path.relative_to(run_dir))
    result.attribution = trajectory.attribution
    result.transport_retries = sum(s.transport_retries for s in trajectory.steps)
    if result.status == "error":
        if trajectory.video_path and Path(trajectory.video_path).is_file():
            result.video_path = trajectory.video_path
            result.render_passed = True
        result.attempts = max((s.attempt for s in trajectory.steps), default=0)
        result.prompt_tokens = sum(s.prompt_tokens for s in trajectory.steps)
        result.completion_tokens = sum(s.completion_tokens for s in trajectory.steps)
        result.render_seconds = round(
            sum(s.duration_ms for s in trajectory.steps if s.stage == "render") / 1000, 3
        )
    for step in trajectory.steps:
        result.stage_latency_ms[step.stage] = round(
            result.stage_latency_ms.get(step.stage, 0) + step.duration_ms, 3
        )
        result.stage_tokens[step.stage] = (
            result.stage_tokens.get(step.stage, 0) + step.prompt_tokens + step.completion_tokens
        )


def _archive_failed_task(run_dir: Path, task_id: str) -> str | None:
    task_dir = run_dir / task_id
    if not task_dir.exists():
        return None
    archive = run_dir / "retry_sessions" / task_id / f"session_{time.time_ns()}"
    archive.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(task_dir), str(archive))
    trajectory = archive / "trajectory.json"
    return str(trajectory.relative_to(run_dir)) if trajectory.exists() else None


def _merge_previous_result(result: TaskEvalResult, previous: TaskEvalResult) -> None:
    """Keep resumed task costs and prior failures in the single Run's metrics."""
    result.passed_at_1 = False
    result.attempts += previous.attempts
    result.precheck_catches += previous.precheck_catches
    result.precheck_ms_total += previous.precheck_ms_total
    result.layout_probe_catches += previous.layout_probe_catches
    result.vlm_rejections += previous.vlm_rejections
    result.memory_hits += previous.memory_hits
    result.memory_saved += previous.memory_saved
    result.render_seconds = round(result.render_seconds + previous.render_seconds, 3)
    result.prompt_tokens += previous.prompt_tokens
    result.completion_tokens += previous.completion_tokens
    result.transport_retries += previous.transport_retries
    for stage, duration in previous.stage_latency_ms.items():
        result.stage_latency_ms[stage] = round(result.stage_latency_ms.get(stage, 0) + duration, 3)
    for stage, tokens in previous.stage_tokens.items():
        result.stage_tokens[stage] = result.stage_tokens.get(stage, 0) + tokens
    paths = [*previous.previous_trajectory_paths]
    if previous.trajectory_path:
        paths.append(previous.trajectory_path)
    result.previous_trajectory_paths = paths
    if result.attribution and previous.attribution:
        old = previous.attribution
        current = result.attribution
        current.encountered_failure_categories = list(
            dict.fromkeys(
                [*old.encountered_failure_categories, *current.encountered_failure_categories]
            )
        )
        if result.passed:
            prior_stage = old.terminal_failure_stage
            current.recovered_stages = list(
                dict.fromkeys(
                    [
                        *old.recovered_stages,
                        *([prior_stage] if prior_stage else []),
                        *current.recovered_stages,
                    ]
                )
            )
        current.diagnostic_flags = list(
            dict.fromkeys([*old.diagnostic_flags, *current.diagnostic_flags])
        )


def _merge_gateway_stats(previous: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    if not previous:
        return current
    if not current:
        return previous
    result: dict[str, Any] = {}
    for key in set(previous) | set(current):
        old, new = previous.get(key), current.get(key)
        if isinstance(old, dict) and isinstance(new, dict):
            result[key] = _merge_gateway_stats(old, new)
        elif isinstance(old, (int, float)) and isinstance(new, (int, float)):
            result[key] = old + new
        else:
            result[key] = new if new is not None else old
    return result


def run_benchmark(
    tasks: list[BenchmarkTask],
    output_dir: Path,
    runner: DockerSandboxRunner,
    llm_client: LLMClient | None = None,
    vlm_reviewer: VLMVisualReviewer | None = None,
    memory_bank: DualChannelMemoryBank | None = None,
    model: str = "deepseek/deepseek-chat",
    max_retries: int = 3,
    enable_precheck: bool = True,
    enable_layout_probe: bool = True,
    enable_vlm_review: bool = True,
    enable_memory: bool = True,
    memory_top_k_pos: int = 2,
    memory_top_k_neg: int = 3,
    memory_min_relevance: float = 0.25,
    run_id: str | None = None,
    pipeline_fn: Callable[..., dict[str, Any]] | None = None,
    resume: bool = False,
    freeze_memory: bool = False,
    benchmark_name: str | None = None,
    retry_policy: StageRetryPolicy | None = None,
    save_io: bool = False,
    allow_code_drift: bool = False,
    config_snapshot: dict[str, Any] | None = None,
    gateway: Any = None,
    memory_judge: MemoryRelevanceJudge | None = None,
    memory_coarse_top_k_pos: int = 5,
    memory_coarse_top_k_neg: int = 5,
    memory_coarse_min_relevance: float = 0.05,
) -> EvalSummary:
    """Execute a list of benchmark tasks and write summary.json and report.md."""
    judge_kwargs = {}
    if enable_memory and memory_judge is not None:
        judge_kwargs = {
            "memory_judge": memory_judge,
            "memory_coarse_top_k_pos": memory_coarse_top_k_pos,
            "memory_coarse_top_k_neg": memory_coarse_top_k_neg,
            "memory_coarse_min_relevance": memory_coarse_min_relevance,
        }
    effective_config = config_snapshot or {
        "enable_precheck": enable_precheck,
        "enable_layout_probe": enable_layout_probe,
        "enable_vlm_review": enable_vlm_review,
        "enable_memory": enable_memory,
        "max_retries": max_retries,
        "freeze_memory": freeze_memory,
        "save_io": save_io,
        "sandbox": runner.config.model_dump(),
        "memory_db": str(memory_bank.db_path) if memory_bank else None,
        "memory_top_k_pos": memory_top_k_pos,
        "memory_top_k_neg": memory_top_k_neg,
        "memory_min_relevance": memory_min_relevance,
        "vlm_model": getattr(vlm_reviewer, "model", None),
        "vlm_min_score": getattr(vlm_reviewer, "min_score", None),
        "vlm_num_frames": getattr(vlm_reviewer, "num_frames", None),
        "llm_temperature": getattr(llm_client, "temperature", None),
        "embedding_model": getattr(getattr(memory_bank, "embedder", None), "model", None),
        "retry_policy": retry_policy.__dict__ if retry_policy else None,
    }
    effective_config = {
        **effective_config,
        "memory_judge_enabled": bool(judge_kwargs),
        "memory_judge_model": memory_judge.model if judge_kwargs else None,
        "memory_judge_prompt_hash": memory_judge.prompt_hash if judge_kwargs else None,
        "memory_coarse_top_k_pos": memory_coarse_top_k_pos if judge_kwargs else None,
        "memory_coarse_top_k_neg": memory_coarse_top_k_neg if judge_kwargs else None,
        "memory_coarse_min_relevance": memory_coarse_min_relevance if judge_kwargs else None,
    }
    meta = make_run_meta(
        tasks=tasks,
        model=model,
        config=effective_config,
        benchmark_name=benchmark_name,
        memory_db=memory_bank.db_path if freeze_memory and memory_bank else None,
        run_id=run_id,
    )
    code_identity = meta.code_identities[0]
    variant_dir, meta = prepare_run_dir(
        output_dir, meta, resume=resume, allow_code_drift=allow_code_drift
    )

    cached_by_id: dict[str, TaskEvalResult] = {}
    previous_errors: dict[str, TaskEvalResult] = {}
    previous_gateway_stats: dict[str, Any] = {}
    summary_path = variant_dir / "summary.json"
    if resume and summary_path.exists():
        prev = EvalSummary.model_validate_json(summary_path.read_text(encoding="utf-8"))
        cached_by_id = {r.task_id: r for r in prev.results if r.status != "error"}
        previous_errors = {r.task_id: r for r in prev.results if r.status == "error"}
        previous_gateway_stats = prev.gateway_stats

    memory_entries_at_start = (
        int(memory_bank.stats().get("total_count", 0))
        if (enable_memory and memory_bank is not None)
        else None
    )
    memory_frozen_flag: bool | None = freeze_memory if enable_memory else None

    def _summarize(res_list: list[TaskEvalResult]) -> EvalSummary:
        summary = build_eval_summary(
            "full",
            model,
            res_list,
            benchmark_name=benchmark_name,
            memory_frozen=memory_frozen_flag,
            memory_entries_at_start=memory_entries_at_start,
            expected_total=len(tasks),
        )
        summary.variant = None
        summary.run_id = meta.run_id
        summary.created_at = meta.created_at
        summary.git_sha = meta.git_sha
        summary.worktree_diff_hash = meta.worktree_diff_hash
        summary.memory_db_fingerprint = meta.memory_db_fingerprint
        summary.code_identities = meta.code_identities
        summary.config_snapshot = meta.config_snapshot
        summary.task_content_hashes = meta.task_content_hashes
        summary.gateway_stats = _merge_gateway_stats(
            previous_gateway_stats, gateway.stats() if gateway else {}
        )
        return summary

    results: list[TaskEvalResult] = []
    for task in tasks:
        if task.id in cached_by_id:
            results.append(cached_by_id[task.id])
            continue
        task_dir = variant_dir / task.id
        previous = previous_errors.get(task.id)
        had_prior_artifacts = resume and task_dir.exists()
        archived_trajectory = (
            _archive_failed_task(variant_dir, task.id) if had_prior_artifacts else None
        )
        if previous:
            previous.trajectory_path = archived_trajectory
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
                    **judge_kwargs,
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
                    **judge_kwargs,
                    freeze_memory=freeze_memory,
                    retry_policy=retry_policy,
                    task_id=task.id,
                    save_io=save_io,
                    code_identity=code_identity,
                    eval_rubric=task.format_vlm_rubric(),
                )
        except Exception as exc:  # noqa: BLE001
            result = _error_task_result(task, exc, enable_vlm_review=enable_vlm_review)
            _attach_trajectory(result, task_dir, variant_dir, code_identity)
            if previous:
                _merge_previous_result(result, previous)
            elif had_prior_artifacts:
                result.passed_at_1 = False
                if archived_trajectory:
                    result.previous_trajectory_paths.append(archived_trajectory)
            results.append(result)
            _persist_eval_summary(variant_dir, _summarize(results))
            continue

        result = _state_to_task_result(task, state)
        _attach_trajectory(result, task_dir, variant_dir, code_identity)
        if previous:
            _merge_previous_result(result, previous)
        elif had_prior_artifacts:
            result.passed_at_1 = False
            if archived_trajectory:
                result.previous_trajectory_paths.append(archived_trajectory)
        results.append(result)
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
