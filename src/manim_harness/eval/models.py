"""Pydantic domain models for benchmark tasks, evaluation runs, and VLM judging."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from manim_harness.agent.trajectory import TrajectoryAttribution


class BenchmarkTask(BaseModel):
    """Single benchmark problem definition."""

    id: str
    difficulty: str
    category: str
    prompt: str
    expected_concepts: list[str] = Field(default_factory=list)
    source: str | None = None
    source_type: str | None = None
    scene_name: str | None = None
    reference_code: str | None = None
    title: str | None = None
    pedagogical_intent: str | None = None
    required_visual_events: list[str] = Field(default_factory=list)
    coverage_requirements: list[str] = Field(default_factory=list)
    common_failure_modes: list[str] = Field(default_factory=list)
    version_conflict_notes: list[str] = Field(default_factory=list)

    def format_vlm_rubric(self) -> str:
        """Format task-specific rubric text for the VLM reviewer (empty if none defined)."""
        if not (
            self.pedagogical_intent
            or self.required_visual_events
            or self.coverage_requirements
            or self.common_failure_modes
        ):
            return ""
        parts: list[str] = []
        if self.pedagogical_intent:
            parts.append(f"Pedagogical intent: {self.pedagogical_intent}")
        for header, items in (
            ("Required visual events:", self.required_visual_events),
            ("Coverage requirements:", self.coverage_requirements),
            ("Common failure modes to penalize:", self.common_failure_modes),
        ):
            if items:
                parts.append(header + "\n" + "\n".join(f"- {i}" for i in items))
        return "\n\n".join(parts)


class TaskEvalResult(BaseModel):
    """Evaluation outcome for a single benchmark task."""

    task_id: str
    difficulty: str
    category: str
    status: str
    passed: bool
    passed_at_1: bool
    attempts: int
    precheck_catches: int = 0
    precheck_ms_total: float = 0.0
    layout_probe_catches: int = 0
    zero_overlap: bool | None = None
    vlm_rejections: int = 0
    vlm_score: int | None = None
    memory_hits: int = 0
    memory_saved: int = 0
    render_seconds: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    video_path: str | None = None
    last_error: str = ""
    render_passed: bool | None = None
    visual_passed: bool | None = None
    visual_status: Literal["passed", "failed", "ungraded"] = "ungraded"
    judge_reason: str | None = None
    trajectory_path: str | None = None
    previous_trajectory_paths: list[str] = Field(default_factory=list)
    attribution: TrajectoryAttribution | None = None
    code_identity: str | None = None
    transport_retries: int = 0
    stage_latency_ms: dict[str, float] = Field(default_factory=dict)
    stage_tokens: dict[str, int] = Field(default_factory=dict)


class EvalSummary(BaseModel):
    """Aggregated benchmark summary metrics for one harness variant."""

    variant: str | None = None
    model: str
    total_tasks: int
    passed_count: int
    pass_at_1_count: int
    pass_at_1_rate: float
    pass_overall_rate: float
    avg_attempts: float
    total_precheck_catches: int
    avg_precheck_ms: float
    total_layout_probe_catches: int = 0
    zero_overlap_rate: float | None = None
    total_vlm_rejections: int = 0
    avg_vlm_score: float | None = None
    total_memory_hits: int = 0
    total_memory_saved: int = 0
    avg_render_seconds: float
    total_prompt_tokens: int
    total_completion_tokens: int
    render_pass_rate: float | None = None
    visual_pass_rate: float | None = None
    benchmark_name: str | None = None
    judge_model: str | None = None
    memory_frozen: bool | None = None
    memory_entries_at_start: int | None = None
    results: list[TaskEvalResult] = Field(default_factory=list)
    run_id: str | None = None
    created_at: float | None = None
    git_sha: str | None = None
    worktree_diff_hash: str | None = None
    memory_db_fingerprint: str | None = None
    code_identities: list[str] = Field(default_factory=list)
    config_snapshot: dict = Field(default_factory=dict)
    task_content_hashes: dict[str, str] = Field(default_factory=dict)
    failure_category_counts: dict[str, int] = Field(default_factory=dict)
    recovered_stage_counts: dict[str, int] = Field(default_factory=dict)
    diagnostic_flag_counts: dict[str, int] = Field(default_factory=dict)
    stage_latency_ms: dict[str, float] = Field(default_factory=dict)
    stage_tokens: dict[str, int] = Field(default_factory=dict)
    gateway_stats: dict = Field(default_factory=dict)


class TaskJudgeResult(BaseModel):
    """External unified VLM judge outcome for a single task."""

    task_id: str
    render_passed: bool = False
    visual_passed: bool = False
    vlm_score: int = 0
    reason: str = ""
    video_sha256: str | None = None
    prompt_rubric_hash: str | None = None


class VariantJudgeSummary(BaseModel):
    """Cached external VLM judge summary stored in judge.json (separate from summary.json)."""

    variant: str
    judge_model: str | None = None
    total_tasks: int
    render_pass_count: int
    visual_pass_count: int
    render_pass_rate: float
    visual_pass_rate: float
    avg_vlm_score: float
    results: list[TaskJudgeResult] = Field(default_factory=list)
    judge_protocol_hash: str | None = None
    min_score: int | None = None
