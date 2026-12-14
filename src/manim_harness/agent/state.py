"""State definition for the LangGraph Manim generation harness."""

from __future__ import annotations

from typing import Any, TypedDict


class HarnessState(TypedDict):
    """Shared state passed across LangGraph nodes in the self-healing loop."""

    prompt: str
    model: str
    max_retries: int
    attempt: int
    current_code: str
    last_error: str
    video_path: str | None
    status: str
    history: list[dict[str, Any]]
    total_prompt_tokens: int
    total_completion_tokens: int
    output_dir: str
    enable_precheck: bool
    precheck_catches: int
    precheck_ms_total: float
    precheck_passed: bool
    enable_layout_probe: bool
    enable_vlm_review: bool
    layout_probe_catches: int
    vlm_rejections: int
    last_vlm_score: int | None
    layout_passed: bool | None
    vlm_passed: bool
    enable_memory: bool
    retrieved_memory_context: str
    retrieved_memory_ids: list[int]
    memory_judge_status: str
    memory_pos_hits: int
    memory_neg_hits: int
    memory_saved_pos: int
    memory_saved_neg: int
    narration_context: str
    style_context: str
    target_duration_sec: float | None
    narration_beats_payload: dict[str, Any] | None
    timeline_manifest: dict[str, Any] | None
    vlm_rubric: str
    best_code: str
    best_video_path: str | None
    best_vlm_score: int | None
    best_timeline_manifest: dict[str, Any] | None
    stage_failures: dict[str, int]
    budget_exhausted_reason: str
    task_id: str | None
    scene_id: str | None
    trace_steps: list[dict[str, Any]]
    used_best_rollback: bool
    visual_status: str
    code_identity: str | None
