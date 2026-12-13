"""Structured, append-only task execution trajectory and deterministic attribution."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class TraceStep(BaseModel):
    step_index: int
    attempt: int
    stage: str
    outcome: Literal["pass", "fail", "warn", "skip", "fallback"]
    error_category: str | None = None
    duration_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    transport_retries: int = 0
    gateway_elapsed_ms: float = 0.0
    code_snapshot_path: str | None = None
    io_path: str | None = None
    detail: dict[str, Any] = Field(default_factory=dict)


class TrajectoryAttribution(BaseModel):
    terminal_failure_stage: str | None = None
    terminal_failure_category: str | None = None
    terminal_error_subtype: str | None = None
    encountered_failure_categories: list[str] = Field(default_factory=list)
    recovered_stages: list[str] = Field(default_factory=list)
    used_best_rollback: bool = False
    diagnostic_flags: list[str] = Field(default_factory=list)
    budget_exhausted_reason: str = ""


class TaskTrajectory(BaseModel):
    schema_version: int = 1
    task_id: str | None = None
    scene_id: str | None = None
    prompt: str
    eval_rubric: str = ""
    model: str
    status: str
    video_path: str | None = None
    visual_status: Literal["passed", "failed", "ungraded"] = "ungraded"
    code_identity: str | None = None
    attempts: int = 0
    max_retries: int = 3
    config_snapshot: dict[str, Any] = Field(default_factory=dict)
    steps: list[TraceStep] = Field(default_factory=list)
    attribution: TrajectoryAttribution = Field(default_factory=TrajectoryAttribution)


@dataclass
class ActiveStepTracker:
    """Capture the node currently running before LangGraph checkpoints its state."""

    current_stage: str | None = None
    current_attempt: int = 0
    started_at: float = 0.0
    failed_step: dict[str, Any] | None = None

    def start(self, stage: str, attempt: int, started_at: float) -> None:
        self.current_stage = stage
        self.current_attempt = attempt
        self.started_at = started_at
        self.failed_step = None

    def clear(self) -> None:
        self.current_stage = None
        self.current_attempt = 0
        self.started_at = 0.0
        self.failed_step = None


def save_attempt_code(output_dir: Path, attempt: int, code: str) -> str:
    target = output_dir / "attempts" / f"attempt_{attempt}.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(code, encoding="utf-8")
    return str(target.relative_to(output_dir))


def save_step_io(output_dir: Path, step_index: int, stage: str, payload: dict[str, Any]) -> str:
    target = output_dir / "io" / f"step_{step_index:03d}_{stage}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    return str(target.relative_to(output_dir))


def build_attribution(trajectory: TaskTrajectory) -> TrajectoryAttribution:
    """Classify observed stage failures without claiming counterfactual benefit."""
    failed = [s for s in trajectory.steps if s.outcome == "fail"]
    categories = list(dict.fromkeys(s.error_category for s in failed if s.error_category))
    passed = trajectory.status == "succeeded"
    terminal = failed[-1] if failed and not passed else None
    flags: list[str] = []
    for a, b in pairwise(failed):
        if a.error_category and a.error_category == b.error_category and b.attempt > a.attempt:
            flags.append("repeated_same_error")
            break
    scores = [s.detail.get("vlm_score") for s in trajectory.steps if s.stage == "vlm_review"]
    scores = [v for v in scores if isinstance(v, int)]
    if any(b < a for a, b in pairwise(scores)) or any(
        s.stage == "rollback_best" for s in trajectory.steps
    ):
        flags.append("fix_regressed_vlm")
    warned_attempts = {
        s.attempt for s in trajectory.steps if s.stage == "precheck" and s.outcome == "warn"
    }
    if any(
        s.stage == "render" and s.outcome == "fail" and s.attempt in warned_attempts
        for s in trajectory.steps
    ):
        flags.append("precheck_warning_then_render_fail")
    return TrajectoryAttribution(
        terminal_failure_stage=terminal.stage if terminal else None,
        terminal_failure_category=terminal.error_category if terminal else None,
        terminal_error_subtype=(
            re.search(
                r"\b([A-Za-z_]+(?:Error|Exception))\b", str(terminal.detail.get("error", ""))
            ).group(1)
            if terminal
            and re.search(
                r"\b([A-Za-z_]+(?:Error|Exception))\b", str(terminal.detail.get("error", ""))
            )
            else None
        ),
        encountered_failure_categories=categories,
        recovered_stages=list(dict.fromkeys(s.stage for s in failed)) if passed else [],
        used_best_rollback=any(s.stage == "rollback_best" for s in trajectory.steps),
        diagnostic_flags=flags,
        budget_exhausted_reason=str(trajectory.config_snapshot.get("budget_exhausted_reason", "")),
    )


def classify_failure(stage: str, error: str = "", *, timed_out: bool = False) -> str:
    """Map observed errors to the stable failure taxonomy."""
    low = error.lower()
    if stage == "precheck":
        return "ast_precheck"
    if "cancelled" in low or "canceled" in low:
        return "cancelled"
    if timed_out or "timed out" in low:
        return "sandbox_timeout" if stage == "render" else "infra_or_llm"
    if any(
        k in low
        for k in ("rate limit", "connection", "api error", "docker", "peer closed", "daemon")
    ):
        return "infra_or_llm"
    if stage == "layout_probe":
        return "infra_or_llm" if "missing" in low or "invalid" in low else "layout_overlap"
    if stage == "duration_check":
        return "duration_overflow"
    if stage == "vlm_review":
        return "infra_or_llm" if "keyframe" in low or "api" in low else "vlm_reject"
    if any(k in low for k in ("latex", "dvisvgm", "missing $", "tex error")):
        return "latex_compile"
    if stage == "render":
        return "manim_runtime"
    return (
        "infra_or_llm"
        if stage in {"generate", "fix", "memory_retrieve", "distill_memory"}
        else "unknown"
    )


def write_task_trajectory(output_dir: Path, trajectory: TaskTrajectory) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    trajectory.attribution = build_attribution(trajectory)
    target = output_dir / "trajectory.json"
    target.write_text(trajectory.model_dump_json(indent=2), encoding="utf-8")
    return target
