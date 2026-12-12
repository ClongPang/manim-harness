"""Request schemas and runtime record models for the Studio server."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from manim_harness.pipeline.multi_scene import MultiSceneResult

TERMINAL_STATUSES = {"succeeded", "partial", "failed", "error", "cancelled", "interrupted"}
_TERMINAL_STATUSES = TERMINAL_STATUSES


class CreateJobRequest(BaseModel):
    """Request payload for submitting an async multi-scene animation job."""

    prompt: str = Field(..., min_length=3, description="Animation topic or description.")
    num_scenes: int = Field(default=1, ge=1, le=4)
    max_concurrency: int = Field(default=2, ge=1, le=4)
    max_retries: int = Field(default=3, ge=1, le=5)
    variant: Literal["v0", "v1", "v2", "v3"] = "v3"
    model: str | None = None
    enable_narration: bool = False
    tts_voice: str | None = None


@dataclass
class JobRecord:
    """In-memory and disk-backed state for a background multi-scene job."""

    job_id: str
    prompt: str
    variant: str
    num_scenes: int
    max_concurrency: int
    max_retries: int
    model: str
    output_dir: Path
    status: str = "queued"
    created_at: float = field(default_factory=time.time)
    events: deque[tuple[int, dict[str, Any]]] = field(default_factory=lambda: deque(maxlen=200))
    evicted_through_id: int = 0
    last_event_id: int = 0
    planned_scenes: list[dict[str, Any]] = field(default_factory=list)
    result: MultiSceneResult | None = None
    final_video_path: str | None = None
    subtitles_path: str | None = None
    error: str = ""
    cond: threading.Condition = field(default_factory=threading.Condition)
    cancelled: threading.Event = field(default_factory=threading.Event)
