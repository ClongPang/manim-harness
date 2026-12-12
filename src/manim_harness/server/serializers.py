"""Response and SSE event payload serializers for Studio jobs."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from manim_harness.pipeline.multi_scene import MultiSceneResult, SceneRunResult
from manim_harness.server.models import JobRecord


def resolve_subtitles_file(rec: JobRecord) -> Path | None:
    """Locate the WebVTT subtitles file for a job if one exists."""
    candidates: list[Path] = []
    if rec.result and rec.result.subtitles_path:
        candidates.append(Path(rec.result.subtitles_path))
    elif rec.subtitles_path:
        candidates.append(Path(rec.subtitles_path))
    candidates.append(rec.output_dir / "subtitles.vtt")
    candidates.append(rec.output_dir / "scene_1" / "subtitles.vtt")
    return next((p for p in candidates if p.is_file()), None)


def serialize_scene(job_id: str, scene: SceneRunResult) -> dict[str, Any]:
    """Serialize a single SceneRunResult with media URLs."""
    return {
        **scene.model_dump(),
        "video_url": f"/api/jobs/{job_id}/scenes/{scene.index}/video" if scene.video_path else None,
        "keyframe_urls": [
            f"/api/jobs/{job_id}/scenes/{scene.index}/keyframes/{kf}" for kf in scene.keyframes
        ],
    }


def build_completed_event(
    job_id: str,
    job_dir: Path,
    res: MultiSceneResult,
) -> dict[str, Any]:
    """Build the terminal `job_completed` SSE event payload."""
    has_subtitles = bool(res.subtitles_path) or (job_dir / "subtitles.vtt").is_file()
    return {
        "ts": round(time.time(), 3),
        "type": "job_completed",
        "job_id": job_id,
        "status": res.status,
        "final_video_url": f"/api/jobs/{job_id}/video" if res.final_video_path else None,
        "subtitles_url": f"/api/jobs/{job_id}/subtitles.vtt" if has_subtitles else None,
        "elapsed_seconds": res.elapsed_seconds,
        "total_prompt_tokens": res.total_prompt_tokens,
        "total_completion_tokens": res.total_completion_tokens,
        "scenes": [serialize_scene(job_id, s) for s in res.scenes],
    }


def serialize_job(rec: JobRecord) -> dict[str, Any]:
    """Serialize full job detail payload including recent events."""
    with rec.cond:
        if rec.result is not None:
            scenes_payload = [serialize_scene(rec.job_id, s) for s in rec.result.scenes]
        else:
            scenes_payload = list(rec.planned_scenes)

        final_video_url = (
            f"/api/jobs/{rec.job_id}/video"
            if rec.result is not None and rec.result.final_video_path
            else None
        )
        sub_file = resolve_subtitles_file(rec)
        return {
            "job_id": rec.job_id,
            "prompt": rec.prompt,
            "variant": rec.variant,
            "num_scenes": rec.num_scenes,
            "max_concurrency": rec.max_concurrency,
            "max_retries": rec.max_retries,
            "model": rec.model,
            "status": rec.status,
            "created_at": rec.created_at,
            "error": rec.error,
            "final_video_url": final_video_url,
            "subtitles_url": f"/api/jobs/{rec.job_id}/subtitles.vtt" if sub_file else None,
            "scenes": scenes_payload,
            "elapsed_seconds": rec.result.elapsed_seconds if rec.result else None,
            "total_prompt_tokens": rec.result.total_prompt_tokens if rec.result else 0,
            "total_completion_tokens": rec.result.total_completion_tokens if rec.result else 0,
            "events": [payload for _, payload in list(rec.events)[-100:]],
        }


def serialize_job_list_item(rec: JobRecord) -> dict[str, Any]:
    """Serialize summary job item for `GET /api/jobs`."""
    return {
        "job_id": rec.job_id,
        "prompt": rec.prompt,
        "variant": rec.variant,
        "num_scenes": rec.num_scenes,
        "status": rec.status,
        "created_at": rec.created_at,
        "final_video_url": f"/api/jobs/{rec.job_id}/video"
        if (rec.result and rec.result.final_video_path) or rec.final_video_path
        else None,
        "subtitles_url": f"/api/jobs/{rec.job_id}/subtitles.vtt"
        if resolve_subtitles_file(rec)
        else None,
    }
