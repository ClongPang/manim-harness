"""FastAPI + LangGraph SSE streaming server for multi-scene Manim generation."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse

from manim_harness.agent.graph import LiteLLMClient, LLMClient
from manim_harness.config import load_settings
from manim_harness.memory.episodic_memory import DualChannelMemoryBank, LiteLLMEmbedder
from manim_harness.memory.judge import MemoryRelevanceJudge
from manim_harness.sandbox.docker_runner import DockerSandboxRunner, SandboxConfig
from manim_harness.server.manager import JobManager, QueueFullError
from manim_harness.server.models import CreateJobRequest, JobRecord
from manim_harness.server.serializers import (
    resolve_subtitles_file,
    serialize_job,
    serialize_job_list_item,
)
from manim_harness.verify.vlm_reviewer import VLMVisualReviewer

_STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
_FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
    '<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0%" stop-color="#0071e3"/><stop offset="100%" stop-color="#5e5ce6"/>'
    "</linearGradient></defs>"
    '<rect width="64" height="64" rx="16" fill="url(#g)"/>'
    '<polygon points="24,18 48,32 24,46" fill="#ffffff"/>'
    "</svg>"
)


def create_app(
    *,
    output_base: Path = Path("outputs/studio"),
    runner: DockerSandboxRunner | None = None,
    llm_client: LLMClient | None = None,
    vlm_reviewer: VLMVisualReviewer | None = None,
    memory_bank: DualChannelMemoryBank | None = None,
    memory_judge: MemoryRelevanceJudge | None = None,
    pipeline_fn: Callable[..., dict[str, Any]] | None = None,
    concat_fn: Callable[[list[Path], Path], Path | None] | None = None,
    default_model: str | None = None,
    max_active_jobs: int = 2,
    max_cached_jobs: int = 64,
    max_queued_jobs: int = 32,
    max_memory_events: int = 200,
) -> FastAPI:
    """Create and configure the FastAPI studio application."""
    settings = load_settings()
    gateway = settings.build_model_gateway()
    resolved_runner = runner or DockerSandboxRunner(
        config=SandboxConfig(
            image=settings.sandbox_image,
            timeout_seconds=settings.sandbox_timeout,
            memory_limit=settings.sandbox_memory_limit,
            cpus=settings.sandbox_cpus,
            pids_limit=settings.sandbox_pids_limit,
            quality=settings.sandbox_quality,
        )
    )
    resolved_llm = llm_client if llm_client is not None else LiteLLMClient(gateway=gateway)
    resolved_vlm = (
        vlm_reviewer
        if vlm_reviewer is not None
        else VLMVisualReviewer(
            model=settings.vlm_model,
            api_key=settings.vlm_api_key,
            api_base=settings.vlm_api_base,
            min_score=settings.vlm_min_score,
            sandbox_image=settings.sandbox_image,
            gateway=gateway,
        )
    )
    emb_model, emb_key, emb_base = settings.resolve_embedding_config()
    default_embedder = (
        LiteLLMEmbedder(
            model=emb_model,
            api_key=emb_key,
            api_base=emb_base or None,
            gateway=gateway,
        )
        if emb_key
        else None
    )
    resolved_memory = (
        memory_bank
        if memory_bank is not None
        else DualChannelMemoryBank(
            db_path=Path(settings.memory_db_path),
            embedder=default_embedder,
        )
    )
    resolved_judge = (
        memory_judge
        if memory_judge is not None
        else (None if llm_client is not None else settings.build_memory_judge(gateway))
    )
    resolved_model = default_model or settings.llm_model
    manager = JobManager(
        output_base=output_base,
        max_active_jobs=max_active_jobs,
        max_cached_jobs=max_cached_jobs,
        max_queued_jobs=max_queued_jobs,
        max_memory_events=max_memory_events,
    )

    app = FastAPI(
        title="manim-harness Studio",
        description="Self-healing multi-scene Manim animation service with LangGraph SSE streaming.",
        version="0.2.0",
    )
    app.state.job_manager = manager
    app.state.model_gateway = gateway

    def _require_job(job_id: str) -> JobRecord:
        rec = manager.get(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return rec

    @app.get("/", response_class=HTMLResponse)
    def index_page() -> HTMLResponse:
        if _STATIC_INDEX.exists():
            return HTMLResponse(_STATIC_INDEX.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>manim-harness Studio</h1><p>index.html missing.</p>")

    @app.get("/favicon.ico")
    def favicon() -> Response:
        return Response(content=_FAVICON_SVG, media_type="image/svg+xml")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        docker_ok, docker_detail = resolved_runner.is_docker_available()
        image_ok = resolved_runner.image_exists() if docker_ok else False
        return {
            "status": "ok",
            "docker_ok": docker_ok,
            "docker_detail": docker_detail,
            "sandbox_image": resolved_runner.config.image,
            "sandbox_image_ok": image_ok,
            "llm_configured": settings.has_any_api_key(),
            "llm_model": resolved_model,
            "vlm_configured": settings.has_vlm_config() or vlm_reviewer is not None,
            "vlm_model": resolved_vlm.model,
            "memory": resolved_memory.stats(),
            "memory_judge_enabled": resolved_judge is not None,
            "memory_judge_model": resolved_judge.model if resolved_judge else None,
            "llm_gateway": gateway.stats(),
        }

    @app.get("/api/memory/stats")
    def memory_stats() -> dict[str, Any]:
        return resolved_memory.stats()

    @app.post("/api/jobs", status_code=202)
    def create_job(req: CreateJobRequest) -> dict[str, Any]:
        try:
            rec = manager.submit(
                req=req,
                runner=resolved_runner,
                llm_client=resolved_llm,
                vlm_reviewer=resolved_vlm,
                memory_bank=resolved_memory,
                model=req.model or resolved_model,
                memory_top_k_pos=settings.memory_top_k_pos,
                memory_top_k_neg=settings.memory_top_k_neg,
                memory_min_relevance=settings.memory_min_relevance,
                memory_judge=resolved_judge,
                memory_coarse_top_k_pos=settings.memory_coarse_top_k_pos,
                memory_coarse_top_k_neg=settings.memory_coarse_top_k_neg,
                memory_coarse_min_relevance=settings.memory_coarse_min_relevance,
                pipeline_fn=pipeline_fn,
                concat_fn=concat_fn,
                retry_policy=settings.build_stage_retry_policy(
                    max_retries_override=req.max_retries
                ),
                narration_sync_config=settings.build_narration_sync_config(),
            )
        except QueueFullError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        return {"job_id": rec.job_id, "status": rec.status}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict[str, Any]:
        status_now = manager.cancel(job_id)
        if status_now is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return {"job_id": job_id, "status": status_now}

    @app.post("/api/jobs/{job_id}/retry", status_code=202)
    def retry_job(job_id: str) -> dict[str, Any]:
        orig = _require_job(job_id)
        if orig.status in {"queued", "running"}:
            raise HTTPException(status_code=409, detail="Job is still active")
        retry_req = CreateJobRequest(
            prompt=orig.prompt,
            num_scenes=orig.num_scenes,
            max_concurrency=orig.max_concurrency,
            max_retries=orig.max_retries,
            model=orig.model or resolved_model,
        )
        try:
            rec = manager.submit(
                req=retry_req,
                runner=resolved_runner,
                llm_client=resolved_llm,
                vlm_reviewer=resolved_vlm,
                memory_bank=resolved_memory,
                model=retry_req.model or resolved_model,
                memory_top_k_pos=settings.memory_top_k_pos,
                memory_top_k_neg=settings.memory_top_k_neg,
                memory_min_relevance=settings.memory_min_relevance,
                memory_judge=resolved_judge,
                memory_coarse_top_k_pos=settings.memory_coarse_top_k_pos,
                memory_coarse_top_k_neg=settings.memory_coarse_top_k_neg,
                memory_coarse_min_relevance=settings.memory_coarse_min_relevance,
                pipeline_fn=pipeline_fn,
                concat_fn=concat_fn,
                retry_policy=settings.build_stage_retry_policy(
                    max_retries_override=retry_req.max_retries
                ),
                narration_sync_config=settings.build_narration_sync_config(),
            )
        except QueueFullError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        return {
            "job_id": rec.job_id,
            "retried_from": job_id,
            "status": rec.status,
            "variant": rec.variant,
            "num_scenes": rec.num_scenes,
            "model": rec.model,
        }

    @app.get("/api/jobs")
    def list_jobs(limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
        return {"jobs": [serialize_job_list_item(j) for j in manager.list_jobs(limit=limit)]}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        return serialize_job(_require_job(job_id))

    @app.get("/api/jobs/{job_id}/events")
    def stream_job_events(job_id: str) -> StreamingResponse:
        _require_job(job_id)
        return StreamingResponse(
            manager.iter_events(job_id),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/jobs/{job_id}/video")
    def get_final_video(job_id: str) -> FileResponse:
        rec = _require_job(job_id)
        candidates = []
        if rec.result and rec.result.final_video_path:
            candidates.append(Path(rec.result.final_video_path))
        candidates.append(rec.output_dir / "final.mp4")
        video_file = next((p for p in candidates if p.is_file()), None)
        if video_file is None:
            raise HTTPException(status_code=404, detail="Final video not available")
        return FileResponse(video_file, media_type="video/mp4", filename=f"{job_id}_final.mp4")

    @app.get("/api/jobs/{job_id}/subtitles.vtt")
    def get_subtitles(job_id: str) -> FileResponse:
        rec = _require_job(job_id)
        sub_file = resolve_subtitles_file(rec)
        if sub_file is None:
            raise HTTPException(status_code=404, detail="Subtitles not available")
        return FileResponse(sub_file, media_type="text/vtt", filename=f"{job_id}_subtitles.vtt")

    @app.get("/api/jobs/{job_id}/narration")
    def get_narration(job_id: str) -> dict[str, Any]:
        rec = _require_job(job_id)
        scenes_nar: list[dict[str, Any]] = []
        if rec.output_dir.exists():
            scene_dirs = sorted(
                (p for p in rec.output_dir.glob("scene_*") if p.is_dir()),
                key=lambda p: int(p.name.split("_")[1]) if p.name.split("_")[1].isdigit() else 999,
            )
            for sdir in scene_dirs:
                nar_path = sdir / "narration.json"
                if nar_path.is_file():
                    try:
                        idx = int(sdir.name.split("_")[1])
                        data = json.loads(nar_path.read_text(encoding="utf-8"))
                        scenes_nar.append({"scene_index": idx, **data})
                    except Exception:  # noqa: BLE001, S112
                        continue
        return {"job_id": job_id, "scenes": scenes_nar}

    @app.get("/api/jobs/{job_id}/scenes/{scene_index}/code")
    def get_scene_code(job_id: str, scene_index: int) -> dict[str, Any]:
        rec = _require_job(job_id)
        scene_file = rec.output_dir / f"scene_{scene_index}" / "scene.py"
        if not scene_file.is_file():
            raise HTTPException(status_code=404, detail="Scene code not available")
        return {
            "job_id": job_id,
            "scene_index": scene_index,
            "code": scene_file.read_text(encoding="utf-8"),
        }

    @app.get("/api/jobs/{job_id}/scenes/{scene_index}/video")
    def get_scene_video(job_id: str, scene_index: int) -> FileResponse:
        rec = _require_job(job_id)
        video_file: Path | None = None
        if rec.result is not None:
            for sc in rec.result.scenes:
                if sc.index == scene_index and sc.video_path:
                    cand = Path(sc.video_path)
                    if cand.is_file():
                        video_file = cand
                    break
        if video_file is None:
            scene_dir = rec.output_dir / f"scene_{scene_index}"
            if scene_dir.exists():
                mp4s = sorted(scene_dir.glob("*.mp4"))
                if mp4s:
                    video_file = mp4s[0]
        if video_file is None:
            raise HTTPException(status_code=404, detail="Scene video not available")
        return FileResponse(
            video_file,
            media_type="video/mp4",
            filename=f"{job_id}_scene_{scene_index}.mp4",
        )

    @app.get("/api/jobs/{job_id}/scenes/{scene_index}/keyframes/{filename}")
    def get_scene_keyframe(job_id: str, scene_index: int, filename: str) -> FileResponse:
        if "/" in filename or "\\" in filename or ".." in filename or not filename.endswith(".png"):
            raise HTTPException(status_code=400, detail="Invalid keyframe filename")
        rec = _require_job(job_id)
        kf_dir = (rec.output_dir / f"scene_{scene_index}" / "keyframes").resolve()
        target = (kf_dir / filename).resolve()
        if target.parent != kf_dir or not target.is_file():
            raise HTTPException(status_code=404, detail="Keyframe not found")
        return FileResponse(target, media_type="image/png", filename=filename)

    return app


__all__ = ["CreateJobRequest", "JobManager", "JobRecord", "create_app"]
