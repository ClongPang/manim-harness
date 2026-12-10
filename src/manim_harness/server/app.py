"""FastAPI + LangGraph SSE streaming server for multi-scene Manim generation."""

from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from manim_harness.agent.graph import LLMClient
from manim_harness.config import load_settings
from manim_harness.memory.episodic_memory import DualChannelMemoryBank
from manim_harness.pipeline.multi_scene import MultiSceneResult, run_multi_scene
from manim_harness.sandbox.docker_runner import DockerSandboxRunner, SandboxConfig
from manim_harness.verify.vlm_reviewer import VLMVisualReviewer

_STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
_FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
    '<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0%" stop-color="#0071e3"/><stop offset="100%" stop-color="#5e5ce6"/>'
    '</linearGradient></defs>'
    '<rect width="64" height="64" rx="16" fill="url(#g)"/>'
    '<polygon points="24,18 48,32 24,46" fill="#ffffff"/>'
    "</svg>"
)
_TERMINAL_STATUSES = {"succeeded", "partial", "failed", "error", "cancelled", "interrupted"}


class CreateJobRequest(BaseModel):
    """Request payload for submitting an async multi-scene animation job."""

    prompt: str = Field(..., min_length=3, description="Animation topic or description.")
    num_scenes: int = Field(default=1, ge=1, le=4)
    max_concurrency: int = Field(default=2, ge=1, le=4)
    max_retries: int = Field(default=3, ge=1, le=5)
    variant: Literal["v0", "v1", "v2", "v3"] = "v3"
    model: Optional[str] = None
    enable_narration: bool = False
    tts_voice: Optional[str] = None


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
    events: list[dict[str, Any]] = field(default_factory=list)
    planned_scenes: list[dict[str, Any]] = field(default_factory=list)
    result: Optional[MultiSceneResult] = None
    error: str = ""
    cond: threading.Condition = field(default_factory=threading.Condition)
    cancelled: threading.Event = field(default_factory=threading.Event)


class JobManager:
    """Thread-safe registry managing async animation jobs, persistence, and SSE streams."""

    def __init__(self, output_base: Path, max_active_jobs: int = 2) -> None:
        self.output_base = output_base
        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self._order: list[str] = []
        self._job_semaphore = threading.BoundedSemaphore(max(1, max_active_jobs))
        self._load_persisted_jobs()

    def _persist(self, rec: JobRecord) -> None:
        with rec.cond:
            payload = {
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
                "planned_scenes": list(rec.planned_scenes),
                "result": rec.result.model_dump() if rec.result is not None else None,
            }
        rec.output_dir.mkdir(parents=True, exist_ok=True)
        (rec.output_dir / "job_meta.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _load_persisted_jobs(self) -> None:
        if not self.output_base.exists():
            return
        loaded: list[JobRecord] = []
        for meta_path in self.output_base.glob("job_*/job_meta.json"):
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                raw_status = str(data.get("status", "unknown"))
                if raw_status in {"queued", "running"}:
                    raw_status = "interrupted"
                raw_result = data.get("result")
                parsed_result = (
                    MultiSceneResult.model_validate(raw_result)
                    if isinstance(raw_result, dict)
                    else None
                )
                loaded.append(
                    JobRecord(
                        job_id=str(data["job_id"]),
                        prompt=str(data.get("prompt", "")),
                        variant=str(data.get("variant", "v3")),
                        num_scenes=int(data.get("num_scenes", 1)),
                        max_concurrency=int(data.get("max_concurrency", 2)),
                        max_retries=int(data.get("max_retries", 3)),
                        model=str(data.get("model", "")),
                        output_dir=meta_path.parent,
                        status=raw_status,
                        created_at=float(data.get("created_at", meta_path.stat().st_mtime)),
                        planned_scenes=list(data.get("planned_scenes", [])),
                        result=parsed_result,
                        error=str(data.get("error", "") or ""),
                    )
                )
            except Exception:  # noqa: BLE001
                continue

        loaded.sort(key=lambda r: r.created_at)
        with self._lock:
            for rec in loaded:
                self._jobs[rec.job_id] = rec
                self._order.append(rec.job_id)

    def get(self, job_id: str) -> Optional[JobRecord]:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self, limit: int = 20) -> list[JobRecord]:
        with self._lock:
            ids = list(reversed(self._order[-limit:]))
            return [self._jobs[jid] for jid in ids if jid in self._jobs]

    def publish(self, job_id: str, event: dict[str, Any]) -> None:
        rec = self.get(job_id)
        if rec is None:
            return
        payload = {"ts": round(time.time(), 3), **event}
        with rec.cond:
            if payload.get("type") == "scenes_planned":
                rec.planned_scenes = list(payload.get("scenes", []))
            rec.events.append(payload)
            rec.cond.notify_all()

    def cancel(self, job_id: str) -> Optional[str]:
        rec = self.get(job_id)
        if rec is None:
            return None
        with rec.cond:
            if rec.status in _TERMINAL_STATUSES:
                return rec.status
            rec.cancelled.set()
            if rec.status == "queued":
                rec.status = "cancelled"
            status_now = rec.status
            rec.cond.notify_all()
        self._persist(rec)
        self.publish(job_id, {"type": "job_cancelled", "job_id": job_id, "status": status_now})
        return status_now

    def iter_events(self, job_id: str) -> Iterator[str]:
        rec = self.get(job_id)
        if rec is None:
            return
        idx = 0
        while True:
            batch: list[dict[str, Any]] = []
            done = False
            with rec.cond:
                while idx >= len(rec.events) and rec.status not in _TERMINAL_STATUSES:
                    notified = rec.cond.wait(timeout=15.0)
                    if not notified and idx >= len(rec.events) and rec.status not in _TERMINAL_STATUSES:
                        yield ": keepalive\n\n"
                if idx < len(rec.events):
                    batch = list(rec.events[idx:])
                    idx += len(batch)
                done = (idx >= len(rec.events)) and (rec.status in _TERMINAL_STATUSES)

            for ev in batch:
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
            if done:
                break

    def submit(
        self,
        *,
        req: CreateJobRequest,
        runner: DockerSandboxRunner,
        llm_client: Optional[LLMClient],
        vlm_reviewer: Optional[VLMVisualReviewer],
        memory_bank: Optional[DualChannelMemoryBank],
        model: str,
        memory_top_k_pos: int,
        memory_top_k_neg: int,
        memory_min_relevance: float,
        pipeline_fn: Optional[Callable[..., dict[str, Any]]] = None,
        concat_fn: Optional[Callable[[list[Path], Path], Optional[Path]]] = None,
    ) -> JobRecord:
        job_id = uuid.uuid4().hex[:10]
        job_dir = self.output_base / f"job_{job_id}"
        rec = JobRecord(
            job_id=job_id,
            prompt=req.prompt,
            variant=req.variant,
            num_scenes=req.num_scenes,
            max_concurrency=req.max_concurrency,
            max_retries=req.max_retries,
            model=model,
            output_dir=job_dir,
        )
        with self._lock:
            self._jobs[job_id] = rec
            self._order.append(job_id)
        self._persist(rec)

        def _worker() -> None:
            with self._job_semaphore:
                if rec.cancelled.is_set():
                    cancel_ev = {
                        "ts": round(time.time(), 3),
                        "type": "job_failed",
                        "job_id": job_id,
                        "error": "Cancelled before start",
                    }
                    with rec.cond:
                        rec.events.append(cancel_ev)
                        rec.status = "cancelled"
                        rec.cond.notify_all()
                    self._persist(rec)
                    return

                with rec.cond:
                    rec.status = "running"
                    rec.cond.notify_all()
                self._persist(rec)

                try:
                    res = run_multi_scene(
                        job_id=job_id,
                        prompt=req.prompt,
                        output_dir=job_dir,
                        runner=runner,
                        llm_client=llm_client,
                        vlm_reviewer=vlm_reviewer,
                        memory_bank=memory_bank,
                        model=model,
                        num_scenes=req.num_scenes,
                        max_concurrency=req.max_concurrency,
                        max_retries=req.max_retries,
                        variant=req.variant,
                        memory_top_k_pos=memory_top_k_pos,
                        memory_top_k_neg=memory_top_k_neg,
                        memory_min_relevance=memory_min_relevance,
                        on_event=lambda ev: self.publish(job_id, ev),
                        pipeline_fn=pipeline_fn,
                        concat_fn=concat_fn,
                        enable_narration=req.enable_narration,
                        tts_voice=req.tts_voice,
                        cancel_event=rec.cancelled,
                    )
                    has_subtitles = bool(res.subtitles_path) or (job_dir / "subtitles.vtt").is_file()
                    completed_ev = {
                        "ts": round(time.time(), 3),
                        "type": "job_completed",
                        "job_id": job_id,
                        "status": res.status,
                        "final_video_url": f"/api/jobs/{job_id}/video"
                        if res.final_video_path
                        else None,
                        "subtitles_url": f"/api/jobs/{job_id}/subtitles.vtt"
                        if has_subtitles
                        else None,
                        "elapsed_seconds": res.elapsed_seconds,
                        "total_prompt_tokens": res.total_prompt_tokens,
                        "total_completion_tokens": res.total_completion_tokens,
                        "scenes": [
                            {
                                **s.model_dump(),
                                "video_url": f"/api/jobs/{job_id}/scenes/{s.index}/video"
                                if s.video_path
                                else None,
                                "keyframe_urls": [
                                    f"/api/jobs/{job_id}/scenes/{s.index}/keyframes/{kf}"
                                    for kf in s.keyframes
                                ],
                            }
                            for s in res.scenes
                        ],
                    }
                    with rec.cond:
                        rec.result = res
                        rec.events.append(completed_ev)
                        rec.status = res.status
                        rec.cond.notify_all()
                    self._persist(rec)
                except Exception as exc:  # noqa: BLE001
                    err_msg = f"{type(exc).__name__}: {exc}"
                    fail_ev = {
                        "ts": round(time.time(), 3),
                        "type": "job_failed",
                        "job_id": job_id,
                        "error": err_msg,
                    }
                    with rec.cond:
                        rec.error = err_msg
                        rec.events.append(fail_ev)
                        rec.status = "error"
                        rec.cond.notify_all()
                    self._persist(rec)

        threading.Thread(target=_worker, daemon=True, name=f"manim-job-{job_id}").start()
        return rec


def _resolve_subtitles_file(rec: JobRecord) -> Optional[Path]:
    candidates: list[Path] = []
    if rec.result and rec.result.subtitles_path:
        candidates.append(Path(rec.result.subtitles_path))
    candidates.append(rec.output_dir / "subtitles.vtt")
    candidates.append(rec.output_dir / "scene_1" / "subtitles.vtt")
    return next((p for p in candidates if p.is_file()), None)


def _serialize_job(rec: JobRecord) -> dict[str, Any]:
    with rec.cond:
        scenes_payload: list[dict[str, Any]] = []
        if rec.result is not None:
            for s in rec.result.scenes:
                scenes_payload.append(
                    {
                        **s.model_dump(),
                        "video_url": f"/api/jobs/{rec.job_id}/scenes/{s.index}/video"
                        if s.video_path
                        else None,
                        "keyframe_urls": [
                            f"/api/jobs/{rec.job_id}/scenes/{s.index}/keyframes/{kf}"
                            for kf in s.keyframes
                        ],
                    }
                )
        else:
            scenes_payload = list(rec.planned_scenes)

        final_video_url = (
            f"/api/jobs/{rec.job_id}/video"
            if rec.result is not None and rec.result.final_video_path
            else None
        )
        sub_file = _resolve_subtitles_file(rec)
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
            "events": list(rec.events[-100:]),
        }


def create_app(
    *,
    output_base: Path = Path("outputs/studio"),
    runner: Optional[DockerSandboxRunner] = None,
    llm_client: Optional[LLMClient] = None,
    vlm_reviewer: Optional[VLMVisualReviewer] = None,
    memory_bank: Optional[DualChannelMemoryBank] = None,
    pipeline_fn: Optional[Callable[..., dict[str, Any]]] = None,
    concat_fn: Optional[Callable[[list[Path], Path], Optional[Path]]] = None,
    default_model: Optional[str] = None,
    max_active_jobs: int = 2,
) -> FastAPI:
    """Create and configure the FastAPI studio application."""
    settings = load_settings()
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
    resolved_vlm = (
        vlm_reviewer
        if vlm_reviewer is not None
        else VLMVisualReviewer(
            model=settings.vlm_model,
            api_key=settings.vlm_api_key,
            api_base=settings.vlm_api_base,
            min_score=settings.vlm_min_score,
            sandbox_image=settings.sandbox_image,
        )
    )
    resolved_memory = (
        memory_bank
        if memory_bank is not None
        else DualChannelMemoryBank(db_path=Path(settings.memory_db_path))
    )
    resolved_model = default_model or settings.llm_model
    manager = JobManager(output_base=output_base, max_active_jobs=max_active_jobs)

    app = FastAPI(
        title="manim-harness Studio",
        description="Self-healing multi-scene Manim animation service with LangGraph SSE streaming.",
        version="0.2.0",
    )
    app.state.job_manager = manager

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
        }

    @app.get("/api/memory/stats")
    def memory_stats() -> dict[str, Any]:
        return resolved_memory.stats()

    @app.post("/api/jobs", status_code=202)
    def create_job(req: CreateJobRequest) -> dict[str, Any]:
        rec = manager.submit(
            req=req,
            runner=resolved_runner,
            llm_client=llm_client,
            vlm_reviewer=resolved_vlm,
            memory_bank=resolved_memory,
            model=req.model or resolved_model,
            memory_top_k_pos=settings.memory_top_k_pos,
            memory_top_k_neg=settings.memory_top_k_neg,
            memory_min_relevance=settings.memory_min_relevance,
            pipeline_fn=pipeline_fn,
            concat_fn=concat_fn,
        )
        return {"job_id": rec.job_id, "status": rec.status}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict[str, Any]:
        status_now = manager.cancel(job_id)
        if status_now is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return {"job_id": job_id, "status": status_now}

    @app.get("/api/jobs")
    def list_jobs(limit: int = 20) -> dict[str, Any]:
        jobs = manager.list_jobs(limit=limit)
        return {
            "jobs": [
                {
                    "job_id": j.job_id,
                    "prompt": j.prompt,
                    "variant": j.variant,
                    "num_scenes": j.num_scenes,
                    "status": j.status,
                    "created_at": j.created_at,
                    "final_video_url": f"/api/jobs/{j.job_id}/video"
                    if j.result and j.result.final_video_path
                    else None,
                    "subtitles_url": f"/api/jobs/{j.job_id}/subtitles.vtt"
                    if _resolve_subtitles_file(j)
                    else None,
                }
                for j in jobs
            ]
        }

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        rec = manager.get(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return _serialize_job(rec)

    @app.get("/api/jobs/{job_id}/events")
    def stream_job_events(job_id: str) -> StreamingResponse:
        rec = manager.get(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Job not found")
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
        rec = manager.get(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Job not found")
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
        rec = manager.get(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Job not found")
        sub_file = _resolve_subtitles_file(rec)
        if sub_file is None:
            raise HTTPException(status_code=404, detail="Subtitles not available")
        return FileResponse(sub_file, media_type="text/vtt", filename=f"{job_id}_subtitles.vtt")

    @app.get("/api/jobs/{job_id}/narration")
    def get_narration(job_id: str) -> dict[str, Any]:
        rec = manager.get(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Job not found")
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
                    except Exception:  # noqa: BLE001
                        continue
        return {"job_id": job_id, "scenes": scenes_nar}

    @app.get("/api/jobs/{job_id}/scenes/{scene_index}/code")
    def get_scene_code(job_id: str, scene_index: int) -> dict[str, Any]:
        rec = manager.get(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Job not found")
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
        rec = manager.get(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Job not found")
        video_file: Optional[Path] = None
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
        rec = manager.get(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Job not found")
        kf_dir = (rec.output_dir / f"scene_{scene_index}" / "keyframes").resolve()
        target = (kf_dir / filename).resolve()
        if target.parent != kf_dir or not target.is_file():
            raise HTTPException(status_code=404, detail="Keyframe not found")
        return FileResponse(target, media_type="image/png", filename=filename)

    return app
