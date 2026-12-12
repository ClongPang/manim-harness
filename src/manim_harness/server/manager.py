"""Thread-safe background job coordinator and SSE event broadcaster."""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from manim_harness.agent.graph import LLMClient, StageRetryPolicy
from manim_harness.audio.timeline import NarrationSyncConfig
from manim_harness.memory.episodic_memory import DualChannelMemoryBank
from manim_harness.pipeline.multi_scene import run_multi_scene
from manim_harness.sandbox.docker_runner import DockerSandboxRunner
from manim_harness.server.models import TERMINAL_STATUSES, CreateJobRequest, JobRecord
from manim_harness.server.repository import JobRepository
from manim_harness.server.serializers import build_completed_event
from manim_harness.verify.vlm_reviewer import VLMVisualReviewer


class JobManager:
    """Thread-safe registry managing async animation jobs, persistence, and SSE streams."""

    def __init__(
        self,
        output_base: Path,
        max_active_jobs: int = 2,
        db_path: Path | None = None,
        repository: JobRepository | None = None,
    ) -> None:
        self.output_base = output_base
        self._repo = repository or JobRepository(output_base=output_base, db_path=db_path)
        self.db_path = self._repo.db_path
        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self._order: list[str] = []
        self._job_semaphore = threading.BoundedSemaphore(max(1, max_active_jobs))
        for rec in self._repo.load_all():
            self._jobs[rec.job_id] = rec
            self._order.append(rec.job_id)

    def get(self, job_id: str) -> JobRecord | None:
        """Look up a job record by ID."""
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self, limit: int = 20) -> list[JobRecord]:
        """Return up to `limit` most recent jobs in reverse chronological order."""
        with self._lock:
            ids = list(reversed(self._order[-limit:]))
            return [self._jobs[jid] for jid in ids if jid in self._jobs]

    def publish(self, job_id: str, event: dict[str, Any]) -> None:
        """Broadcast an SSE event to listeners and persist it to SQLite."""
        rec = self.get(job_id)
        if rec is None:
            return
        payload = {"ts": round(time.time(), 3), **event}
        with rec.cond:
            if payload.get("type") == "scenes_planned":
                rec.planned_scenes = list(payload.get("scenes", []))
            rec.events.append(payload)
            rec.cond.notify_all()
        self._repo.append_event(job_id, payload)

    def cancel(self, job_id: str) -> str | None:
        """Request cancellation for a queued or running job."""
        rec = self.get(job_id)
        if rec is None:
            return None
        with rec.cond:
            if rec.status in TERMINAL_STATUSES:
                return rec.status
            rec.cancelled.set()
            if rec.status == "queued":
                rec.status = "cancelled"
            status_now = rec.status
            rec.cond.notify_all()
        self._repo.save_job(rec)
        self.publish(job_id, {"type": "job_cancelled", "job_id": job_id, "status": status_now})
        return status_now

    def iter_events(self, job_id: str) -> Iterator[str]:
        """Yield SSE-formatted event strings until the job reaches a terminal state."""
        rec = self.get(job_id)
        if rec is None:
            return
        idx = 0
        while True:
            batch: list[dict[str, Any]] = []
            done = False
            with rec.cond:
                while idx >= len(rec.events) and rec.status not in TERMINAL_STATUSES:
                    notified = rec.cond.wait(timeout=15.0)
                    if (
                        not notified
                        and idx >= len(rec.events)
                        and rec.status not in TERMINAL_STATUSES
                    ):
                        yield ": keepalive\n\n"
                if idx < len(rec.events):
                    batch = list(rec.events[idx:])
                    idx += len(batch)
                done = (idx >= len(rec.events)) and (rec.status in TERMINAL_STATUSES)

            for ev in batch:
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
            if done:
                break

    def submit(
        self,
        *,
        req: CreateJobRequest,
        runner: DockerSandboxRunner,
        llm_client: LLMClient | None,
        vlm_reviewer: VLMVisualReviewer | None,
        memory_bank: DualChannelMemoryBank | None,
        model: str,
        memory_top_k_pos: int,
        memory_top_k_neg: int,
        memory_min_relevance: float,
        pipeline_fn: Callable[..., dict[str, Any]] | None = None,
        concat_fn: Callable[[list[Path], Path], Path | None] | None = None,
        retry_policy: StageRetryPolicy | None = None,
        narration_sync_config: NarrationSyncConfig | None = None,
    ) -> JobRecord:
        """Enqueue a new background multi-scene job and start its worker thread."""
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
        self._repo.save_job(rec)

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
                    self._repo.append_event(job_id, cancel_ev)
                    self._repo.save_job(rec)
                    return

                with rec.cond:
                    rec.status = "running"
                    rec.cond.notify_all()
                self._repo.save_job(rec)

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
                        retry_policy=retry_policy,
                        narration_sync_config=narration_sync_config,
                    )
                    completed_ev = build_completed_event(job_id, job_dir, res)
                    with rec.cond:
                        rec.result = res
                        rec.events.append(completed_ev)
                        rec.status = res.status
                        rec.cond.notify_all()
                    self._repo.append_event(job_id, completed_ev)
                    self._repo.save_job(rec)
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
                    self._repo.append_event(job_id, fail_ev)
                    self._repo.save_job(rec)

        threading.Thread(target=_worker, daemon=True, name=f"manim-job-{job_id}").start()
        return rec
