"""Thread-safe background job coordinator and SSE event broadcaster."""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from manim_harness.agent.graph import LLMClient, StageRetryPolicy
from manim_harness.audio.timeline import NarrationSyncConfig
from manim_harness.memory.episodic_memory import DualChannelMemoryBank
from manim_harness.memory.judge import MemoryRelevanceJudge
from manim_harness.pipeline.multi_scene import run_multi_scene
from manim_harness.sandbox.docker_runner import DockerSandboxRunner
from manim_harness.server.models import TERMINAL_STATUSES, CreateJobRequest, JobRecord
from manim_harness.server.repository import JobRepository
from manim_harness.server.serializers import build_completed_event
from manim_harness.verify.vlm_reviewer import VLMVisualReviewer


class QueueFullError(Exception):
    """The bounded job queue has no free slot."""


_LOGGER = logging.getLogger(__name__)


class JobManager:
    """Thread-safe registry managing async animation jobs, persistence, and SSE streams."""

    def __init__(
        self,
        output_base: Path,
        max_active_jobs: int = 2,
        db_path: Path | None = None,
        repository: JobRepository | None = None,
        max_cached_jobs: int = 64,
        max_queued_jobs: int = 32,
        max_memory_events: int = 200,
    ) -> None:
        self.output_base = output_base
        self._repo = repository or JobRepository(output_base=output_base, db_path=db_path)
        self.db_path = self._repo.db_path
        self._lock = threading.Lock()
        self._active: dict[str, JobRecord] = {}
        self._cache: OrderedDict[str, JobRecord] = OrderedDict()
        self._queue: deque[tuple[JobRecord, Callable[[], None]]] = deque()
        self._queue_cond = threading.Condition(self._lock)
        self._queued_count = 0
        self.max_cached_jobs = max(0, max_cached_jobs)
        self.max_queued_jobs = max(1, max_queued_jobs)
        self.max_memory_events = max(1, max_memory_events)
        self._repo.mark_stale_interrupted()
        self._repo.import_legacy_meta()
        for index in range(max(1, max_active_jobs)):
            threading.Thread(
                target=self._run_queued,
                daemon=True,
                name=f"manim-worker-{index}",
            ).start()

    def _run_queued(self) -> None:
        """Run jobs using a fixed number of workers and a removable bounded queue."""
        while True:
            with self._queue_cond:
                while not self._queue:
                    self._queue_cond.wait()
                rec, work = self._queue.popleft()
                self._queued_count -= 1
            try:
                work()
            except Exception as exc:
                _LOGGER.exception("Job worker failed before normal cleanup: %s", rec.job_id)
                with rec.cond:
                    rec.error = f"{type(exc).__name__}: {exc}"
                    rec.status = "error"
                    rec.cond.notify_all()
                try:
                    self._repo.save_job(rec)
                except Exception:
                    _LOGGER.exception("Could not persist failed job: %s", rec.job_id)
                self._retire(rec)

    def _cache_record(self, rec: JobRecord) -> None:
        if self.max_cached_jobs == 0:
            return
        with self._lock:
            self._cache[rec.job_id] = rec
            self._cache.move_to_end(rec.job_id)
            while len(self._cache) > self.max_cached_jobs:
                self._cache.popitem(last=False)

    def _retire(self, rec: JobRecord) -> None:
        with self._lock:
            self._active.pop(rec.job_id, None)
            if self.max_cached_jobs:
                self._cache[rec.job_id] = rec
                self._cache.move_to_end(rec.job_id)
                while len(self._cache) > self.max_cached_jobs:
                    self._cache.popitem(last=False)

    def _append_event(self, rec: JobRecord, event: dict[str, Any]) -> None:
        """Persist and publish one event in the same order for every subscriber."""
        with rec.cond:
            if event.get("type") == "scenes_planned":
                rec.planned_scenes = list(event.get("scenes", []))
            event_id = self._repo.append_event(rec.job_id, event)
            if len(rec.events) == rec.events.maxlen:
                rec.evicted_through_id = rec.events[0][0]
            rec.events.append((event_id, event))
            rec.last_event_id = event_id
            rec.cond.notify_all()

    def get(self, job_id: str) -> JobRecord | None:
        """Look up a job record by ID."""
        with self._lock:
            rec = self._active.get(job_id)
            if rec is not None:
                return rec
            rec = self._cache.get(job_id)
            if rec is not None:
                self._cache.move_to_end(job_id)
                return rec
        rec = self._repo.get_job(job_id, recent_events_limit=self.max_memory_events)
        if rec is not None and rec.status in TERMINAL_STATUSES:
            self._cache_record(rec)
        return rec

    def list_jobs(self, limit: int = 20) -> list[JobRecord]:
        """Return up to `limit` most recent jobs in reverse chronological order."""
        limit = max(0, limit)
        recent = {rec.job_id: rec for rec in self._repo.list_recent(limit)}
        with self._lock:
            recent.update(self._active)
        return sorted(recent.values(), key=lambda rec: (rec.created_at, rec.job_id), reverse=True)[
            :limit
        ]

    def publish(self, job_id: str, event: dict[str, Any]) -> None:
        """Broadcast an SSE event to listeners and persist it to SQLite."""
        rec = self.get(job_id)
        if rec is None:
            return
        self._append_event(rec, {"ts": round(time.time(), 3), **event})

    def cancel(self, job_id: str) -> str | None:
        """Request cancellation for a queued or running job."""
        rec = self.get(job_id)
        if rec is None:
            return None
        removed_from_queue = False
        with self._queue_cond:
            for item in self._queue:
                if item[0] is rec:
                    self._queue.remove(item)
                    self._queued_count -= 1
                    removed_from_queue = True
                    break
        with rec.cond:
            if rec.status in TERMINAL_STATUSES:
                return rec.status
            rec.cancelled.set()
            if rec.status == "queued":
                rec.status = "cancelled"
            status_now = rec.status
            self._append_event(
                rec,
                {
                    "ts": round(time.time(), 3),
                    "type": "job_cancelled",
                    "job_id": job_id,
                    "status": status_now,
                },
            )
            self._repo.save_job(rec)
            rec.cond.notify_all()
        if removed_from_queue:
            self._retire(rec)
        return status_now

    def iter_events(self, job_id: str) -> Iterator[str]:
        """Yield SSE-formatted event strings until the job reaches a terminal state."""
        rec = self.get(job_id)
        if rec is None:
            return
        last_sent_id = 0
        need_db = True
        while True:
            if need_db:
                for event_id, event in self._repo.iter_events(job_id, after_id=last_sent_id):
                    last_sent_id = event_id
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                need_db = False
            with rec.cond:
                if last_sent_id < rec.evicted_through_id:
                    need_db = True
                    pending = []
                    done = False
                    keepalive = False
                else:
                    pending = [(eid, ev) for eid, ev in rec.events if eid > last_sent_id]
                    done = not pending and rec.status in TERMINAL_STATUSES
                    keepalive = not pending and not done and not rec.cond.wait(timeout=15.0)
            if need_db:
                continue
            if done:
                break
            if keepalive:
                yield ": keepalive\n\n"
            if not pending:
                continue
            for event_id, event in pending:
                last_sent_id = event_id
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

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
        memory_judge: MemoryRelevanceJudge | None = None,
        memory_coarse_top_k_pos: int = 5,
        memory_coarse_top_k_neg: int = 5,
        memory_coarse_min_relevance: float = 0.05,
        pipeline_fn: Callable[..., dict[str, Any]] | None = None,
        concat_fn: Callable[[list[Path], Path], Path | None] | None = None,
        retry_policy: StageRetryPolicy | None = None,
        narration_sync_config: NarrationSyncConfig | None = None,
    ) -> JobRecord:
        """Enqueue a new background multi-scene job for the fixed worker pool."""
        job_id = uuid.uuid4().hex[:10]
        job_dir = self.output_base / f"job_{job_id}"
        rec = JobRecord(
            job_id=job_id,
            prompt=req.prompt,
            variant="full",
            num_scenes=req.num_scenes,
            max_concurrency=req.max_concurrency,
            max_retries=req.max_retries,
            model=model,
            output_dir=job_dir,
        )
        rec.events = deque(maxlen=self.max_memory_events)
        with self._lock:
            if self._queued_count >= self.max_queued_jobs:
                raise QueueFullError("Job queue is full")
            self._queued_count += 1
            self._active[job_id] = rec
        try:
            with rec.cond:
                self._repo.save_job(rec)
        except Exception:
            with self._lock:
                self._queued_count -= 1
                self._active.pop(job_id, None)
            raise

        def _worker() -> None:
            with rec.cond:
                if rec.cancelled.is_set() or rec.status == "cancelled":
                    rec.status = "cancelled"
                else:
                    rec.status = "running"
                self._repo.save_job(rec)
                rec.cond.notify_all()
                cancelled_before_start = rec.status == "cancelled"
            if cancelled_before_start:
                self._retire(rec)
                return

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
                    memory_top_k_pos=memory_top_k_pos,
                    memory_top_k_neg=memory_top_k_neg,
                    memory_min_relevance=memory_min_relevance,
                    memory_judge=memory_judge,
                    memory_coarse_top_k_pos=memory_coarse_top_k_pos,
                    memory_coarse_top_k_neg=memory_coarse_top_k_neg,
                    memory_coarse_min_relevance=memory_coarse_min_relevance,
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
                    self._append_event(rec, completed_ev)
                    rec.status = res.status
                    self._repo.save_job(rec)
                    rec.cond.notify_all()
                self._retire(rec)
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
                    self._append_event(rec, fail_ev)
                    rec.status = "error"
                    self._repo.save_job(rec)
                    rec.cond.notify_all()
                self._retire(rec)

        with self._queue_cond:
            if rec.cancelled.is_set():
                self._queued_count -= 1
                retire_cancelled = True
            else:
                self._queue.append((rec, _worker))
                self._queue_cond.notify()
                retire_cancelled = False
        if retire_cancelled:
            self._retire(rec)
        return rec
