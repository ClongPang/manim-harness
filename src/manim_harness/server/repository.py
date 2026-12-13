"""SQLite WAL persistence repository for Studio jobs and SSE event history."""

from __future__ import annotations

import json
import sqlite3
import time
from collections import deque
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from manim_harness.pipeline.multi_scene import MultiSceneResult
from manim_harness.server.models import JobRecord


class JobRepository:
    """Persists JobRecord metadata and event streams in SQLite WAL."""

    def __init__(self, output_base: Path, db_path: Path | None = None) -> None:
        self.output_base = output_base
        self.db_path = db_path or (self.output_base / "jobs.db")
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    prompt TEXT NOT NULL,
                    variant TEXT NOT NULL,
                    num_scenes INTEGER NOT NULL,
                    max_concurrency INTEGER NOT NULL,
                    max_retries INTEGER NOT NULL,
                    model TEXT NOT NULL,
                    output_dir TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    planned_scenes_json TEXT NOT NULL DEFAULT '[]',
                    result_json TEXT,
                    error TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_jobs_created_at ON jobs(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);

                CREATE TABLE IF NOT EXISTS job_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    ts REAL NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_job_events_job_id ON job_events(job_id, id);
                """
            )

    def save_job(self, rec: JobRecord) -> None:
        """Insert or update a JobRecord snapshot in SQLite."""
        with rec.cond:
            planned_json = json.dumps(list(rec.planned_scenes), ensure_ascii=False)
            result_json = rec.result.model_dump_json() if rec.result is not None else None
            params = (
                rec.job_id,
                rec.prompt,
                rec.variant,
                rec.num_scenes,
                rec.max_concurrency,
                rec.max_retries,
                rec.model,
                str(rec.output_dir),
                rec.status,
                rec.created_at,
                round(time.time(), 3),
                planned_json,
                result_json,
                rec.error,
            )
        rec.output_dir.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, prompt, variant, num_scenes, max_concurrency, max_retries,
                    model, output_dir, status, created_at, updated_at,
                    planned_scenes_json, result_json, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    status = excluded.status,
                    updated_at = excluded.updated_at,
                    planned_scenes_json = excluded.planned_scenes_json,
                    result_json = excluded.result_json,
                    error = excluded.error
                """,
                params,
            )

    def append_event(self, job_id: str, payload: dict[str, Any]) -> int:
        """Append a single SSE event payload for a job."""
        ts = float(payload.get("ts", round(time.time(), 3)))
        ev_type = str(payload.get("type", "event"))
        payload_json = json.dumps(payload, ensure_ascii=False)
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO job_events (job_id, ts, event_type, payload_json)
                VALUES (?, ?, ?, ?)
                """,
                (job_id, ts, ev_type, payload_json),
            )
            return int(cursor.lastrowid)

    def mark_stale_interrupted(self) -> int:
        """Mark jobs left active by a previous process as interrupted."""
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE jobs SET status = 'interrupted', updated_at = ? "
                "WHERE status IN ('queued', 'running')",
                (round(time.time(), 3),),
            )
            return cursor.rowcount

    def import_legacy_meta(self) -> int:
        """Import pre-SQLite job metadata without loading it into memory."""
        imported = 0
        if self.output_base.exists():
            for meta_path in self.output_base.glob("job_*/job_meta.json"):
                try:
                    data = json.loads(meta_path.read_text(encoding="utf-8"))
                    jid = str(data["job_id"])
                    with self._connect() as conn:
                        exists = conn.execute(
                            "SELECT 1 FROM jobs WHERE job_id = ?", (jid,)
                        ).fetchone()
                    if exists:
                        continue
                    raw_status = str(data.get("status", "unknown"))
                    if raw_status in {"queued", "running"}:
                        raw_status = "interrupted"
                    raw_result = data.get("result")
                    parsed_result = (
                        MultiSceneResult.model_validate(raw_result)
                        if isinstance(raw_result, dict)
                        else None
                    )
                    rec = JobRecord(
                        job_id=jid,
                        prompt=str(data.get("prompt", "")),
                        variant=str(data.get("variant", "full")),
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
                    self.save_job(rec)
                    imported += 1
                except Exception:  # noqa: BLE001, S112
                    continue
        return imported

    def list_recent(self, limit: int = 20) -> list[JobRecord]:
        """Read recent job summaries without loading results or events."""
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT job_id, prompt, variant, num_scenes, max_concurrency,
                          max_retries, model, output_dir, status, created_at,
                          json_extract(result_json, '$.final_video_path') AS final_video_path,
                          json_extract(result_json, '$.subtitles_path') AS subtitles_path
                   FROM jobs ORDER BY created_at DESC, job_id DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [
            JobRecord(
                job_id=str(row["job_id"]),
                prompt=str(row["prompt"]),
                variant=str(row["variant"]),
                num_scenes=int(row["num_scenes"]),
                max_concurrency=int(row["max_concurrency"]),
                max_retries=int(row["max_retries"]),
                model=str(row["model"]),
                output_dir=Path(str(row["output_dir"])),
                status=str(row["status"]),
                created_at=float(row["created_at"]),
                final_video_path=row["final_video_path"],
                subtitles_path=row["subtitles_path"],
            )
            for row in rows
        ]

    def get_job(self, job_id: str, recent_events_limit: int = 100) -> JobRecord | None:
        """Load one job and only its latest events."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                return None
            event_rows = conn.execute(
                "SELECT id, payload_json FROM job_events WHERE job_id = ? ORDER BY id DESC LIMIT ?",
                (job_id, recent_events_limit),
            ).fetchall()
        raw_result = row["result_json"]
        result = (
            MultiSceneResult.model_validate_json(raw_result)
            if isinstance(raw_result, str) and raw_result.strip()
            else None
        )
        try:
            planned = json.loads(row["planned_scenes_json"] or "[]")
        except json.JSONDecodeError:
            planned = []
        rec = JobRecord(
            job_id=job_id,
            prompt=str(row["prompt"]),
            variant=str(row["variant"]),
            num_scenes=int(row["num_scenes"]),
            max_concurrency=int(row["max_concurrency"]),
            max_retries=int(row["max_retries"]),
            model=str(row["model"]),
            output_dir=Path(str(row["output_dir"])),
            status=str(row["status"]),
            created_at=float(row["created_at"]),
            events=deque(maxlen=max(1, recent_events_limit)),
            planned_scenes=list(planned),
            result=result,
            error=str(row["error"] or ""),
        )
        for event_row in reversed(event_rows):
            try:
                event_id = int(event_row["id"])
                rec.events.append((event_id, json.loads(event_row["payload_json"])))
                rec.last_event_id = event_id
            except json.JSONDecodeError:
                continue
        return rec

    def iter_events(
        self, job_id: str, after_id: int = 0, batch_size: int = 200
    ) -> Iterator[tuple[int, dict[str, Any]]]:
        """Yield complete persisted event history in bounded batches."""
        while True:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT id, payload_json FROM job_events "
                    "WHERE job_id = ? AND id > ? ORDER BY id ASC LIMIT ?",
                    (job_id, after_id, batch_size),
                ).fetchall()
            if not rows:
                return
            for row in rows:
                after_id = int(row["id"])
                try:
                    yield after_id, json.loads(row["payload_json"])
                except json.JSONDecodeError:
                    continue
            if len(rows) < batch_size:
                return
