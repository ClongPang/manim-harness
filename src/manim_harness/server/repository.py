"""SQLite WAL persistence repository for Studio jobs and SSE event history."""

from __future__ import annotations

import json
import sqlite3
import time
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

    def append_event(self, job_id: str, payload: dict[str, Any]) -> None:
        """Append a single SSE event payload for a job."""
        ts = float(payload.get("ts", round(time.time(), 3)))
        ev_type = str(payload.get("type", "event"))
        payload_json = json.dumps(payload, ensure_ascii=False)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO job_events (job_id, ts, event_type, payload_json)
                VALUES (?, ?, ?, ?)
                """,
                (job_id, ts, ev_type, payload_json),
            )

    def load_all(self) -> list[JobRecord]:
        """Load persisted jobs and events, marking stale active jobs as interrupted."""
        loaded: list[JobRecord] = []
        seen_ids: set[str] = set()
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM jobs ORDER BY created_at ASC").fetchall()
            interrupted_ids: list[str] = []
            for row in rows:
                jid = str(row["job_id"])
                seen_ids.add(jid)
                raw_status = str(row["status"])
                if raw_status in {"queued", "running"}:
                    raw_status = "interrupted"
                    interrupted_ids.append(jid)
                raw_res = row["result_json"]
                parsed_result = (
                    MultiSceneResult.model_validate_json(raw_res)
                    if isinstance(raw_res, str) and raw_res.strip()
                    else None
                )
                try:
                    planned = json.loads(row["planned_scenes_json"] or "[]")
                except json.JSONDecodeError:
                    planned = []
                ev_rows = conn.execute(
                    "SELECT payload_json FROM job_events WHERE job_id = ? ORDER BY id ASC",
                    (jid,),
                ).fetchall()
                events: list[dict[str, Any]] = []
                for er in ev_rows:
                    try:
                        events.append(json.loads(er["payload_json"]))
                    except json.JSONDecodeError:
                        continue
                loaded.append(
                    JobRecord(
                        job_id=jid,
                        prompt=str(row["prompt"]),
                        variant=str(row["variant"]),
                        num_scenes=int(row["num_scenes"]),
                        max_concurrency=int(row["max_concurrency"]),
                        max_retries=int(row["max_retries"]),
                        model=str(row["model"]),
                        output_dir=Path(str(row["output_dir"])),
                        status=raw_status,
                        created_at=float(row["created_at"]),
                        planned_scenes=list(planned),
                        result=parsed_result,
                        events=events,
                        error=str(row["error"] or ""),
                    )
                )
            if interrupted_ids:
                placeholders = ",".join("?" for _ in interrupted_ids)
                conn.execute(
                    f"UPDATE jobs SET status = 'interrupted', updated_at = ? "
                    f"WHERE job_id IN ({placeholders})",
                    [round(time.time(), 3), *interrupted_ids],
                )

        # One-way legacy import for pre-SQLite job_meta.json directories
        if self.output_base.exists():
            for meta_path in self.output_base.glob("job_*/job_meta.json"):
                try:
                    data = json.loads(meta_path.read_text(encoding="utf-8"))
                    jid = str(data["job_id"])
                    if jid in seen_ids:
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
                    self.save_job(rec)
                    loaded.append(rec)
                except Exception:  # noqa: BLE001, S112
                    continue

        loaded.sort(key=lambda r: r.created_at)
        return loaded
