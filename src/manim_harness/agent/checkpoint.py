"""Persistent SQLite checkpointer for LangGraph single-scene self-healing runs."""

from __future__ import annotations

import random
import sqlite3
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    get_checkpoint_metadata,
    writes_sort_key,
)


class SQLiteCheckpointSaver(BaseCheckpointSaver[str]):
    """WAL-mode SQLite checkpoint saver matching LangGraph BaseCheckpointSaver semantics."""

    def __init__(self, db_path: Path | str) -> None:
        super().__init__()
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS checkpoints (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    checkpoint_id TEXT NOT NULL,
                    parent_checkpoint_id TEXT,
                    type TEXT NOT NULL,
                    checkpoint BLOB NOT NULL,
                    metadata_type TEXT NOT NULL,
                    metadata BLOB NOT NULL,
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
                );

                CREATE TABLE IF NOT EXISTS checkpoint_blobs (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    channel TEXT NOT NULL,
                    version TEXT NOT NULL,
                    type TEXT NOT NULL,
                    value BLOB NOT NULL,
                    PRIMARY KEY (thread_id, checkpoint_ns, channel, version)
                );

                CREATE TABLE IF NOT EXISTS checkpoint_writes (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    checkpoint_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    idx INTEGER NOT NULL,
                    channel TEXT NOT NULL,
                    type TEXT NOT NULL,
                    value BLOB NOT NULL,
                    task_path TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
                );
                """
            )

    def has_checkpoint(self, thread_id: str, checkpoint_ns: str = "") -> bool:
        """Return True if at least one checkpoint exists for ``thread_id``."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM checkpoints
                WHERE thread_id = ? AND checkpoint_ns = ?
                LIMIT 1
                """,
                (thread_id, checkpoint_ns),
            ).fetchone()
            return row is not None

    def _load_blobs(
        self,
        conn: sqlite3.Connection,
        thread_id: str,
        checkpoint_ns: str,
        versions: ChannelVersions,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for channel, version in versions.items():
            row = conn.execute(
                """
                SELECT type, value FROM checkpoint_blobs
                WHERE thread_id = ? AND checkpoint_ns = ? AND channel = ? AND version = ?
                """,
                (thread_id, checkpoint_ns, channel, str(version)),
            ).fetchone()
            if row is None:
                continue
            val_type, val_bytes = row
            if val_type == "empty":
                continue
            result[channel] = self.serde.loads_typed((val_type, val_bytes))
        return result

    def _load_writes(
        self,
        conn: sqlite3.Connection,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
    ) -> list[tuple[str, str, Any]]:
        rows = conn.execute(
            """
            SELECT task_id, idx, channel, type, value, task_path
            FROM checkpoint_writes
            WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
            """,
            (thread_id, checkpoint_ns, checkpoint_id),
        ).fetchall()
        ordered = sorted(rows, key=lambda r: writes_sort_key(r[5], r[0], r[1]))
        return [(r[0], r[2], self.serde.loads_typed((r[3], r[4]))) for r in ordered]

    def _row_to_tuple(
        self,
        conn: sqlite3.Connection,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
        parent_checkpoint_id: str | None,
        ckpt_type: str,
        ckpt_bytes: bytes,
        meta_type: str,
        meta_bytes: bytes,
        *,
        config_override: RunnableConfig | None = None,
    ) -> CheckpointTuple:
        checkpoint_data: Checkpoint = self.serde.loads_typed((ckpt_type, ckpt_bytes))
        metadata: CheckpointMetadata = self.serde.loads_typed((meta_type, meta_bytes))
        blobs = self._load_blobs(
            conn,
            thread_id,
            checkpoint_ns,
            checkpoint_data["channel_versions"],
        )
        pending_writes = self._load_writes(conn, thread_id, checkpoint_ns, checkpoint_id)
        cfg: RunnableConfig = (
            config_override
            if config_override is not None
            else {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": checkpoint_id,
                }
            }
        )
        parent_cfg: RunnableConfig | None = (
            {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": parent_checkpoint_id,
                }
            }
            if parent_checkpoint_id
            else None
        )
        return CheckpointTuple(
            config=cfg,
            checkpoint={**checkpoint_data, "channel_values": blobs},
            metadata=metadata,
            parent_config=parent_cfg,
            pending_writes=pending_writes,
        )

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        """Fetch a checkpoint tuple by thread_id and optional checkpoint_id."""
        thread_id: str = config["configurable"]["thread_id"]
        checkpoint_ns: str = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = get_checkpoint_id(config)

        with self._lock, self._connect() as conn:
            if checkpoint_id:
                row = conn.execute(
                    """
                    SELECT checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata_type, metadata
                    FROM checkpoints
                    WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                    """,
                    (thread_id, checkpoint_ns, checkpoint_id),
                ).fetchone()
                if row is None:
                    return None
                return self._row_to_tuple(
                    conn,
                    thread_id,
                    checkpoint_ns,
                    row[0],
                    row[1],
                    row[2],
                    row[3],
                    row[4],
                    row[5],
                    config_override=config,
                )

            row = conn.execute(
                """
                SELECT checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata_type, metadata
                FROM checkpoints
                WHERE thread_id = ? AND checkpoint_ns = ?
                ORDER BY checkpoint_id DESC
                LIMIT 1
                """,
                (thread_id, checkpoint_ns),
            ).fetchone()
            if row is None:
                return None
            return self._row_to_tuple(
                conn,
                thread_id,
                checkpoint_ns,
                row[0],
                row[1],
                row[2],
                row[3],
                row[4],
                row[5],
            )

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        """List checkpoints matching optional config, metadata filter, before, and limit."""
        where_clauses: list[str] = []
        params: list[Any] = []
        if config is not None:
            thread_id = config["configurable"].get("thread_id")
            if thread_id is not None:
                where_clauses.append("thread_id = ?")
                params.append(thread_id)
            checkpoint_ns = config["configurable"].get("checkpoint_ns")
            if checkpoint_ns is not None:
                where_clauses.append("checkpoint_ns = ?")
                params.append(checkpoint_ns)
            checkpoint_id = get_checkpoint_id(config)
            if checkpoint_id:
                where_clauses.append("checkpoint_id = ?")
                params.append(checkpoint_id)

        if before is not None and (before_id := get_checkpoint_id(before)):
            where_clauses.append("checkpoint_id < ?")
            params.append(before_id)

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        sql = f"""
            SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                   type, checkpoint, metadata_type, metadata
            FROM checkpoints
            {where_sql}
            ORDER BY checkpoint_id DESC
        """

        results: list[CheckpointTuple] = []
        remaining = limit
        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            for row in rows:
                if remaining is not None and remaining <= 0:
                    break
                meta_obj: CheckpointMetadata = self.serde.loads_typed((row[6], row[7]))
                if filter and not all(
                    query_value == meta_obj.get(query_key)
                    for query_key, query_value in filter.items()
                ):
                    continue
                if remaining is not None:
                    remaining -= 1
                results.append(
                    self._row_to_tuple(
                        conn,
                        row[0],
                        row[1],
                        row[2],
                        row[3],
                        row[4],
                        row[5],
                        row[6],
                        row[7],
                    )
                )
        yield from results

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Persist a checkpoint and its updated channel blobs."""
        c = checkpoint.copy()
        thread_id: str = config["configurable"]["thread_id"]
        checkpoint_ns: str = config["configurable"].get("checkpoint_ns", "")
        parent_checkpoint_id: str | None = config["configurable"].get("checkpoint_id")
        values: dict[str, Any] = c.pop("channel_values")  # type: ignore[misc]

        ckpt_type, ckpt_bytes = self.serde.dumps_typed(c)
        meta_type, meta_bytes = self.serde.dumps_typed(get_checkpoint_metadata(config, metadata))

        blob_rows: list[tuple[str, str, str, str, str, bytes]] = []
        for channel, version in new_versions.items():
            if channel in values:
                val_type, val_bytes = self.serde.dumps_typed(values[channel])
            else:
                val_type, val_bytes = "empty", b""
            blob_rows.append((thread_id, checkpoint_ns, channel, str(version), val_type, val_bytes))

        with self._lock, self._connect() as conn:
            if blob_rows:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO checkpoint_blobs
                        (thread_id, checkpoint_ns, channel, version, type, value)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    blob_rows,
                )
            conn.execute(
                """
                INSERT OR REPLACE INTO checkpoints
                    (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                     type, checkpoint, metadata_type, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    thread_id,
                    checkpoint_ns,
                    checkpoint["id"],
                    parent_checkpoint_id,
                    ckpt_type,
                    ckpt_bytes,
                    meta_type,
                    meta_bytes,
                ),
            )

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint["id"],
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """Persist intermediate channel writes linked to a checkpoint."""
        thread_id: str = config["configurable"]["thread_id"]
        checkpoint_ns: str = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id: str = config["configurable"]["checkpoint_id"]

        ignore_rows: list[tuple[str, str, str, str, int, str, str, bytes, str]] = []
        replace_rows: list[tuple[str, str, str, str, int, str, str, bytes, str]] = []
        for seq_idx, (channel, value) in enumerate(writes):
            idx = WRITES_IDX_MAP.get(channel, seq_idx)
            val_type, val_bytes = self.serde.dumps_typed(value)
            row = (
                thread_id,
                checkpoint_ns,
                checkpoint_id,
                task_id,
                idx,
                channel,
                val_type,
                val_bytes,
                task_path,
            )
            if idx >= 0:
                ignore_rows.append(row)
            else:
                replace_rows.append(row)

        with self._lock, self._connect() as conn:
            if ignore_rows:
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO checkpoint_writes
                        (thread_id, checkpoint_ns, checkpoint_id, task_id, idx,
                         channel, type, value, task_path)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    ignore_rows,
                )
            if replace_rows:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO checkpoint_writes
                        (thread_id, checkpoint_ns, checkpoint_id, task_id, idx,
                         channel, type, value, task_path)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    replace_rows,
                )

    def delete_thread(self, thread_id: str) -> None:
        """Delete all checkpoints, blobs, and writes for ``thread_id``."""
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,))
            conn.execute("DELETE FROM checkpoint_blobs WHERE thread_id = ?", (thread_id,))
            conn.execute("DELETE FROM checkpoint_writes WHERE thread_id = ?", (thread_id,))

    def get_next_version(self, current: str | None, channel: None) -> str:
        """Return a monotonically increasing sortable version string."""
        if current is None:
            current_v = 0
        elif isinstance(current, int):
            current_v = current
        else:
            current_v = int(str(current).split(".")[0])
        next_v = current_v + 1
        next_h = random.random()
        return f"{next_v:032}.{next_h:016}"
