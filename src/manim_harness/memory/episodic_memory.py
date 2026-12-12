"""Dual-channel episodic memory bank (M+ positive patterns / M- failure lessons)."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from manim_harness.memory.distill import (
    distill_lessons_with_llm,
    extract_lessons_from_trace,
)
from manim_harness.memory.models import (
    Embedder,
    LiteLLMEmbedder,
    MemoryEntry,
    RetrievedMemories,
)
from manim_harness.memory.text_features import (
    _compact_snippet,
    _cosine_similarity,
    _safe_fts_query,
    _tokenize_with_bigrams,
)
from manim_harness.memory.vector_index import FaissVectorIndex, VectorIndex


class DualChannelMemoryBank:
    """SQLite WAL + FTS5 + VectorIndex persistent store for M+ (success) and M- (pitfall) memories."""

    def __init__(
        self,
        db_path: Path = Path("data/episodic_memory.db"),
        embedder: Embedder | None = None,
        vector_index: VectorIndex | None = None,
    ) -> None:
        self.db_path = db_path
        self.embedder = embedder
        self.index_path = self.db_path.with_suffix(".faiss")
        self._vector_index: VectorIndex = (
            vector_index if vector_index is not None else FaissVectorIndex(self.index_path)
        )
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._load_or_rebuild_index()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    channel TEXT NOT NULL CHECK(channel IN ('positive', 'negative')),
                    topic TEXT NOT NULL,
                    error_type TEXT NOT NULL DEFAULT '',
                    rule_or_pattern TEXT NOT NULL,
                    code_snippet TEXT NOT NULL DEFAULT '',
                    score INTEGER NOT NULL DEFAULT 8,
                    hits INTEGER NOT NULL DEFAULT 0,
                    embedding TEXT NOT NULL DEFAULT '',
                    used_success INTEGER NOT NULL DEFAULT 0,
                    used_fail INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                    topic,
                    error_type,
                    rule_or_pattern,
                    content='memories',
                    content_rowid='id'
                );

                CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
                    INSERT INTO memories_fts(rowid, topic, error_type, rule_or_pattern)
                    VALUES (new.id, new.topic, new.error_type, new.rule_or_pattern);
                END;

                CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
                    INSERT INTO memories_fts(memories_fts, rowid, topic, error_type, rule_or_pattern)
                    VALUES ('delete', old.id, old.topic, old.error_type, old.rule_or_pattern);
                END;

                CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
                    INSERT INTO memories_fts(memories_fts, rowid, topic, error_type, rule_or_pattern)
                    VALUES ('delete', old.id, old.topic, old.error_type, old.rule_or_pattern);
                    INSERT INTO memories_fts(rowid, topic, error_type, rule_or_pattern)
                    VALUES (new.id, new.topic, new.error_type, new.rule_or_pattern);
                END;
                """
            )
            cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(memories)").fetchall()
            }
            for col_name, col_def in (
                ("embedding", "TEXT NOT NULL DEFAULT ''"),
                ("used_success", "INTEGER NOT NULL DEFAULT 0"),
                ("used_fail", "INTEGER NOT NULL DEFAULT 0"),
            ):
                if col_name not in cols:
                    conn.execute(f"ALTER TABLE memories ADD COLUMN {col_name} {col_def}")

    def _load_or_rebuild_index(self) -> None:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, embedding FROM memories WHERE embedding != '' ORDER BY id ASC"
            ).fetchall()
        self._vector_index.load_or_rebuild(
            [(int(r["id"]), str(r["embedding"])) for r in rows]
        )

    def _compute_embedding(self, text: str) -> list[float] | None:
        if self.embedder is None:
            return None
        try:
            vec = self.embedder(text)
            return vec if vec else None
        except Exception:  # noqa: BLE001
            return None

    def add_positive(
        self,
        topic: str,
        pattern: str,
        code_snippet: str = "",
        score: int = 8,
    ) -> int:
        """Insert a positive reference pattern into M+ (deduplicating exact matches)."""
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            existing = conn.execute(
                """
                SELECT id FROM memories
                WHERE channel = 'positive' AND topic = ? AND rule_or_pattern = ?
                """,
                (topic, pattern),
            ).fetchone()
            if existing is not None:
                return int(existing["id"])
            vec = self._compute_embedding(f"{topic}\n{pattern}")
            emb_json = json.dumps(vec) if vec else ""
            cur = conn.execute(
                """
                INSERT INTO memories (channel, topic, error_type, rule_or_pattern, code_snippet, score, hits, embedding, used_success, used_fail, created_at)
                VALUES ('positive', ?, '', ?, ?, ?, 0, ?, 0, 0, ?)
                """,
                (topic, pattern, code_snippet, score, emb_json, now),
            )
            row_id = int(cur.lastrowid)
        if vec:
            self._vector_index.add(row_id, vec)
        return row_id

    def add_negative(
        self,
        topic: str,
        error_type: str,
        lesson: str,
        code_snippet: str = "",
    ) -> int:
        """Insert a failure pitfall lesson into M- (deduplicating exact matches)."""
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            existing = conn.execute(
                """
                SELECT id FROM memories
                WHERE channel = 'negative' AND error_type = ? AND rule_or_pattern = ?
                """,
                (error_type, lesson),
            ).fetchone()
            if existing is not None:
                return int(existing["id"])
            vec = self._compute_embedding(f"{topic}\n{error_type}: {lesson}")
            emb_json = json.dumps(vec) if vec else ""
            cur = conn.execute(
                """
                INSERT INTO memories (channel, topic, error_type, rule_or_pattern, code_snippet, score, hits, embedding, used_success, used_fail, created_at)
                VALUES ('negative', ?, ?, ?, ?, 8, 0, ?, 0, 0, ?)
                """,
                (topic, error_type, lesson, code_snippet, emb_json, now),
            )
            row_id = int(cur.lastrowid)
        if vec:
            self._vector_index.add(row_id, vec)
        return row_id

    def record_outcome(self, entry_ids: list[int], succeeded: bool) -> None:
        """Record online utility feedback for retrieved memories after a run finishes."""
        if not entry_ids:
            return
        col = "used_success" if succeeded else "used_fail"
        placeholders = ",".join("?" for _ in entry_ids)
        with self._connect() as conn:
            conn.execute(
                f"UPDATE memories SET {col} = {col} + 1 WHERE id IN ({placeholders})",
                entry_ids,
            )

    def _row_to_entry(self, row: sqlite3.Row) -> MemoryEntry:
        return MemoryEntry(
            id=int(row["id"]),
            channel=row["channel"],
            topic=row["topic"],
            error_type=row["error_type"],
            rule_or_pattern=row["rule_or_pattern"],
            code_snippet=row["code_snippet"],
            score=int(row["score"]),
            hits=int(row["hits"]),
            used_success=int(row["used_success"]),
            used_fail=int(row["used_fail"]),
            created_at=row["created_at"],
        )

    def _retrieve_channel(
        self,
        conn: sqlite3.Connection,
        channel: Literal["positive", "negative"],
        query: str,
        top_k: int,
        min_relevance: float,
    ) -> list[tuple[float, MemoryEntry]]:
        if top_k <= 0:
            return []

        rows = conn.execute(
            "SELECT * FROM memories WHERE channel = ?",
            (channel,),
        ).fetchall()
        if not rows:
            return []

        bm25_scores: dict[int, float] = {}
        fts_query = _safe_fts_query(query)
        if fts_query:
            try:
                fts_rows = conn.execute(
                    """
                    SELECT m.id, bm25(memories_fts) AS rank
                    FROM memories_fts
                    JOIN memories m ON m.id = memories_fts.rowid
                    WHERE memories_fts MATCH ? AND m.channel = ?
                    """,
                    (fts_query, channel),
                ).fetchall()
                for frow in fts_rows:
                    raw_rank = float(frow["rank"])
                    bm25_scores[int(frow["id"])] = 1.0 - (1.0 / (1.0 + max(0.0, -raw_rank)))
            except sqlite3.OperationalError:
                bm25_scores = {}

        vector_scores: dict[int, float] = {}
        if self.embedder is not None:
            q_vec = self._compute_embedding(query)
            if q_vec:
                vector_scores = self._vector_index.search(q_vec, top_k=top_k)

        query_vec = _tokenize_with_bigrams(query)
        scored: list[tuple[float, float, MemoryEntry]] = []
        for row in rows:
            entry = self._row_to_entry(row)
            bm25 = bm25_scores.get(entry.id, 0.0)
            if entry.id in vector_scores:
                sem = max(0.0, vector_scores[entry.id])
                relevance = (0.70 * sem + 0.30 * bm25) if bm25 > 0.05 else sem
            else:
                doc_text = f"{entry.topic} {entry.error_type} {entry.rule_or_pattern}"
                cos = _cosine_similarity(query_vec, _tokenize_with_bigrams(doc_text))
                # In tiny DBs FTS5 IDF collapses toward 0; fall back to cosine similarity when bm25 <= 0.05.
                relevance = (0.60 * bm25 + 0.40 * cos) if bm25 > 0.05 else cos
            if relevance < min_relevance:
                continue
            utility = (entry.used_success + 1.0) / (entry.used_success + entry.used_fail + 2.0)
            quality_prior = 0.5 * (min(10, max(1, entry.score)) / 10.0) + 0.5 * utility
            blended = 0.90 * relevance + 0.10 * quality_prior
            scored.append((blended, relevance, entry))

        scored.sort(key=lambda item: (item[0], item[2].score, item[2].id), reverse=True)
        return [(rel, entry) for _, rel, entry in scored[:top_k]]

    def retrieve(
        self,
        query: str,
        top_k_pos: int = 2,
        top_k_neg: int = 3,
        min_relevance: float = 0.25,
        snippet_min_relevance: float = 0.45,
        read_only: bool = False,
    ) -> RetrievedMemories:
        """Hybrid retrieve relevant M+/M- entries gated by `min_relevance`."""
        with self._connect() as conn:
            pos_pairs = self._retrieve_channel(
                conn, "positive", query, top_k_pos, min_relevance
            )
            neg_pairs = self._retrieve_channel(
                conn, "negative", query, top_k_neg, min_relevance
            )

            positives = [e for _, e in pos_pairs]
            negatives = [e for _, e in neg_pairs]
            returned_ids = [e.id for e in positives] + [e.id for e in negatives]
            if returned_ids and not read_only:
                placeholders = ",".join("?" for _ in returned_ids)
                conn.execute(
                    f"UPDATE memories SET hits = hits + 1 WHERE id IN ({placeholders})",
                    returned_ids,
                )

        sections: list[str] = []
        if pos_pairs:
            sections.append("[M+ Positive Reference Patterns]")
            for idx, (rel, pos) in enumerate(pos_pairs, start=1):
                sections.append(f"{idx}. {pos.rule_or_pattern}")
                if pos.code_snippet and rel >= snippet_min_relevance:
                    sections.append(f"```python\n{pos.code_snippet}\n```")

        if neg_pairs:
            sections.append("[M- Known Pitfalls to Avoid]")
            for idx, (_, neg) in enumerate(neg_pairs, start=1):
                sections.append(f"{idx}. [{neg.error_type}] {neg.rule_or_pattern}")

        return RetrievedMemories(
            positives=positives,
            negatives=negatives,
            formatted_context="\n".join(sections),
        )

    def list_entries(
        self,
        channel: Literal["positive", "negative"] | None = None,
        limit: int = 20,
    ) -> list[MemoryEntry]:
        """List stored memories ordered by most hits then recency."""
        with self._connect() as conn:
            if channel is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM memories
                    WHERE channel = ?
                    ORDER BY hits DESC, id DESC
                    LIMIT ?
                    """,
                    (channel, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM memories
                    ORDER BY hits DESC, id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [self._row_to_entry(r) for r in rows]

    def stats(self) -> dict[str, Any]:
        """Return summary statistics for M+ and M- channels."""
        with self._connect() as conn:
            pos_count = int(
                conn.execute("SELECT COUNT(*) FROM memories WHERE channel='positive'").fetchone()[0]
            )
            neg_count = int(
                conn.execute("SELECT COUNT(*) FROM memories WHERE channel='negative'").fetchone()[0]
            )
            total_hits = int(
                conn.execute("SELECT COALESCE(SUM(hits), 0) FROM memories").fetchone()[0]
            )
        return {
            "db_path": str(self.db_path),
            "positive_count": pos_count,
            "negative_count": neg_count,
            "total_count": pos_count + neg_count,
            "total_hits": total_hits,
            "faiss_indexed_count": self._vector_index.count(),
        }

    def prune_stale(self, max_per_channel: int = 200) -> int:
        """Keep at most `max_per_channel` entries per channel, preferring higher utility and score."""
        removed = 0
        with self._connect() as conn:
            for channel in ("positive", "negative"):
                rows = conn.execute(
                    """
                    SELECT id FROM memories
                    WHERE channel = ?
                    ORDER BY (CAST(used_success + 1 AS REAL) / (used_success + used_fail + 2)) DESC,
                             score DESC,
                             id DESC
                    """,
                    (channel,),
                ).fetchall()
                to_delete = [int(r["id"]) for r in rows[max_per_channel:]]
                if to_delete:
                    placeholders = ",".join("?" for _ in to_delete)
                    conn.execute(
                        f"DELETE FROM memories WHERE id IN ({placeholders})",
                        to_delete,
                    )
                    removed += len(to_delete)
        if removed:
            self._load_or_rebuild_index()
        return removed

    def clear(self) -> None:
        """Delete all entries from the episodic memory bank."""
        with self._connect() as conn:
            conn.execute("DELETE FROM memories")
        self._vector_index.clear()


__all__ = [
    "DualChannelMemoryBank",
    "Embedder",
    "FaissVectorIndex",
    "LiteLLMEmbedder",
    "MemoryEntry",
    "RetrievedMemories",
    "VectorIndex",
    "_compact_snippet",
    "distill_lessons_with_llm",
    "extract_lessons_from_trace",
]
