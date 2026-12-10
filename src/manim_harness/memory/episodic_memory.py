"""Dual-channel episodic memory bank (M+ positive patterns / M- failure lessons)."""

from __future__ import annotations

import ast
import math
import re
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}")
_CJK_SEQ_RE = re.compile(r"[\u4e00-\u9fff]+")

_CJK_STOPWORDS = frozenset(
    {
        "的", "了", "和", "与", "在", "用", "将", "把", "是", "对", "中", "上", "下",
        "动画", "演示", "讲解", "展示", "一个", "过程", "实现", "绘制", "可视化",
    }
)

_STOPWORDS = frozenset(
    {
        "an",
        "and",
        "animate",
        "animation",
        "are",
        "as",
        "at",
        "be",
        "by",
        "create",
        "demonstrate",
        "draw",
        "for",
        "from",
        "illustrate",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "plot",
        "render",
        "scene",
        "show",
        "step",
        "that",
        "the",
        "this",
        "to",
        "using",
        "visualize",
        "with",
    }
)

_BOILERPLATE_PREFIXES = (
    "vlm visual review rejected",
    "deterministic geometry layout probe detected",
    "ast static precheck found",
)

_EXCEPTION_LINE_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception|Warning)|SyntaxError|IndentationError)\s*:"
)
_NOISE_PATH_MARKERS = ("partial_movie_files", "_probe_wrapper", "_wrapper", ".mp4")


class MemoryEntry(BaseModel):
    """Single episodic memory item stored in M+ or M-."""

    id: int
    channel: Literal["positive", "negative"]
    topic: str
    error_type: str = ""
    rule_or_pattern: str
    code_snippet: str = ""
    score: int = 8
    hits: int = 0
    created_at: str


class RetrievedMemories(BaseModel):
    """Top-K retrieved positive references and negative pitfalls."""

    positives: list[MemoryEntry] = Field(default_factory=list)
    negatives: list[MemoryEntry] = Field(default_factory=list)
    formatted_context: str = ""


def _extract_terms(text: str) -> list[str]:
    terms: list[str] = [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]
    for run in _CJK_SEQ_RE.findall(text):
        if len(run) == 1:
            if run not in _CJK_STOPWORDS:
                terms.append(run)
            continue
        for idx in range(len(run) - 1):
            gram = run[idx : idx + 2]
            if gram not in _CJK_STOPWORDS:
                terms.append(gram)
    return terms


def _tokenize_with_bigrams(text: str) -> Counter[str]:
    terms = _extract_terms(text)
    counts: Counter[str] = Counter(terms)
    ascii_tokens = [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]
    for idx in range(len(ascii_tokens) - 1):
        counts[f"{ascii_tokens[idx]}_{ascii_tokens[idx + 1]}"] += 1
    return counts


def _cosine_similarity(vec_a: Counter[str], vec_b: Counter[str]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    common = set(vec_a.keys()) & set(vec_b.keys())
    if not common:
        return 0.0
    dot = sum(vec_a[k] * vec_b[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _safe_fts_query(query: str) -> str:
    tokens = []
    seen: set[str] = set()
    for tok in _extract_terms(query):
        if tok not in seen:
            seen.add(tok)
            tokens.append(f'"{tok}"')
        if len(tokens) >= 16:
            break
    return " OR ".join(tokens)


def _summarize_manim_apis(code: str) -> list[str]:
    """Extract distinctive Manim classes/calls from Python source via AST."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id
            if name and name[0].isupper() and name not in seen:
                seen.add(name)
                found.append(name)
    return found[:8]


_LAYOUT_PRIORITY_MARKERS = (
    ".next_to",
    ".to_edge",
    ".to_corner",
    ".arrange",
    ".shift",
    ".move_to",
    ".align_to",
    "Axes",
    "NumberPlane",
    "ThreeDAxes",
    "VGroup",
    "ValueTracker",
    "always_redraw",
    "MathTex",
    "Transform",
    "set_camera_orientation",
    "add_fixed_in_frame_mobjects",
)


def _compact_snippet(code: str, max_lines: int = 14, max_chars: int = 520) -> str:
    all_lines = code.splitlines()
    body_lines: list[str] = []
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "construct" and node.body:
                start = node.body[0].lineno - 1
                end = getattr(node, "end_lineno", len(all_lines))
                body_lines = [ln.strip() for ln in all_lines[start:end] if ln.strip()]
                break
    except SyntaxError:
        pass

    if not body_lines:
        body_lines = [
            ln.strip()
            for ln in all_lines
            if ln.strip()
            and not ln.lstrip().startswith(("from manim", "import ", "class ", "def construct"))
        ]

    prioritized = [
        ln for ln in body_lines if any(marker in ln for marker in _LAYOUT_PRIORITY_MARKERS)
    ]
    chosen = prioritized[:max_lines] if len(prioritized) >= 4 else body_lines[:max_lines]
    joined = "\n".join(chosen)
    if len(joined) > max_chars:
        return joined[: max_chars - 3] + "..."
    return joined


def _extract_concrete_lines(err: str) -> list[str]:
    concrete: list[str] = []
    for raw_line in err.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        lower = line.lower()
        if any(lower.startswith(prefix) for prefix in _BOILERPLATE_PREFIXES):
            continue
        if line.startswith("- "):
            concrete.append(line[2:].strip())
        elif lower.startswith("fix suggestion:") or lower.startswith("fix:"):
            concrete.append(line)
        else:
            concrete.append(line)
    return concrete


def _summarize_failure_lesson(step: dict[str, Any]) -> tuple[str, str]:
    """Classify a failed step into (error_type, concise signal-only lesson)."""
    stage = str(step.get("stage", "render"))
    err = str(step.get("error_summary", "") or "").strip()
    if not err:
        return "", ""

    if stage == "precheck":
        lines = _extract_concrete_lines(err)
        if not lines:
            return "", ""
        summary = " | ".join(lines[:2])[:320]
        return "PRECHECK", summary

    if stage == "vlm_review":
        lines = _extract_concrete_lines(err)
        if not lines:
            return "", ""
        summary = " | ".join(lines[:3])[:320]
        return "VLM_VISUAL", summary

    if step.get("layout_passed") is False:
        lines = _extract_concrete_lines(err)
        if not lines:
            return "", ""
        summary = " | ".join(lines[:2])[:320]
        if "OUT_OF_BOUNDS" in err and "TEXT_OVERLAP" not in err:
            return "LAYOUT_OOB", summary
        return "LAYOUT_OVERLAP", summary

    # RENDER_ERROR: strip Manim progress/path noise and keep the real Python exception.
    clean_lines: list[str] = []
    for raw_line in err.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if any(marker in line for marker in _NOISE_PATH_MARKERS):
            continue
        if "%|" in line or line.startswith("INFO ") or line.startswith("Animation "):
            continue
        if line.startswith("[") and "] INFO" in line:
            continue
        clean_lines.append(line)

    if not clean_lines:
        return "", ""

    exc_lines = [line for line in clean_lines if _EXCEPTION_LINE_RE.search(line)]
    if exc_lines:
        chosen = exc_lines[-1][:320]
        return "RENDER_ERROR", chosen

    # If remaining lines look purely like file-system path fragments, drop them.
    last_line = clean_lines[-1]
    if "/" in last_line and " " not in last_line:
        return "", ""
    return "RENDER_ERROR", " | ".join(clean_lines[-2:])[:320]


def extract_lessons_from_trace(
    prompt: str,
    history: list[dict[str, Any]],
    final_code: str,
    final_vlm_score: Optional[int],
    status: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically extract M+ positive patterns and M- pitfalls from a completed run."""
    positives: list[dict[str, Any]] = []
    negatives: list[dict[str, Any]] = []
    topic = " ".join(prompt.strip().split())[:140]

    if status == "succeeded" and (final_vlm_score is None or final_vlm_score >= 8):
        apis = _summarize_manim_apis(final_code)
        api_desc = ", ".join(apis) if apis else "clean Scene layout"
        positives.append(
            {
                "topic": topic,
                "pattern": f"Verified layout & visual design using [{api_desc}] for: {topic}",
                "code_snippet": _compact_snippet(final_code),
                "score": final_vlm_score if final_vlm_score is not None else 8,
            }
        )

    for step in history:
        if step.get("success") is False:
            error_type, lesson = _summarize_failure_lesson(step)
            if error_type and lesson:
                negatives.append(
                    {
                        "topic": topic,
                        "error_type": error_type,
                        "lesson": lesson,
                        "code_snippet": "",
                    }
                )

    return positives, negatives


class DualChannelMemoryBank:
    """SQLite WAL + FTS5 persistent store for M+ (success) and M- (pitfall) memories."""

    def __init__(self, db_path: Path = Path("data/episodic_memory.db")) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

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

    def add_positive(
        self,
        topic: str,
        pattern: str,
        code_snippet: str = "",
        score: int = 8,
    ) -> int:
        """Insert a positive reference pattern into M+ (deduplicating exact matches)."""
        now = datetime.now(timezone.utc).isoformat()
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
            cur = conn.execute(
                """
                INSERT INTO memories (channel, topic, error_type, rule_or_pattern, code_snippet, score, hits, created_at)
                VALUES ('positive', ?, '', ?, ?, ?, 0, ?)
                """,
                (topic, pattern, code_snippet, score, now),
            )
            return int(cur.lastrowid)

    def add_negative(
        self,
        topic: str,
        error_type: str,
        lesson: str,
        code_snippet: str = "",
    ) -> int:
        """Insert a failure pitfall lesson into M- (deduplicating exact matches)."""
        now = datetime.now(timezone.utc).isoformat()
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
            cur = conn.execute(
                """
                INSERT INTO memories (channel, topic, error_type, rule_or_pattern, code_snippet, score, hits, created_at)
                VALUES ('negative', ?, ?, ?, ?, 8, 0, ?)
                """,
                (topic, error_type, lesson, code_snippet, now),
            )
            return int(cur.lastrowid)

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

        query_vec = _tokenize_with_bigrams(query)
        scored: list[tuple[float, float, MemoryEntry]] = []
        for row in rows:
            entry = self._row_to_entry(row)
            doc_text = f"{entry.topic} {entry.error_type} {entry.rule_or_pattern}"
            cos = _cosine_similarity(query_vec, _tokenize_with_bigrams(doc_text))
            bm25 = bm25_scores.get(entry.id, 0.0)
            # In tiny DBs FTS5 IDF collapses toward 0; fall back to cosine similarity when bm25 <= 0.05.
            relevance = (0.60 * bm25 + 0.40 * cos) if bm25 > 0.05 else cos
            if relevance < min_relevance:
                continue
            quality_prior = 0.7 * (min(10, max(1, entry.score)) / 10.0) + 0.3 * (
                min(10, entry.hits) / 10.0
            )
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
        channel: Optional[Literal["positive", "negative"]] = None,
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
        }

    def prune_stale(self, max_per_channel: int = 200) -> int:
        """Keep at most `max_per_channel` entries per channel, removing lowest-hit oldest ones."""
        removed = 0
        with self._connect() as conn:
            for channel in ("positive", "negative"):
                rows = conn.execute(
                    """
                    SELECT id FROM memories
                    WHERE channel = ?
                    ORDER BY hits DESC, score DESC, id DESC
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
        return removed

    def clear(self) -> None:
        """Delete all entries from the episodic memory bank."""
        with self._connect() as conn:
            conn.execute("DELETE FROM memories")
