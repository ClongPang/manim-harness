"""Vector index protocol and FAISS implementation for episodic memory."""

from __future__ import annotations

import json
import math
import os
import threading
from pathlib import Path
from typing import Any, Protocol

import numpy as np

try:
    import faiss
except ImportError:  # pragma: no cover
    faiss = None  # type: ignore[assignment]


class VectorIndex(Protocol):
    """Strategy interface for dense vector similarity indexing."""

    def count(self) -> int:
        """Return number of indexed vectors."""
        ...

    def load_or_rebuild(self, rows: list[tuple[int, str]]) -> None:
        """Load persisted index if synchronized with rows, else rebuild from JSON vectors."""
        ...

    def add(self, row_id: int, vec: list[float]) -> None:
        """Insert a single vector associated with row_id."""
        ...

    def search(self, vec: list[float], top_k: int) -> dict[int, float]:
        """Return mapping of row_id -> similarity score for the top_k nearest vectors."""
        ...

    def clear(self) -> None:
        """Remove all indexed vectors and persisted index state."""
        ...


class FaissVectorIndex:
    """Thread-safe FAISS IndexFlatIP + IndexIDMap2 backend with atomic disk persistence."""

    def __init__(self, index_path: Path) -> None:
        self.index_path = index_path
        self._lock = threading.RLock()
        self._index: Any = None
        self._dim: int | None = None

    @staticmethod
    def normalize_vec(vec: list[float]) -> np.ndarray | None:
        """L2-normalize a float vector into float32 ndarray, or None if invalid."""
        if not vec:
            return None
        arr = np.asarray(vec, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if norm <= 0.0 or not math.isfinite(norm):
            return None
        return arr / norm

    def _write_atomic(self, index: Any) -> None:
        tmp_path = self.index_path.with_suffix(".faiss.tmp")
        faiss.write_index(index, str(tmp_path))
        os.replace(tmp_path, self.index_path)

    def count(self) -> int:
        with self._lock:
            return int(self._index.ntotal) if self._index is not None else 0

    def load_or_rebuild(self, rows: list[tuple[int, str]]) -> None:
        with self._lock:
            if faiss is None:
                self._index = None
                self._dim = None
                return
            if not rows:
                self._index = None
                self._dim = None
                self.index_path.unlink(missing_ok=True)
                return

            if self.index_path.is_file():
                try:
                    loaded = faiss.read_index(str(self.index_path))
                    if int(loaded.ntotal) == len(rows):
                        self._index = loaded
                        self._dim = int(loaded.d)
                        return
                except Exception:  # noqa: BLE001, S110
                    pass

            vecs: list[np.ndarray] = []
            ids: list[int] = []
            dim: int | None = None
            for row_id, emb_json in rows:
                try:
                    raw = json.loads(emb_json)
                    arr = self.normalize_vec(raw) if isinstance(raw, list) else None
                except json.JSONDecodeError:
                    arr = None
                if arr is None:
                    continue
                if dim is None:
                    dim = int(arr.shape[0])
                elif int(arr.shape[0]) != dim:
                    continue
                vecs.append(arr)
                ids.append(int(row_id))

            if not vecs or dim is None:
                self._index = None
                self._dim = None
                self.index_path.unlink(missing_ok=True)
                return

            index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
            matrix = np.vstack(vecs).astype(np.float32)
            index.add_with_ids(matrix, np.asarray(ids, dtype=np.int64))
            self._write_atomic(index)
            self._index = index
            self._dim = dim

    def add(self, row_id: int, vec: list[float]) -> None:
        if faiss is None:
            return
        arr = self.normalize_vec(vec)
        if arr is None:
            return
        dim = int(arr.shape[0])
        with self._lock:
            if self._index is None:
                self._index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
                self._dim = dim
            if self._dim != dim:
                return
            self._index.add_with_ids(
                arr.reshape(1, dim),
                np.asarray([row_id], dtype=np.int64),
            )
            self._write_atomic(self._index)

    def search(self, vec: list[float], top_k: int) -> dict[int, float]:
        arr = self.normalize_vec(vec)
        if arr is None or top_k <= 0:
            return {}
        results: dict[int, float] = {}
        with self._lock:
            if (
                self._index is not None
                and int(self._index.ntotal) > 0
                and int(arr.shape[0]) == self._dim
            ):
                k = min(int(self._index.ntotal), max(20, top_k * 6))
                scores_mat, ids_mat = self._index.search(arr.reshape(1, self._dim), k)
                for raw_score, raw_id in zip(scores_mat[0], ids_mat[0]):
                    if int(raw_id) >= 0:
                        results[int(raw_id)] = float(raw_score)
        return results

    def clear(self) -> None:
        with self._lock:
            self._index = None
            self._dim = None
            self.index_path.unlink(missing_ok=True)
