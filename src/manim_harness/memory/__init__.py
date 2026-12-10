"""Dual-channel episodic memory bank (M+ / M-) backed by SQLite FTS5."""

from manim_harness.memory.episodic_memory import (
    DualChannelMemoryBank,
    MemoryEntry,
    RetrievedMemories,
    extract_lessons_from_trace,
)

__all__ = [
    "DualChannelMemoryBank",
    "MemoryEntry",
    "RetrievedMemories",
    "extract_lessons_from_trace",
]
