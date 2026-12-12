"""Dual-channel episodic memory bank (M+ / M-) backed by SQLite FTS5 and VectorIndex."""

from manim_harness.memory.episodic_memory import (
    DualChannelMemoryBank,
    FaissVectorIndex,
    LiteLLMEmbedder,
    MemoryEntry,
    RetrievedMemories,
    VectorIndex,
    distill_lessons_with_llm,
    extract_lessons_from_trace,
)

__all__ = [
    "DualChannelMemoryBank",
    "FaissVectorIndex",
    "LiteLLMEmbedder",
    "MemoryEntry",
    "RetrievedMemories",
    "VectorIndex",
    "distill_lessons_with_llm",
    "extract_lessons_from_trace",
]
