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
from manim_harness.memory.judge import JudgeDecision, JudgeFilterResult, MemoryRelevanceJudge
from manim_harness.memory.models import CandidateMemory

__all__ = [
    "CandidateMemory",
    "DualChannelMemoryBank",
    "FaissVectorIndex",
    "JudgeDecision",
    "JudgeFilterResult",
    "LiteLLMEmbedder",
    "MemoryEntry",
    "MemoryRelevanceJudge",
    "RetrievedMemories",
    "VectorIndex",
    "distill_lessons_with_llm",
    "extract_lessons_from_trace",
]
