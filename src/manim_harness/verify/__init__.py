"""Verification utilities: deterministic geometry layout probe and VLM visual review."""

from manim_harness.verify.layout_probe import (
    LayoutProbeResult,
    LayoutViolation,
    analyze_frame_snapshots,
    build_probe_wrapper_source,
    check_out_of_bounds,
    compute_overlap_ratio,
)
from manim_harness.verify.vlm_reviewer import (
    LiteLLMVLMClient,
    VLMClient,
    VLMReviewResult,
    VLMVisualReviewer,
    build_multimodal_messages,
    extract_keyframes,
    parse_vlm_json,
)

__all__ = [
    "LayoutProbeResult",
    "LayoutViolation",
    "LiteLLMVLMClient",
    "VLMClient",
    "VLMReviewResult",
    "VLMVisualReviewer",
    "analyze_frame_snapshots",
    "build_multimodal_messages",
    "build_probe_wrapper_source",
    "check_out_of_bounds",
    "compute_overlap_ratio",
    "extract_keyframes",
    "parse_vlm_json",
]
