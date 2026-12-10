"""Free Edge TTS voiceover planning, duration probing, and audio-video muxing."""

from manim_harness.audio.tts import (
    NarrationBeat,
    NarrationPlan,
    build_narration_plan,
    build_vtt_cues,
    compute_beat_timing,
    format_narration_timing_prompt,
    format_vtt_timestamp,
    generate_narration_beats,
    mux_audio_video,
    probe_media_duration,
    render_webvtt,
    resolve_tts_voice,
    stitch_narration_audio,
    synthesize_edge_tts,
)

__all__ = [
    "NarrationBeat",
    "NarrationPlan",
    "build_narration_plan",
    "build_vtt_cues",
    "compute_beat_timing",
    "format_narration_timing_prompt",
    "format_vtt_timestamp",
    "generate_narration_beats",
    "mux_audio_video",
    "probe_media_duration",
    "render_webvtt",
    "resolve_tts_voice",
    "stitch_narration_audio",
    "synthesize_edge_tts",
]
