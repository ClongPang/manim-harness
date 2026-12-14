"""Beat-timeline narration synchronization: runtime padding, manifest analysis, and FFmpeg muxing."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from manim_harness.audio.tts import (
    NarrationPlan,
    _run_docker_media_cmd,
    format_vtt_timestamp,
)
from manim_harness.verify.layout_probe import build_probe_wrapper_source


class NarrationSyncConfig(BaseModel):
    """Configuration governing beat-timeline audio/video/subtitle synchronization."""

    sync_mode: Literal["beat_timeline", "total_duration_fallback"] = "beat_timeline"
    enable_bookmarks: bool = False
    cache_dir: str = "data/tts_cache"
    lead_in_sec: float = 0.10
    tail_pad_sec: float = 0.35
    overflow_policy: Literal["extend_silence", "warn", "retry"] = "extend_silence"
    max_overflow_sec: float = 4.0
    max_overflow_ratio: float = 1.8
    sample_rate: int = 44100
    audio_channels: int = 2


class BeatTimelineEntry(BaseModel):
    """Measured video & aligned audio timestamps for a single narration beat."""

    beat_id: int
    video_start_sec: float
    video_end_sec: float
    audio_start_sec: float
    audio_end_sec: float
    audio_duration_sec: float
    wait_padded_sec: float = 0.0
    overflow_sec: float = 0.0
    missing_bookmarks: list[str] = Field(default_factory=list)


class TimelineManifest(BaseModel):
    """Complete timeline manifest emitted by the sandbox narration hook."""

    sync_mode: str = "beat_timeline"
    total_video_sec: float = 0.0
    entries: list[BeatTimelineEntry] = Field(default_factory=list)
    overflow_warnings: list[str] = Field(default_factory=list)


def build_narration_beats_payload(
    plan: NarrationPlan,
    config: NarrationSyncConfig | None = None,
) -> dict[str, Any]:
    """Serialize per-beat audio durations and padding config for `/work/narration_beats.json`."""
    cfg = config or NarrationSyncConfig()
    return {
        "lead_in_sec": cfg.lead_in_sec,
        "tail_pad_sec": cfg.tail_pad_sec,
        "beats": {
            str(b.index): {
                "audio_duration_sec": float(b.audio_duration_sec),
                "bookmarks": b.bookmarks,
            }
            for b in plan.beats
        },
    }


def build_narration_hook_source() -> str:
    """Return self-contained Python source attaching `Scene.narration_beat` and manifest flush."""
    return '''
import atexit as _nar_atexit
import contextlib as _nar_contextlib
import json as _nar_json
from pathlib import Path as _NarPath

_NAR_BEATS_PATH = _NarPath("/work/narration_beats.json")
_NAR_MANIFEST_PATH = _NarPath("/work/timeline_manifest.json")
_NAR_LATEST_ENTRIES: list[dict] = []
_NAR_TOTAL_VIDEO_SEC: float = 0.0
_NAR_META_CACHE: dict | None = None


def _nar_load_meta() -> dict:
    global _NAR_META_CACHE
    if _NAR_META_CACHE is not None:
        return _NAR_META_CACHE
    if _NAR_BEATS_PATH.is_file():
        try:
            _NAR_META_CACHE = _nar_json.loads(_NAR_BEATS_PATH.read_text(encoding="utf-8"))
            return _NAR_META_CACHE
        except Exception:
            pass
    _NAR_META_CACHE = {"lead_in_sec": 0.10, "tail_pad_sec": 0.35, "beats": {}}
    return _NAR_META_CACHE


def _nar_flush_manifest() -> None:
    if not _NAR_LATEST_ENTRIES:
        return
    try:
        payload = {
            "sync_mode": "beat_timeline",
            "total_video_sec": round(_NAR_TOTAL_VIDEO_SEC, 3),
            "entries": list(_NAR_LATEST_ENTRIES),
        }
        _NAR_MANIFEST_PATH.write_text(_nar_json.dumps(payload, indent=2), encoding="utf-8")
    except Exception:
        pass


class _NarBeatTracker:
    """Read the scene clock relative to the start of one narration beat."""

    def __init__(self, beat_id, renderer, t_start, audio_duration_sec, lead_in_sec,
                 bookmarks=None, fallback_duration_sec=3.0):
        self.beat_id = int(beat_id)
        self._renderer = renderer
        self._t_start = t_start
        self._lead_in = lead_in_sec
        self._audio_dur = audio_duration_sec if audio_duration_sec > 0 else fallback_duration_sec
        self._bookmarks = bookmarks or {}
        self.missing_bookmarks = []

    @property
    def duration(self) -> float:
        return round(self._audio_dur, 3)

    @property
    def elapsed(self) -> float:
        now = float(getattr(self._renderer, "time", self._t_start))
        return max(0.0, now - self._t_start)

    def get_remaining_duration(self, min_sec: float = 0.1) -> float:
        return round(max(0.1, min_sec, self._lead_in + self._audio_dur - self.elapsed), 3)

    def time_until_bookmark(self, mark: str, min_sec: float = 0.1, fallback_sec: float = 0.5) -> float:
        if mark in self._bookmarks:
            remaining = self._lead_in + self._bookmarks[mark] - self.elapsed
        else:
            if mark not in self.missing_bookmarks:
                self.missing_bookmarks.append(mark)
            remaining = min(fallback_sec, self.get_remaining_duration())
        return round(max(0.1, min_sec, remaining), 3)


@_nar_contextlib.contextmanager
def _narration_beat(self, beat_id: int):
    global _NAR_TOTAL_VIDEO_SEC
    meta = _nar_load_meta()
    lead_in = float(meta.get("lead_in_sec", 0.10))
    tail_pad = float(meta.get("tail_pad_sec", 0.35))
    beat_info = (meta.get("beats") or {}).get(str(int(beat_id)), {})
    audio_dur = float(beat_info.get("audio_duration_sec", 0.0))

    renderer = getattr(self, "renderer", None)
    t_start = float(getattr(renderer, "time", 0.0))
    tracker = _NarBeatTracker(beat_id, renderer, t_start, audio_dur, lead_in, beat_info.get("bookmarks"))
    yield tracker
    elapsed = tracker.elapsed
    required = (lead_in + audio_dur + tail_pad) if audio_dur > 0.0 else 0.0

    wait_padded = 0.0
    if required > 0.0 and (required - elapsed) >= 0.05:
        wait_padded = round(required - elapsed, 3)
        self.wait(wait_padded)

    t_end = float(getattr(renderer, "time", t_start + max(elapsed, required)))
    if t_end <= t_start and (elapsed > 0.0 or wait_padded > 0.0):
        t_end = t_start + elapsed + wait_padded

    overflow = round(max(0.0, elapsed - required), 3) if required > 0.0 else 0.0
    entry = {
        "beat_id": int(beat_id),
        "video_start_sec": round(t_start, 3),
        "video_end_sec": round(t_end, 3),
        "audio_start_sec": round(t_start + lead_in, 3),
        "audio_end_sec": round(t_start + lead_in + audio_dur, 3),
        "audio_duration_sec": round(audio_dur, 3),
        "wait_padded_sec": wait_padded,
        "overflow_sec": overflow,
        "missing_bookmarks": tracker.missing_bookmarks,
    }
    entries = getattr(self, "_nar_timeline_entries", None)
    if entries is None:
        entries = []
        setattr(self, "_nar_timeline_entries", entries)
    entries.append(entry)
    _NAR_LATEST_ENTRIES.clear()
    _NAR_LATEST_ENTRIES.extend(entries)
    _NAR_TOTAL_VIDEO_SEC = max(_NAR_TOTAL_VIDEO_SEC, t_end)


_nar_orig_tear_down = manim.Scene.tear_down


def _nar_wrapped_tear_down(self, *args, **kwargs):
    global _NAR_TOTAL_VIDEO_SEC
    # A legacy scene may include an outro after the last narrated block.
    renderer = getattr(self, "renderer", None)
    _NAR_TOTAL_VIDEO_SEC = max(_NAR_TOTAL_VIDEO_SEC, float(getattr(renderer, "time", 0.0)))
    _nar_flush_manifest()
    return _nar_orig_tear_down(self, *args, **kwargs)


manim.Scene.narration_beat = _narration_beat
manim.Scene.tear_down = _nar_wrapped_tear_down
_nar_atexit.register(_nar_flush_manifest)
'''


def build_combined_wrapper_source(
    scene_name: str,
    *,
    enable_layout_probe: bool,
    enable_narration_timeline: bool,
) -> str:
    """Compose layout probe and/or narration timeline hooks around `scene_name`."""
    if not enable_narration_timeline:
        return build_probe_wrapper_source(scene_name)

    hook_src = build_narration_hook_source()
    if enable_layout_probe:
        probe_src = build_probe_wrapper_source(scene_name)
        marker = f"from scene import {scene_name} as _OrigScene"
        if marker in probe_src:
            return probe_src.replace(marker, f"{hook_src}\n{marker}", 1)
        return f"{probe_src}\n{hook_src}\n"

    return (
        f'"""Auto-generated narration timeline wrapper for scene `{scene_name}`."""\n\n'
        "from __future__ import annotations\n\n"
        "import manim\n"
        f"{hook_src}\n"
        f"from scene import {scene_name} as _OrigScene  # noqa: E402\n\n\n"
        f"class {scene_name}(_OrigScene):\n"
        '    """Subclassed in wrapper module so Manim\'s module_ops discovers it."""\n'
    )


def is_complete_timeline_manifest(
    raw: dict[str, Any] | None,
    plan: NarrationPlan,
) -> bool:
    """Return True iff `raw` contains entries covering every beat in `plan`."""
    if not isinstance(raw, dict) or not plan.beats:
        return False
    expected = {b.index for b in plan.beats}
    recorded: set[int] = set()
    for item in raw.get("entries", []):
        if isinstance(item, dict) and "beat_id" in item:
            try:
                recorded.add(int(item["beat_id"]))
            except (TypeError, ValueError):
                continue
    return expected.issubset(recorded)


def parse_deduplicated_entries(raw: dict[str, Any]) -> list[BeatTimelineEntry]:
    """Parse raw manifest entries, deduplicating repeated beat_id values."""
    seen_ids: set[int] = set()
    entries: list[BeatTimelineEntry] = []
    for item in raw.get("entries", []):
        entry = BeatTimelineEntry.model_validate(item)
        if entry.beat_id in seen_ids:
            continue
        seen_ids.add(entry.beat_id)
        entries.append(entry)
    return entries


def detect_timeline_overflows(
    entries: list[BeatTimelineEntry],
    config: NarrationSyncConfig | None = None,
) -> list[str]:
    """Return human-readable overflow warnings for entries exceeding configured thresholds."""
    cfg = config or NarrationSyncConfig()
    warnings: list[str] = []
    for entry in entries:
        seg_dur = max(0.0, entry.video_end_sec - entry.video_start_sec)
        ratio = (seg_dur / entry.audio_duration_sec) if entry.audio_duration_sec > 0 else 1.0
        if entry.overflow_sec > cfg.max_overflow_sec or (
            entry.audio_duration_sec > 0 and ratio > cfg.max_overflow_ratio
        ):
            warnings.append(
                f"Beat {entry.beat_id}: video segment {seg_dur:.2f}s exceeds audio "
                f"{entry.audio_duration_sec:.2f}s (overflow={entry.overflow_sec:.2f}s, ratio={ratio:.2f}x)."
            )
    return warnings


def analyze_timeline_manifest(
    raw: dict[str, Any],
    plan: NarrationPlan,
    config: NarrationSyncConfig | None = None,
) -> TimelineManifest:
    """Parse raw manifest JSON, deduplicating beats and flagging overflow warnings."""
    entries = parse_deduplicated_entries(raw)
    warnings = detect_timeline_overflows(entries, config=config)
    return TimelineManifest(
        sync_mode=str(raw.get("sync_mode", "beat_timeline")),
        total_video_sec=float(raw.get("total_video_sec", 0.0)),
        entries=entries,
        overflow_warnings=warnings,
    )


def build_timeline_vtt_cues(
    plan: NarrationPlan,
    manifest: TimelineManifest,
    *,
    offset_sec: float = 0.0,
    start_cue_index: int = 1,
) -> tuple[list[str], int, float]:
    """Build WebVTT cue blocks from measured timeline entries; return (cues, next_idx, end_cursor)."""
    beats_by_id = {b.index: b for b in plan.beats}
    cues: list[str] = []
    cue_idx = start_cue_index
    end_cursor = max(0.0, float(offset_sec))
    for entry in sorted(manifest.entries, key=lambda e: (e.audio_start_sec, e.beat_id)):
        beat = beats_by_id.get(entry.beat_id)
        if beat is None or not beat.text.strip():
            continue
        start = max(0.0, offset_sec + entry.audio_start_sec)
        end = max(start + 0.2, offset_sec + entry.audio_end_sec)
        cues.append(
            f"{cue_idx}\n{format_vtt_timestamp(start)} --> {format_vtt_timestamp(end)}\n"
            f"{beat.text.strip()}\n"
        )
        cue_idx += 1
        end_cursor = max(end_cursor, offset_sec + entry.video_end_sec)
    return cues, cue_idx, end_cursor


def render_webvtt_from_timeline(
    plan: NarrationPlan,
    manifest: TimelineManifest,
    offset_sec: float = 0.0,
) -> str:
    """Render WebVTT subtitles using the real measured beat audio timestamps."""
    cues, _, _ = build_timeline_vtt_cues(plan, manifest, offset_sec=offset_sec, start_cue_index=1)
    if not cues:
        return "WEBVTT\n\n"
    return "WEBVTT\n\n" + "\n".join(cues)


def build_timeline_ffmpeg_filter(
    plan: NarrationPlan,
    manifest: TimelineManifest,
    config: NarrationSyncConfig | None = None,
) -> tuple[list[Path], str]:
    """Build ordered beat MP3 paths and an FFmpeg `adelay` + `amix` filter_complex string."""
    cfg = config or NarrationSyncConfig()
    beats_by_id = {b.index: b for b in plan.beats}
    layout = "mono" if cfg.audio_channels == 1 else "stereo"

    inputs: list[Path] = []
    filter_parts: list[str] = []
    mix_labels: list[str] = []
    for entry in sorted(manifest.entries, key=lambda e: (e.audio_start_sec, e.beat_id)):
        beat = beats_by_id.get(entry.beat_id)
        if beat is None or not beat.audio_path:
            continue
        idx = len(inputs)
        inputs.append(Path(beat.audio_path))
        delay_ms = max(0, round(entry.audio_start_sec * 1000))
        delay_spec = str(delay_ms) if cfg.audio_channels == 1 else "|".join([str(delay_ms)] * cfg.audio_channels)
        filter_parts.append(
            f"[{idx}:a]aformat=sample_rates={cfg.sample_rate}:channel_layouts={layout},"
            f"adelay={delay_spec}[a{idx}]"
        )
        mix_labels.append(f"[a{idx}]")

    if not inputs:
        return [], ""

    if len(inputs) == 1:
        filter_complex = (
            filter_parts[0].removesuffix("[a0]") + "[outa]"
        )
    else:
        filter_complex = (
            ";".join(filter_parts)
            + ";"
            + "".join(mix_labels)
            + f"amix=inputs={len(inputs)}:duration=longest:normalize=0[outa]"
        )
    return inputs, filter_complex


def stitch_audio_from_timeline(
    plan: NarrationPlan,
    manifest: TimelineManifest,
    output_mp3: Path,
    config: NarrationSyncConfig | None = None,
    sandbox_image: str = "manim-harness-sandbox:latest",
) -> Path | None:
    """Assemble a timeline-aligned narration MP3 by placing each beat at its measured `audio_start_sec`."""
    inputs, filter_complex = build_timeline_ffmpeg_filter(plan, manifest, config=config)
    existing = [p.resolve() for p in inputs if p.exists() and p.is_file()]
    if len(existing) != len(inputs) or not existing or not filter_complex:
        return None

    output_mp3 = output_mp3.resolve()
    output_mp3.parent.mkdir(parents=True, exist_ok=True)

    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-y"]
        for p in existing:
            cmd.extend(["-i", str(p)])
        cmd.extend(
            [
                "-filter_complex",
                filter_complex,
                "-map",
                "[outa]",
                "-c:a",
                "libmp3lame",
                "-q:a",
                "4",
                str(output_mp3),
            ]
        )
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        if proc.returncode == 0 and output_mp3.exists() and output_mp3.stat().st_size > 0:
            return output_mp3

    try:
        common_root = Path(os.path.commonpath([str(p) for p in [*existing, output_mp3]]))
        cmd_args = ["ffmpeg", "-y"]
        for p in existing:
            cmd_args.extend(["-i", f"/work/{p.relative_to(common_root).as_posix()}"])
        cmd_args.extend(
            [
                "-filter_complex",
                filter_complex,
                "-map",
                "[outa]",
                "-c:a",
                "libmp3lame",
                "-q:a",
                "4",
                f"/work/{output_mp3.relative_to(common_root).as_posix()}",
            ]
        )
        proc = _run_docker_media_cmd(common_root, cmd_args, sandbox_image=sandbox_image, timeout=60)
        if proc.returncode == 0 and output_mp3.exists() and output_mp3.stat().st_size > 0:
            return output_mp3
    except Exception:  # noqa: BLE001, S110
        pass

    return None
