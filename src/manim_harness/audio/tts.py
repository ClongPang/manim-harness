"""Edge TTS narration generation, audio-duration-driven Manim timing, and muxing."""

from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

from filelock import FileLock
from pydantic import BaseModel, Field, ValidationError

_BOOKMARK_RE = re.compile(r"</?bookmark\b[^>]*>", re.IGNORECASE)
_MARK_RE = re.compile(r"""\bmark\s*=\s*(['"])([\w.:-]+)\1""", re.IGNORECASE)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

_NARRATION_SCRIPT_SYSTEM_PROMPT = """You are an educational animation scriptwriter synchronizing voiceover narration with Manim animations.

Break the animation prompt into 2 to {max_beats} concise spoken narration beats that match the language of the prompt (use natural spoken Chinese if the prompt is Chinese, otherwise clear concise English).
Each beat corresponds to one visual action in Manim (e.g., creating axes, transforming shapes, highlighting a formula). Keep each spoken sentence brief (roughly 8 to 22 words or 12 to 35 Chinese characters) so the total animation stays concise.

Return ONLY a valid JSON array:
[
  {{
    "text": "exact spoken sentence for TTS",
    "visual_cue": "concise Manim visual step to animate during this sentence"
  }}
]
"""


class _LLMCompleteClient(Protocol):
    def complete(self, messages: list[dict[str, str]], model: str) -> tuple[str, int, int]:
        ...


class WordTiming(BaseModel):
    """Spoken word relative to the audio start and the cleaned text."""

    text: str
    start_sec: float
    duration_sec: float
    char_start: int | None = None
    char_end: int | None = None


class _AudioTiming(BaseModel):
    audio_duration_sec: float = Field(gt=0, allow_inf_nan=False)
    word_timings: list[WordTiming] = Field(default_factory=list)
    audio_sha256: str = ""


class NarrationBeat(BaseModel):
    """Single spoken sentence and its derived Manim animation timing budget."""

    index: int
    text: str
    visual_cue: str
    audio_path: str
    audio_duration_sec: float
    target_run_time: float
    target_wait_time: float
    total_sec: float
    raw_text: str = ""
    bookmarks: dict[str, float] = Field(default_factory=dict)
    word_timings: list[WordTiming] = Field(default_factory=list)


class NarrationPlan(BaseModel):
    """Complete voiceover plan, stitched MP3 path, and timing breakdown."""

    voice: str
    beats: list[NarrationBeat] = Field(default_factory=list)
    audio_path: str | None = None
    total_duration_sec: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


def resolve_tts_voice(prompt: str, voice: str | None = None) -> str:
    """Resolve Edge TTS voice identifier, auto-detecting Chinese vs English from prompt."""
    cleaned = (voice or "").strip()
    if cleaned and cleaned.lower() != "auto":
        return cleaned
    if _CJK_RE.search(prompt):
        return "zh-CN-XiaoxiaoNeural"
    return "en-US-AriaNeural"


def compute_beat_timing(
    audio_duration_sec: float,
    pause_sec: float = 0.4,
) -> tuple[float, float, float]:
    """Compute (target_run_time, target_wait_time, total_sec) from spoken audio duration."""
    dur = max(0.8, float(audio_duration_sec))
    run_time = round(max(0.6, min(dur * 0.75, dur - 0.35)), 2)
    wait_time = round(max(0.3, dur - run_time + pause_sec), 2)
    total_sec = round(run_time + wait_time, 2)
    return run_time, wait_time, total_sec


def format_narration_timing_prompt(
    plan: NarrationPlan,
    *,
    use_beat_context: bool = True,
) -> str:
    """Format beat-timeline context manager instructions or fallback timing hints."""
    lines = [
        "## Audio Narration Timing Constraints (MUST FOLLOW)",
        f"A synchronized {plan.total_duration_sec:.2f}s voiceover track ({plan.voice}) will be muxed onto your rendered video.",
    ]
    if use_beat_context:
        lines.extend(
            [
                "Use each beat once, in order. The sandbox supplies the tracker and auto-pads.",
                "Keep ALL plays and waits inside beat blocks. Omit any extra closing pause.",
                "For one play use run_time=tracker.duration. Multiple plays share ONE budget.",
                "Allocate fractions to earlier plays. Always call tracker.get_remaining_duration()",
                "at the final play. Avoid manual time subtraction.",
                "For loops, group each iteration into one play. Recompute its run_time each turn",
                "as tracker.get_remaining_duration() / (n - i) for i in range(n).",
                "Example for two plays (adapt the objects to the visual cue):",
                "with self.narration_beat(1) as tracker:",
                "    self.play(Create(axes), run_time=tracker.duration * 0.3)",
                "    self.play(Create(curve), run_time=tracker.get_remaining_duration())",
            ]
        )
        if any(b.bookmarks for b in plan.beats):
            lines.append(
                "Use the listed bookmarks in their own beat. To start a highlight on a word, "
                "finish the preceding play at that mark, then play the highlight."
            )
    else:
        lines.append(
            "Synchronize every animation step with the spoken beats below using explicit `run_time=...` and `self.wait(...)` calls:"
        )
    lines.append("")
    for b in plan.beats:
        if use_beat_context:
            lines.append(
                f"- Beat {b.index} (`with self.narration_beat({b.index}) as tracker:`, "
                f'audio={b.audio_duration_sec:.2f}s): Spoken: "{b.text}" | Visual: {b.visual_cue}'
            )
            if b.bookmarks:
                names = ", ".join(f"{k} ({v:.3f}s)" for k, v in b.bookmarks.items())
                first = next(iter(b.bookmarks))
                lines.append(
                    f"  Bookmarks from audio start: {names}. "
                    f'Example: run_time=tracker.time_until_bookmark("{first}")'
                )
        else:
            lines.append(
                f"- Beat {b.index} ({b.total_sec:.2f}s total | audio={b.audio_duration_sec:.2f}s): "
                f'Spoken: "{b.text}" | Visual: {b.visual_cue} | '
                f"Use `run_time={b.target_run_time:.2f}` for the animation(s), then `self.wait({b.target_wait_time:.2f})`."
            )
    lines.extend(
        [
            "",
            f"Total scene runtime should be close to {plan.total_duration_sec:.2f}s (±1.0s) so visuals match the voiceover.",
        ]
    )
    return "\n".join(lines)


def format_vtt_timestamp(seconds: float) -> str:
    """Format non-negative seconds as a WebVTT timestamp HH:MM:SS.mmm."""
    ms_total = max(0, round(float(seconds) * 1000))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


def build_vtt_cues(
    beats: list[NarrationBeat],
    offset_sec: float = 0.0,
    start_cue_index: int = 1,
) -> tuple[list[str], int, float]:
    """Build WebVTT cue blocks starting at offset_sec; returns (cues, next_index, end_cursor)."""
    cursor = max(0.0, float(offset_sec))
    idx = start_cue_index
    cues: list[str] = []
    for beat in beats:
        start_ts = format_vtt_timestamp(cursor)
        end_ts = format_vtt_timestamp(cursor + max(0.2, float(beat.audio_duration_sec)))
        cues.append(f"{idx}\n{start_ts} --> {end_ts}\n{beat.text.strip()}\n")
        cursor += float(beat.total_sec)
        idx += 1
    return cues, idx, cursor


def render_webvtt(beats: list[NarrationBeat], offset_sec: float = 0.0) -> str:
    """Render narration beats as a synchronized WebVTT subtitle file."""
    cues, _, _ = build_vtt_cues(beats, offset_sec=offset_sec, start_cue_index=1)
    if not cues:
        return "WEBVTT\n\n"
    return "WEBVTT\n\n" + "\n".join(cues)


def _parse_beats_json(raw_text: str) -> list[dict[str, Any]] | None:
    text = raw_text.strip()
    match = _FENCED_JSON_RE.search(text)
    if match:
        text = match.group(1).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, dict)]
    except json.JSONDecodeError:
        pass

    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, list):
                return [item for item in parsed if isinstance(item, dict)]
        except json.JSONDecodeError:
            pass
    return None


def strip_and_parse_bookmarks(raw_text: str) -> tuple[str, dict[str, int]]:
    """Record offsets in the same whitespace-normalized text sent to TTS."""
    chars: list[str] = []
    offsets: dict[str, int] = {}
    cursor = 0

    def append_text(segment: str) -> None:
        for char in segment:
            if char.isspace():
                if chars and chars[-1] != " ":
                    chars.append(" ")
            else:
                chars.append(char)

    for match in _BOOKMARK_RE.finditer(raw_text):
        append_text(raw_text[cursor : match.start()])
        cursor = match.end()
        name = _MARK_RE.search(match[0])
        if not name:
            continue
        mark = name[2]
        if mark in offsets:
            logging.getLogger(__name__).warning("Ignoring duplicate bookmark %s", mark)
        else:
            offsets[mark] = len(chars)
    append_text(raw_text[cursor:])
    clean = "".join(chars).rstrip()
    return clean, {name: min(pos, len(clean)) for name, pos in offsets.items()}


def _align_words(text: str, words: list[WordTiming]) -> None:
    """Fill optional character spans for both streamed and injected word timings."""
    lower_text = text.lower()
    can_lower = len(lower_text) == len(text)
    cursor = 0
    for word in words:
        if (
            word.char_start is not None
            and word.char_end is not None
            and cursor <= word.char_start < word.char_end <= len(text)
        ):
            cursor = word.char_end
            continue
        start = text.find(word.text, cursor) if word.text else -1
        if start < 0 and word.text and can_lower:
            word_lower = word.text.lower()
            if len(word_lower) == len(word.text):
                start = lower_text.find(word_lower, cursor)
        if start < 0:
            word.char_start = word.char_end = None
            continue
        word.char_start = start
        cursor = word.char_end = start + len(word.text)


def _map_bookmarks(text: str, offsets: dict[str, int], timing: _AudioTiming) -> dict[str, float]:
    duration = timing.audio_duration_sec
    words = [w for w in timing.word_timings if w.char_end is not None and w.char_start is not None]
    result = {}
    for name, pos in offsets.items():
        seconds = duration * pos / max(1, len(text))
        for word in words:
            if word.char_end > pos:
                fraction = max(0, pos - word.char_start) / (word.char_end - word.char_start)
                seconds = word.start_sec + fraction * word.duration_sec
                break
        else:
            if words:
                seconds = words[-1].start_sec + words[-1].duration_sec
        result[name] = round(min(duration, seconds), 3)
    return result


def generate_narration_beats(
    prompt: str,
    llm_client: _LLMCompleteClient,
    model: str,
    max_beats: int = 4,
    *,
    enable_bookmarks: bool = False,
) -> tuple[list[dict[str, str]], int, int]:
    """Generate 2..max_beats spoken narration segments aligned with visual cues."""
    system_prompt = _NARRATION_SCRIPT_SYSTEM_PROMPT.format(max_beats=max_beats)
    if enable_bookmarks:
        system_prompt += (
            "Insert one or two <bookmark mark='name'/> tags in each text immediately before "
            "key spoken words for visual changes. Use unique short ASCII names per beat. "
            "Example: 现在画出<bookmark mark='tangent'/>切线。 Keep visual_cue free of tags."
        )
    raw_text, p_toks, c_toks = llm_client.complete(
        [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": f"Write synchronized narration beats for this Manim animation prompt:\n{prompt}",
            },
        ],
        model,
    )
    parsed = _parse_beats_json(raw_text)
    beats: list[dict[str, str]] = []
    for item in parsed or []:
        text = str(item.get("text", "") or "").strip()
        if not _BOOKMARK_RE.sub("", text).strip():
            continue
        cue = str(item.get("visual_cue", "") or "").strip()
        beats.append({"text": text, "visual_cue": cue or _BOOKMARK_RE.sub("", text)})
        if len(beats) == max_beats:
            break
    if not beats:
        if not _BOOKMARK_RE.sub("", prompt).strip():
            raise ValueError("Narration needs spoken text after removing bookmarks")
        beats = [{"text": prompt.strip(), "visual_cue": prompt.strip()}]
    return beats, p_toks, c_toks


def synthesize_edge_tts(
    text: str, voice: str, output_path: Path, *, return_timings: bool = False
) -> Path | tuple[Path, list[WordTiming]]:
    """Stream audio and word events together, retaining the original Path-only API."""
    import edge_tts

    output_path.parent.mkdir(parents=True, exist_ok=True)
    words: list[WordTiming] = []

    async def _save() -> None:
        communicate = edge_tts.Communicate(text=text, voice=voice, boundary="WordBoundary")
        with output_path.open("wb") as audio:
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    audio.write(chunk["data"])
                elif chunk["type"] == "WordBoundary":
                    token = chunk["text"]
                    word = WordTiming(
                        text=token,
                        start_sec=chunk["offset"] / 10_000_000,
                        duration_sec=chunk["duration"] / 10_000_000,
                    )
                    words.append(word)

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(_save())
    else:
        # Already inside a running event loop: execute asyncio.run in a worker thread.
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(asyncio.run, _save()).result()
    if not output_path.stat().st_size:
        raise ValueError("Edge TTS returned no audio")
    if return_timings:
        _align_words(text, words)
        return output_path, words
    return output_path


def _cached_synthesis(
    cache_dir: Path,
    voice: str,
    text: str,
    output: Path,
    synthesize: Callable[[str, Path], _AudioTiming],
) -> _AudioTiming:
    """Serialize concurrent synthesis of identical audio, independent of bookmark placement."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(f"{voice}\n{text}".encode()).hexdigest()
    audio = cache_dir / f"{key}.mp3"
    meta = cache_dir / f"{key}.meta.json"
    with FileLock(str(cache_dir / f"{key}.lock")):
        if audio.is_file() and audio.stat().st_size and meta.is_file():
            try:
                timing = _AudioTiming.model_validate_json(meta.read_bytes())
            except ValidationError:
                pass  # Regenerate an incomplete cache entry.
            else:
                if timing.audio_sha256 == hashlib.sha256(audio.read_bytes()).hexdigest():
                    shutil.copy2(audio, output)
                    return timing

        timing = synthesize(text, output)
        if not output.stat().st_size:
            raise ValueError("TTS produced an empty audio file")
        timing.audio_sha256 = hashlib.sha256(output.read_bytes()).hexdigest()
        tmp_audio = cache_dir / f"{key}.{uuid4().hex}.tmp"
        tmp_meta = cache_dir / f"{key}.{uuid4().hex}.tmp"
        try:
            shutil.copy2(output, tmp_audio)
            tmp_meta.write_text(timing.model_dump_json(), encoding="utf-8")
            os.replace(tmp_audio, audio)
            os.replace(tmp_meta, meta)
        finally:
            tmp_audio.unlink(missing_ok=True)
            tmp_meta.unlink(missing_ok=True)
        return timing


def _run_docker_media_cmd(
    mount_root: Path,
    args: list[str],
    sandbox_image: str,
    timeout: int = 60,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--network=none",
            "-v",
            f"{mount_root.resolve()}:/work:rw",
            sandbox_image,
            *args,
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def probe_media_duration(
    media_path: Path,
    sandbox_image: str = "manim-harness-sandbox:latest",
) -> float:
    """Measure exact duration in seconds of an audio or video file using ffprobe."""
    resolved = media_path.resolve()
    if shutil.which("ffprobe"):
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(resolved),
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            try:
                return max(0.2, float(proc.stdout.strip()))
            except ValueError:
                pass
        return 3.0

    if resolved.exists():
        proc = _run_docker_media_cmd(
            resolved.parent,
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                f"/work/{resolved.name}",
            ],
            sandbox_image=sandbox_image,
            timeout=30,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            try:
                return max(0.2, float(proc.stdout.strip()))
            except ValueError:
                pass
    return 3.0


def stitch_narration_audio(
    beat_paths: list[Path],
    output_mp3: Path,
    pause_sec: float = 0.4,
    sandbox_image: str = "manim-harness-sandbox:latest",
) -> Path | None:
    """Stitch per-beat MP3 tracks with pause_sec silence between beats into one MP3."""
    existing = [p.resolve() for p in beat_paths if p.is_file()]
    if not existing or len(existing) != len(beat_paths):
        return None

    output_mp3 = output_mp3.resolve()
    output_mp3.parent.mkdir(parents=True, exist_ok=True)
    if len(existing) == 1:
        shutil.copy2(existing[0], output_mp3)
        return output_mp3

    n = len(existing)
    pause = max(0.05, float(pause_sec))
    filter_parts = [
        f"[{i}:a]aformat=sample_rates=24000:channel_layouts=mono[a{i}]" for i in range(n)
    ]
    concat_inputs: list[str] = []
    for i in range(n):
        concat_inputs.append(f"[a{i}]")
        filter_parts.append(f"[{n}:a]atrim=duration={pause:.3f},asetpts=PTS-STARTPTS[s{i}]")
        concat_inputs.append(f"[s{i}]")
    filter_complex = ";".join(filter_parts) + ";" + "".join(concat_inputs) + f"concat=n={2 * n}:v=0:a=1[outa]"

    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-y"]
        for p in existing:
            cmd.extend(["-i", str(p)])
        cmd.extend(
            [
                "-f",
                "lavfi",
                "-t",
                f"{pause:.3f}",
                "-i",
                "anullsrc=r=24000:cl=mono",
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
                "-f",
                "lavfi",
                "-t",
                f"{pause:.3f}",
                "-i",
                "anullsrc=r=24000:cl=mono",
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
    except Exception:  # noqa: BLE001, S110 - report a failed stitch to the caller
        pass
    return None


def build_narration_plan(
    *,
    prompt: str,
    output_dir: Path,
    llm_client: _LLMCompleteClient,
    model: str,
    voice: str | None = None,
    pause_sec: float = 0.4,
    max_beats: int = 4,
    sandbox_image: str = "manim-harness-sandbox:latest",
    enable_bookmarks: bool = False,
    cache_dir: str | Path | None = None,
    defer_stitch: bool = False,
    synth_fn: Callable[[str, str, Path], Path | tuple[Path, list[WordTiming]]] | None = None,
    duration_fn: Callable[[Path], float] | None = None,
    stitch_fn: Callable[[list[Path], Path, float], Path | None] | None = None,
) -> NarrationPlan:
    """Plan narration beats, synthesize Edge TTS audio, and derive Manim timing constraints."""
    output_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = output_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    resolved_voice = resolve_tts_voice(prompt, voice=voice)
    raw_beats, p_toks, c_toks = generate_narration_beats(
        prompt=prompt,
        llm_client=llm_client,
        model=model,
        max_beats=max_beats,
        enable_bookmarks=enable_bookmarks,
    )

    prober = duration_fn or (lambda p: probe_media_duration(p, sandbox_image=sandbox_image))
    stitcher = stitch_fn or (
        lambda ps, out, p_sec: stitch_narration_audio(
            ps, out, pause_sec=p_sec, sandbox_image=sandbox_image
        )
    )

    def synthesize(text: str, output: Path) -> _AudioTiming:
        result = (
            synth_fn(text, resolved_voice, output)
            if synth_fn
            else synthesize_edge_tts(text, resolved_voice, output, return_timings=True)
        )
        timing = _AudioTiming(
            audio_duration_sec=prober(output),
            word_timings=result[1] if isinstance(result, tuple) else [],
        )
        if synth_fn:
            _align_words(text, timing.word_timings)
        return timing

    beats: list[NarrationBeat] = []
    beat_paths: list[Path] = []
    for idx, item in enumerate(raw_beats, start=1):
        beat_mp3 = audio_dir / f"beat_{idx:02d}.mp3"
        raw = item["text"]
        text, offsets = strip_and_parse_bookmarks(raw)
        if cache_dir:
            timing = _cached_synthesis(Path(cache_dir), resolved_voice, text, beat_mp3, synthesize)
        else:
            timing = synthesize(text, beat_mp3)
        dur = timing.audio_duration_sec
        run_t, wait_t, total_t = compute_beat_timing(dur, pause_sec=pause_sec)
        beats.append(
            NarrationBeat(
                index=idx,
                text=text,
                raw_text=raw if raw != text else "",
                visual_cue=strip_and_parse_bookmarks(item["visual_cue"])[0],
                bookmarks=_map_bookmarks(text, offsets, timing) if enable_bookmarks else {},
                word_timings=timing.word_timings,
                audio_path=str(beat_mp3),
                audio_duration_sec=round(dur, 3),
                target_run_time=run_t,
                target_wait_time=wait_t,
                total_sec=total_t,
            )
        )
        beat_paths.append(beat_mp3)

    stitched_mp3 = (
        None if defer_stitch else stitcher(beat_paths, output_dir / "narration.mp3", pause_sec)
    )
    total_duration = round(sum(b.total_sec for b in beats), 2)
    plan = NarrationPlan(
        voice=resolved_voice,
        beats=beats,
        audio_path=str(stitched_mp3) if stitched_mp3 is not None else None,
        total_duration_sec=total_duration,
        prompt_tokens=p_toks,
        completion_tokens=c_toks,
    )
    (output_dir / "narration.json").write_text(
        plan.model_dump_json(indent=2),
        encoding="utf-8",
    )
    if not defer_stitch:
        (output_dir / "subtitles.vtt").write_text(render_webvtt(beats), encoding="utf-8")
    return plan


def mux_audio_video(
    video_path: Path,
    audio_path: Path,
    output_path: Path,
    sandbox_image: str = "manim-harness-sandbox:latest",
) -> Path | None:
    """Mux stitched voiceover MP3 onto rendered Manim MP4 without clipping speech."""
    v_in = video_path.resolve()
    a_in = audio_path.resolve()
    if not v_in.is_file() or not a_in.is_file():
        return None

    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    v_dur = probe_media_duration(v_in, sandbox_image=sandbox_image)
    a_dur = probe_media_duration(a_in, sandbox_image=sandbox_image)

    def _build_args(v_ref: str, a_ref: str, out_ref: str) -> list[str]:
        args = ["ffmpeg", "-y", "-i", v_ref, "-i", a_ref]
        if v_dur + 0.05 < a_dur:
            pad_sec = round(a_dur - v_dur + 0.2, 2)
            args.extend(["-vf", f"tpad=stop_mode=clone:stop_duration={pad_sec}"])
            args.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
        else:
            args.extend(["-af", "apad", "-shortest", "-c:v", "copy"])
        args.extend(["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out_ref])
        return args

    if shutil.which("ffmpeg"):
        proc = subprocess.run(
            _build_args(str(v_in), str(a_in), str(output_path)),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode == 0 and output_path.exists() and output_path.stat().st_size > 0:
            return output_path

    try:
        common_root = Path(os.path.commonpath([str(v_in), str(a_in), str(output_path)]))
        cmd_args = _build_args(
            f"/work/{v_in.relative_to(common_root).as_posix()}",
            f"/work/{a_in.relative_to(common_root).as_posix()}",
            f"/work/{output_path.relative_to(common_root).as_posix()}",
        )
        proc = _run_docker_media_cmd(common_root, cmd_args, sandbox_image=sandbox_image, timeout=120)
        if proc.returncode == 0 and output_path.exists() and output_path.stat().st_size > 0:
            return output_path
    except Exception:  # noqa: BLE001, S110 - optional mux failure returns None
        pass

    return None
