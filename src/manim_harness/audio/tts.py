"""Edge TTS narration generation, audio-duration-driven Manim timing, and muxing."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field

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
        lines.append(
            "Wrap each beat's animations inside `with self.narration_beat(i):` (provided automatically by the sandbox runtime) so timing and padding stay beat-aligned:"
        )
    else:
        lines.append(
            "Synchronize every animation step with the spoken beats below using explicit `run_time=...` and `self.wait(...)` calls:"
        )
    lines.append("")
    for b in plan.beats:
        if use_beat_context:
            lines.append(
                f"- Beat {b.index} (`with self.narration_beat({b.index}):`, {b.total_sec:.2f}s total | audio={b.audio_duration_sec:.2f}s): "
                f'Spoken: "{b.text}" | Visual: {b.visual_cue} | '
                f"Suggested `run_time={b.target_run_time:.2f}`, `self.wait({b.target_wait_time:.2f})` (runtime auto-pads if shorter)."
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


def generate_narration_beats(
    prompt: str,
    llm_client: _LLMCompleteClient,
    model: str,
    max_beats: int = 4,
) -> tuple[list[dict[str, str]], int, int]:
    """Generate 2..max_beats spoken narration segments aligned with visual cues."""
    raw_text, p_toks, c_toks = llm_client.complete(
        [
            {
                "role": "system",
                "content": _NARRATION_SCRIPT_SYSTEM_PROMPT.format(max_beats=max_beats),
            },
            {
                "role": "user",
                "content": f"Write synchronized narration beats for this Manim animation prompt:\n{prompt}",
            },
        ],
        model,
    )
    parsed = _parse_beats_json(raw_text)
    if not parsed:
        return [{"text": prompt.strip(), "visual_cue": prompt.strip()}], p_toks, c_toks

    beats: list[dict[str, str]] = []
    for item in parsed[:max_beats]:
        text = str(item.get("text", "") or "").strip()
        cue = str(item.get("visual_cue", "") or "").strip() or text
        if text:
            beats.append({"text": text, "visual_cue": cue})
    if not beats:
        beats = [{"text": prompt.strip(), "visual_cue": prompt.strip()}]
    return beats, p_toks, c_toks


def synthesize_edge_tts(text: str, voice: str, output_path: Path) -> Path:
    """Synthesize spoken audio using Microsoft Edge TTS (no API key required)."""
    import edge_tts

    output_path.parent.mkdir(parents=True, exist_ok=True)

    async def _save() -> None:
        communicate = edge_tts.Communicate(text=text, voice=voice)
        await communicate.save(str(output_path))

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(_save())
        return output_path

    # Already inside a running event loop: execute asyncio.run in a worker thread.
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(asyncio.run, _save()).result()
    return output_path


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
    existing = [p.resolve() for p in beat_paths if p.exists() and p.is_file()]
    if not existing:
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
        _run_docker_media_cmd(common_root, cmd_args, sandbox_image=sandbox_image, timeout=60)
        if output_mp3.exists() and output_mp3.stat().st_size > 0:
            return output_mp3
    except Exception:  # noqa: BLE001, S110 - fall back to the first audio segment
        pass

    shutil.copy2(existing[0], output_mp3)
    return output_mp3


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
    synth_fn: Callable[[str, str, Path], Path] | None = None,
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
    )

    synthesizer = synth_fn or synthesize_edge_tts
    prober = duration_fn or (lambda p: probe_media_duration(p, sandbox_image=sandbox_image))
    stitcher = stitch_fn or (
        lambda ps, out, p_sec: stitch_narration_audio(
            ps, out, pause_sec=p_sec, sandbox_image=sandbox_image
        )
    )

    beats: list[NarrationBeat] = []
    beat_paths: list[Path] = []
    for idx, item in enumerate(raw_beats, start=1):
        beat_mp3 = audio_dir / f"beat_{idx:02d}.mp3"
        synthesizer(item["text"], resolved_voice, beat_mp3)
        dur = prober(beat_mp3)
        run_t, wait_t, total_t = compute_beat_timing(dur, pause_sec=pause_sec)
        beats.append(
            NarrationBeat(
                index=idx,
                text=item["text"],
                visual_cue=item["visual_cue"],
                audio_path=str(beat_mp3),
                audio_duration_sec=round(dur, 3),
                target_run_time=run_t,
                target_wait_time=wait_t,
                total_sec=total_t,
            )
        )
        beat_paths.append(beat_mp3)

    stitched_mp3 = stitcher(beat_paths, output_dir / "narration.mp3", pause_sec)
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
    (output_dir / "subtitles.vtt").write_text(
        render_webvtt(beats),
        encoding="utf-8",
    )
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
        _run_docker_media_cmd(common_root, cmd_args, sandbox_image=sandbox_image, timeout=120)
        if output_path.exists() and output_path.stat().st_size > 0:
            return output_path
    except Exception:  # noqa: BLE001, S110 - optional mux failure returns None
        pass

    return None
