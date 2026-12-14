"""Multi-scene concurrent Manim planner, worker pool, and FFmpeg video stitcher."""

from __future__ import annotations

import concurrent.futures
import json
import logging
import math
import os
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from manim_harness.agent.graph import LiteLLMClient, LLMClient, StageRetryPolicy, run_pipeline
from manim_harness.audio.timeline import (
    NarrationSyncConfig,
    TimelineManifest,
    build_timeline_vtt_cues,
    is_complete_timeline_manifest,
)
from manim_harness.audio.tts import NarrationPlan, build_vtt_cues, probe_media_duration
from manim_harness.memory.episodic_memory import DualChannelMemoryBank
from manim_harness.memory.judge import MemoryRelevanceJudge
from manim_harness.pipeline.style_guide import (
    SceneStyleGuide,
    format_style_prompt,
    format_style_rubric,
)
from manim_harness.sandbox.docker_runner import DockerSandboxRunner
from manim_harness.verify.vlm_reviewer import VLMVisualReviewer

_LOG = logging.getLogger(__name__)

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

_PLANNER_SYSTEM_PROMPT = """You are a mathematical and algorithmic animation storyboard planner for Manim Community Edition.

Split the user's request into a coherent sequence of independent, self-contained Manim scenes. First establish one visual style contract that every scene can follow in parallel. Respect any visual style explicitly requested by the user.
Each scene will be rendered in its own isolated container and stitched sequentially into one final video, so each scene prompt MUST specify complete visual context, formulas/diagrams, layout positioning, and transitions without referring to variables from other scenes.

Return ONLY a valid JSON object with this schema:
{
  "style_guide": {
    "background_color": "#0F172A",
    "palette": {"primary": "#60A5FA", "secondary": "#34D399", "accent": "#FBBF24", "text": "#F8FAFC"},
    "typography": "consistent title/body/formula size hierarchy",
    "layout_convention": "shared title, main visualization, and annotation regions",
    "symbol_glossary": {"concept name": "shared math symbol"},
    "transition_rule": "brief FadeIn opening and FadeOut clearing within each scene"
  },
  "scenes": [
    {"title": "short descriptive scene title", "prompt": "self-contained Manim animation prompt for this segment", "duration_hint_sec": 8}
  ]
}
"""


class SceneSpec(BaseModel):
    """Planned specification for a single storyboard scene."""

    index: int
    title: str
    prompt: str
    duration_hint_sec: int = 8


class SceneRunResult(BaseModel):
    """Execution outcome for one planned scene."""

    index: int
    title: str
    prompt: str
    status: str
    attempts: int
    vlm_score: int | None = None
    video_path: str | None = None
    keyframes: list[str] = Field(default_factory=list)
    last_error: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0


class MultiSceneResult(BaseModel):
    """Aggregated outcome across all scenes and final stitched video."""

    job_id: str
    prompt: str
    status: str
    scenes: list[SceneRunResult]
    style_guide: SceneStyleGuide | None = None
    final_video_path: str | None = None
    subtitles_path: str | None = None
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    elapsed_seconds: float = 0.0


def _fallback_scenes(prompt: str, num_scenes: int) -> list[SceneSpec]:
    return [
        SceneSpec(
            index=i,
            title=f"Part {i}/{num_scenes}",
            prompt=f"{prompt} (Focus on part {i} of {num_scenes}, self-contained scene.)",
            duration_hint_sec=8,
        )
        for i in range(1, num_scenes + 1)
    ]


def _parse_storyboard(
    raw_text: str,
) -> tuple[list[dict[str, Any]] | None, SceneStyleGuide | None]:
    text = raw_text.strip()
    match = _FENCED_JSON_RE.search(text)
    if match:
        text = match.group(1).strip()

    candidates = [text]
    for opening, closing in (("{", "}"), ("[", "]")):
        start, end = text.find(opening), text.rfind(closing)
        if start != -1 and end > start:
            candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, dict)], None
        if isinstance(parsed, dict) and isinstance(parsed.get("scenes"), list):
            raw_guide = parsed.get("style_guide")
            try:
                guide = (
                    SceneStyleGuide.model_validate(
                        {
                            key: value
                            for key, value in raw_guide.items()
                            if value is not None
                            and not (isinstance(value, str) and not value.strip())
                        }
                    )
                    if isinstance(raw_guide, dict)
                    else None
                )
            except ValidationError:
                guide = None
            return [item for item in parsed["scenes"] if isinstance(item, dict)], guide
    return None, None


def _parse_scene_list(raw_text: str) -> list[dict[str, Any]] | None:
    """Compatibility helper for legacy scene-array callers."""
    return _parse_storyboard(raw_text)[0]


def plan_scenes(
    prompt: str,
    llm_client: LLMClient,
    model: str,
    num_scenes: int = 1,
) -> tuple[list[SceneSpec], int, int]:
    """Decompose a complex prompt into 1..N self-contained Manim SceneSpecs."""
    specs, _, p_toks, c_toks = plan_storyboard(prompt, llm_client, model, num_scenes)
    return specs, p_toks, c_toks


def plan_storyboard(
    prompt: str,
    llm_client: LLMClient,
    model: str,
    num_scenes: int = 1,
) -> tuple[list[SceneSpec], SceneStyleGuide | None, int, int]:
    """Plan independent scenes and a frozen shared style before rendering."""
    if num_scenes <= 1:
        return [SceneSpec(index=1, title="Main Scene", prompt=prompt)], None, 0, 0

    raw_text, p_toks, c_toks = llm_client.complete(
        [
            {"role": "system", "content": _PLANNER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Decompose this animation request into exactly {num_scenes} sequential Manim scenes:\n"
                    f"{prompt}"
                ),
            },
        ],
        model,
    )
    items, style_guide = _parse_storyboard(raw_text)
    if not items:
        return _fallback_scenes(prompt, num_scenes), style_guide, p_toks, c_toks

    specs: list[SceneSpec] = []
    for idx, item in enumerate(items[:num_scenes], start=1):
        title = str(item.get("title", "") or "").strip() or f"Scene {idx}"
        scene_prompt = str(item.get("prompt", "") or "").strip() or prompt
        try:
            dur = max(4, min(30, int(item.get("duration_hint_sec", 8))))
        except (TypeError, ValueError):
            dur = 8
        specs.append(SceneSpec(index=idx, title=title, prompt=scene_prompt, duration_hint_sec=dur))

    while len(specs) < num_scenes:
        idx = len(specs) + 1
        specs.append(
            SceneSpec(
                index=idx,
                title=f"Part {idx}/{num_scenes}",
                prompt=f"{prompt} (Focus on concluding stage {idx} of {num_scenes}.)",
                duration_hint_sec=8,
            )
        )
    return specs, style_guide, p_toks, c_toks


def probe_video_fps(
    video_path: Path,
    sandbox_image: str = "manim-harness-sandbox:latest",
) -> int:
    """Read the first video stream's frame rate, using Docker ffprobe if needed."""
    resolved = video_path.resolve()

    def _parse_fps(output: str) -> int | None:
        try:
            streams = json.loads(output).get("streams", [])
            if not isinstance(streams, list):
                return None
            for stream in streams:
                if not isinstance(stream, dict):
                    continue
                for key in ("avg_frame_rate", "r_frame_rate"):
                    try:
                        value = float(Fraction(str(stream.get(key, "0/0"))))
                    except (ValueError, ZeroDivisionError):
                        continue
                    if math.isfinite(value) and 1 <= value <= 240:
                        return round(value)
        except (ValueError, ZeroDivisionError, TypeError, AttributeError):
            return None
        return None

    probe_args = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=avg_frame_rate,r_frame_rate",
        "-of",
        "json",
    ]
    if shutil.which("ffprobe"):
        try:
            proc = subprocess.run(
                [*probe_args, str(resolved)],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            if proc.returncode == 0:
                fps = _parse_fps(proc.stdout)
                if fps is not None:
                    return fps
        except (OSError, subprocess.TimeoutExpired):
            pass

    if resolved.is_file():
        try:
            proc = subprocess.run(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--network=none",
                    "-v",
                    f"{resolved.parent}:/work:ro",
                    sandbox_image,
                    *probe_args,
                    f"/work/{resolved.name}",
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.returncode == 0:
                fps = _parse_fps(proc.stdout)
                if fps is not None:
                    return fps
        except (OSError, subprocess.TimeoutExpired):
            pass
    return 30


def concat_videos(
    video_paths: list[Path],
    output_path: Path,
    sandbox_image: str = "manim-harness-sandbox:latest",
    fps: int | None = None,
) -> Path | None:
    """Concatenate ordered scene MP4 files into output_path using FFmpeg."""
    existing = [p.resolve() for p in video_paths if p.exists() and p.is_file()]
    if not existing:
        return None

    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if len(existing) == 1:
        shutil.copy2(existing[0], output_path)
        return output_path

    output_fps = (
        fps
        if fps is not None and fps > 0
        else probe_video_fps(existing[0], sandbox_image=sandbox_image)
    )

    list_file = output_path.parent / "concat_list.txt"

    if shutil.which("ffmpeg"):
        lines = [
            f"file '{str(p).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'"
            for p in existing
        ]
        list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(list_file),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-r",
                str(output_fps),
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                str(output_path),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode == 0 and output_path.exists() and output_path.stat().st_size > 0:
            return output_path

    # Docker FFmpeg fallback when host lacks ffmpeg
    try:
        common_root = Path(os.path.commonpath([str(p) for p in [*existing, output_path]]))
        rel_inputs = [p.relative_to(common_root).as_posix() for p in existing]
        rel_out = output_path.relative_to(common_root).as_posix()
        rel_list = list_file.relative_to(common_root).as_posix()
        list_file.write_text(
            "\n".join(f"file '/work/{rel}'" for rel in rel_inputs) + "\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--network=none",
                "-v",
                f"{common_root}:/work:rw",
                sandbox_image,
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                f"/work/{rel_list}",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-r",
                str(output_fps),
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                f"/work/{rel_out}",
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if output_path.exists() and output_path.stat().st_size > 0:
            return output_path
    except Exception:  # noqa: BLE001
        _LOG.debug("Docker video concatenation failed", exc_info=True)

    return None


def merge_scene_subtitles(
    scene_results: list[SceneRunResult],
    output_dir: Path,
    output_vtt: Path,
    sandbox_image: str = "manim-harness-sandbox:latest",
) -> Path | None:
    """Merge per-scene narration.json tracks into one time-offset WebVTT subtitle file."""
    cues: list[str] = []
    cue_idx = 1
    offset = 0.0
    for sc in sorted(scene_results, key=lambda item: item.index):
        scene_dir = output_dir / f"scene_{sc.index}"
        nar_path = scene_dir / "narration.json"
        manifest_path = scene_dir / "timeline_manifest.json"
        scene_dur = 0.0
        if sc.video_path and Path(sc.video_path).is_file():
            scene_dur = probe_media_duration(Path(sc.video_path), sandbox_image=sandbox_image)
        if nar_path.is_file():
            try:
                plan = NarrationPlan.model_validate_json(nar_path.read_text(encoding="utf-8"))
                used_timeline = False
                if manifest_path.is_file():
                    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    if is_complete_timeline_manifest(raw_manifest, plan):
                        manifest = TimelineManifest.model_validate(raw_manifest)
                        sc_cues, cue_idx, _ = build_timeline_vtt_cues(
                            plan,
                            manifest,
                            offset_sec=offset,
                            start_cue_index=cue_idx,
                        )
                        cues.extend(sc_cues)
                        used_timeline = True
                if used_timeline:
                    if scene_dur <= 0 and manifest.total_video_sec > 0:
                        scene_dur = float(manifest.total_video_sec)
                elif plan.beats:
                    sc_cues, cue_idx, _ = build_vtt_cues(
                        plan.beats,
                        offset_sec=offset,
                        start_cue_index=cue_idx,
                    )
                    cues.extend(sc_cues)
                if scene_dur <= 0:
                    scene_dur = float(plan.total_duration_sec)
            except Exception:  # noqa: BLE001
                _LOG.debug("Could not merge subtitles for scene %s", sc.index, exc_info=True)
        offset += scene_dur

    if not cues:
        return None
    output_vtt.parent.mkdir(parents=True, exist_ok=True)
    output_vtt.write_text("WEBVTT\n\n" + "\n".join(cues), encoding="utf-8")
    return output_vtt


def run_multi_scene(
    *,
    job_id: str,
    prompt: str,
    output_dir: Path,
    runner: DockerSandboxRunner,
    llm_client: LLMClient | None = None,
    vlm_reviewer: VLMVisualReviewer | None = None,
    memory_bank: DualChannelMemoryBank | None = None,
    model: str = "deepseek/deepseek-chat",
    num_scenes: int = 1,
    max_concurrency: int = 2,
    max_retries: int = 3,
    enable_precheck: bool = True,
    enable_layout_probe: bool = True,
    enable_vlm_review: bool = True,
    enable_memory: bool = True,
    memory_top_k_pos: int = 2,
    memory_top_k_neg: int = 3,
    memory_min_relevance: float = 0.25,
    memory_judge: MemoryRelevanceJudge | None = None,
    memory_coarse_top_k_pos: int = 5,
    memory_coarse_top_k_neg: int = 5,
    memory_coarse_min_relevance: float = 0.05,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    pipeline_fn: Callable[..., dict[str, Any]] | None = None,
    concat_fn: Callable[[list[Path], Path], Path | None] | None = None,
    enable_narration: bool = False,
    tts_voice: str | None = None,
    cancel_event: threading.Event | None = None,
    retry_policy: StageRetryPolicy | None = None,
    narration_sync_config: NarrationSyncConfig | None = None,
) -> MultiSceneResult:
    """Plan, concurrently execute across Docker workers, and stitch a multi-scene animation."""
    judge_kwargs = {}
    if enable_memory and memory_judge is not None:
        judge_kwargs = {
            "memory_judge": memory_judge,
            "memory_coarse_top_k_pos": memory_coarse_top_k_pos,
            "memory_coarse_top_k_neg": memory_coarse_top_k_neg,
            "memory_coarse_min_relevance": memory_coarse_min_relevance,
        }
    t0 = time.monotonic()
    output_dir.mkdir(parents=True, exist_ok=True)
    client = llm_client or LiteLLMClient()

    def _emit(payload: dict[str, Any]) -> None:
        if on_event is not None:
            on_event(payload)

    _emit({"type": "planning_started", "job_id": job_id, "num_scenes": num_scenes})
    specs, style_guide, plan_p_toks, plan_c_toks = plan_storyboard(
        prompt=prompt,
        llm_client=client,
        model=model,
        num_scenes=num_scenes,
    )
    style_context = format_style_prompt(style_guide) if style_guide is not None else ""
    style_rubric = format_style_rubric(style_guide) if style_guide is not None else ""
    if num_scenes > 1:
        style_path = output_dir / "style_guide.json"
        if style_guide is not None:
            style_path.write_text(style_guide.model_dump_json(indent=2) + "\n", encoding="utf-8")
        else:
            style_path.unlink(missing_ok=True)
    _emit(
        {
            "type": "scenes_planned",
            "job_id": job_id,
            "scenes": [s.model_dump() for s in specs],
            "style_guide": style_guide.model_dump() if style_guide is not None else None,
        }
    )

    def _run_one(spec: SceneSpec) -> SceneRunResult:
        if cancel_event is not None and cancel_event.is_set():
            return SceneRunResult(
                index=spec.index,
                title=spec.title,
                prompt=spec.prompt,
                status="cancelled",
                attempts=0,
            )
        scene_dir = output_dir / f"scene_{spec.index}"
        scene_dir.mkdir(parents=True, exist_ok=True)
        _emit(
            {
                "type": "scene_started",
                "job_id": job_id,
                "scene_index": spec.index,
                "scene_title": spec.title,
            }
        )

        def _forward_event(ev: dict[str, Any]) -> None:
            _emit(
                {
                    **ev,
                    "job_id": job_id,
                    "scene_index": spec.index,
                    "scene_title": spec.title,
                }
            )

        try:
            if pipeline_fn is not None:
                pipe_kwargs: dict[str, Any] = {
                    **judge_kwargs,
                    "prompt": spec.prompt,
                    "output_dir": scene_dir,
                    "runner": runner,
                    "llm_client": client,
                    "vlm_reviewer": vlm_reviewer if enable_vlm_review else None,
                    "memory_bank": memory_bank if enable_memory else None,
                    "model": model,
                    "max_retries": max_retries,
                    "enable_precheck": enable_precheck,
                    "enable_layout_probe": enable_layout_probe,
                    "enable_vlm_review": enable_vlm_review,
                    "enable_memory": enable_memory,
                    "task_id": job_id,
                    "scene_id": f"scene_{spec.index}",
                    "on_event": _forward_event,
                }
                if enable_narration:
                    pipe_kwargs["enable_narration"] = True
                    pipe_kwargs["tts_voice"] = tts_voice
                if style_guide is not None:
                    pipe_kwargs["style_context"] = style_context
                    pipe_kwargs["vlm_rubric"] = style_rubric
                state = pipeline_fn(**pipe_kwargs)
            else:
                state = run_pipeline(
                    prompt=spec.prompt,
                    output_dir=scene_dir,
                    runner=runner,
                    llm_client=client,
                    vlm_reviewer=vlm_reviewer if enable_vlm_review else None,
                    memory_bank=memory_bank if enable_memory else None,
                    model=model,
                    max_retries=max_retries,
                    enable_precheck=enable_precheck,
                    enable_layout_probe=enable_layout_probe,
                    enable_vlm_review=enable_vlm_review,
                    enable_memory=enable_memory,
                    task_id=job_id,
                    scene_id=f"scene_{spec.index}",
                    memory_top_k_pos=memory_top_k_pos,
                    memory_top_k_neg=memory_top_k_neg,
                    memory_min_relevance=memory_min_relevance,
                    **judge_kwargs,
                    on_event=_forward_event,
                    enable_narration=enable_narration,
                    tts_voice=tts_voice,
                    cancel_event=cancel_event,
                    retry_policy=retry_policy,
                    narration_sync_config=narration_sync_config,
                    style_context=style_context,
                    vlm_rubric=style_rubric,
                )

            kf_dir = scene_dir / "keyframes"
            keyframes = (
                sorted(p.name for p in kf_dir.glob("keyframe_*.png") if p.is_file())
                if kf_dir.exists()
                else []
            )
            raw_score = state.get("last_vlm_score")
            res = SceneRunResult(
                index=spec.index,
                title=spec.title,
                prompt=spec.prompt,
                status=str(state.get("status", "unknown")),
                attempts=int(state.get("attempt", 0) or 0),
                vlm_score=int(raw_score) if raw_score is not None else None,
                video_path=state.get("video_path"),
                keyframes=keyframes,
                last_error=str(state.get("last_error", "") or ""),
                prompt_tokens=int(state.get("total_prompt_tokens", 0) or 0),
                completion_tokens=int(state.get("total_completion_tokens", 0) or 0),
            )
        except Exception as exc:  # noqa: BLE001
            res = SceneRunResult(
                index=spec.index,
                title=spec.title,
                prompt=spec.prompt,
                status="error",
                attempts=0,
                last_error=f"{type(exc).__name__}: {exc}",
            )

        _emit(
            {
                "type": "scene_completed",
                "job_id": job_id,
                "scene_index": spec.index,
                "scene_title": spec.title,
                "status": res.status,
                "attempts": res.attempts,
                "vlm_score": res.vlm_score,
                "keyframes": res.keyframes,
                "has_video": bool(res.video_path),
                "last_error": res.last_error[:300],
            }
        )
        return res

    workers = max(1, min(max_concurrency, len(specs)))
    scene_results: list[SceneRunResult] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_run_one, spec) for spec in specs]
        for fut in concurrent.futures.as_completed(futures):
            scene_results.append(fut.result())

    scene_results.sort(key=lambda s: s.index)
    video_inputs = [
        Path(s.video_path) for s in scene_results if s.video_path and Path(s.video_path).exists()
    ]

    final_video: Path | None = None
    if video_inputs:
        _emit({"type": "stitching_started", "job_id": job_id, "count": len(video_inputs)})
        stitcher = concat_fn or (
            lambda paths, out: concat_videos(paths, out, sandbox_image=runner.config.image)
        )
        final_video = stitcher(video_inputs, output_dir / "final.mp4")
        if final_video is None:
            _emit({"type": "stitching_failed", "job_id": job_id, "count": len(video_inputs)})

    subtitles_file = merge_scene_subtitles(
        scene_results=scene_results,
        output_dir=output_dir,
        output_vtt=output_dir / "subtitles.vtt",
        sandbox_image=runner.config.image,
    )

    if (
        cancel_event is not None
        and cancel_event.is_set()
        and any(s.status == "cancelled" for s in scene_results)
    ):
        overall_status = "cancelled"
    else:
        all_ok = all(s.status == "succeeded" for s in scene_results)
        if final_video is not None and all_ok:
            overall_status = "succeeded"
        elif final_video is not None or bool(video_inputs):
            overall_status = "partial"
        else:
            overall_status = "failed"

    total_p = plan_p_toks + sum(s.prompt_tokens for s in scene_results)
    total_c = plan_c_toks + sum(s.completion_tokens for s in scene_results)

    return MultiSceneResult(
        job_id=job_id,
        prompt=prompt,
        status=overall_status,
        scenes=scene_results,
        style_guide=style_guide,
        final_video_path=str(final_video) if final_video is not None else None,
        subtitles_path=str(subtitles_file) if subtitles_file is not None else None,
        total_prompt_tokens=total_p,
        total_completion_tokens=total_c,
        elapsed_seconds=round(time.monotonic() - t0, 3),
    )
