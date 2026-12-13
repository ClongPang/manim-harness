"""Multimodal VLM visual reviewer and keyframe extractor for rendered Manim videos."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field

from manim_harness.llm import ModelGateway, TransportRetryPolicy

_VLM_SYSTEM_PROMPT = """You are a strict visual quality and pedagogy reviewer for Manim mathematical/algorithmic animations.

You will receive 2-4 keyframes sampled at settled moments of a 480p preview render along with the original user prompt.
Focus on layout, overlap, color semantics, and pedagogical clarity rather than penalizing minor 480p anti-aliasing.
Evaluate:
1. Visual clarity & aesthetics: Are labels legible, balanced, and non-overlapping? Are colors/contrast readable?
2. Pedagogical fidelity: Do the keyframes actually illustrate the requested concept cleanly and accurately?
3. Completeness: Are formulas, arrows, or diagrams cut off, empty, or visually confusing?

Return ONLY valid JSON with this exact schema:
{
  "passed": true or false,
  "score": integer from 1 to 10,
  "issues": ["concise issue 1", "..."],
  "fix_suggestion": "concrete Manim layout/visual fix instruction if not passed, else empty string"
}
"""

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

_MOTION_PROBE_FPS = 4.0
_MOTION_PROBE_WIDTH = 64
_MOTION_PROBE_HEIGHT = 36
_BLANK_PIXEL_THRESHOLD = 25
_MIN_FOREGROUND_RATIO = 0.005


class VLMReviewResult(BaseModel):
    """Structured outcome from VLM visual review."""

    passed: bool
    score: int | None = None
    issues: list[str] = Field(default_factory=list)
    fix_suggestion: str = ""
    keyframes: list[str] = Field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    skipped: bool = False
    formatted_feedback: str = ""
    io_payload: dict[str, Any] | None = None


class VLMClient(Protocol):
    """Minimal multimodal completion interface for VLM visual review."""

    def review_images(
        self,
        system_prompt: str,
        user_text: str,
        image_paths: list[Path],
    ) -> tuple[str, int, int]:
        """Return (raw_text, prompt_tokens, completion_tokens)."""
        ...


def build_multimodal_messages(
    system_prompt: str,
    user_text: str,
    image_paths: list[Path],
) -> list[dict[str, Any]]:
    """Build OpenAI-compatible multimodal messages with base64 PNG data URLs."""
    content_parts: list[dict[str, Any]] = []
    for img_path in image_paths:
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        content_parts.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}"},
            }
        )
    content_parts.append({"type": "text", "text": user_text})
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content_parts},
    ]


class LiteLLMVLMClient:
    """OpenAI-compatible multimodal client (works with Alibaba Bailian qwen3.8-flash)."""

    def __init__(
        self,
        model: str,
        api_key: str,
        api_base: str | None = None,
        temperature: float = 0.1,
        max_api_retries: int = 3,
        retry_base_delay: float = 2.0,
        timeout: float = 120.0,
        gateway: ModelGateway | None = None,
        retry_policy: TransportRetryPolicy | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.api_base = api_base
        self.temperature = temperature
        self.max_api_retries = max_api_retries
        self.retry_base_delay = retry_base_delay
        self.timeout = timeout
        if gateway is None:
            default_policy = retry_policy or TransportRetryPolicy(
                max_retries=max_api_retries,
                base_delay=retry_base_delay,
                timeout=timeout,
            )
            self.gateway = ModelGateway(vision_policy=default_policy)
        else:
            self.gateway = gateway
        self.retry_policy = retry_policy

    def review_images(
        self,
        system_prompt: str,
        user_text: str,
        image_paths: list[Path],
    ) -> tuple[str, int, int]:
        messages = build_multimodal_messages(system_prompt, user_text, image_paths)
        return self.gateway.vision(
            messages,
            self.model,
            api_key=self.api_key,
            api_base=self.api_base,
            temperature=self.temperature,
            policy=self.retry_policy,
        )


def parse_vlm_json(raw_text: str) -> dict[str, Any]:
    """Parse strict JSON from raw or markdown-fenced VLM output."""
    text = raw_text.strip()
    match = _FENCED_JSON_RE.search(text)
    if match:
        text = match.group(1).strip()

    for candidate in (text,):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    return {
        "passed": False,
        "score": 5,
        "issues": ["VLM returned non-JSON response"],
        "fix_suggestion": text[:400],
    }


def _probe_duration_host(video_path: Path) -> float:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        try:
            return max(0.2, float(proc.stdout.strip()))
        except ValueError:
            pass
    return 4.0


def _target_ratios(num_frames: int) -> list[float]:
    if num_frames <= 1:
        return [0.5]
    if num_frames == 3:
        return [0.25, 0.55, 0.85]
    return [0.15 + 0.70 * (i / (num_frames - 1)) for i in range(num_frames)]


def _sample_timestamps(duration: float, num_frames: int) -> list[float]:
    max_ts = max(0.05, duration - 0.05)
    return [round(max(0.05, min(max_ts, duration * r)), 3) for r in _target_ratios(num_frames)]


def _frame_diff(f1: bytes, f2: bytes) -> float:
    if not f1 or len(f1) != len(f2):
        return 0.0
    return sum(abs(a - b) for a, b in zip(f1, f2)) / len(f1)


def select_settled_timestamps(
    frames: list[bytes],
    sample_fps: float,
    duration: float,
    num_frames: int,
) -> list[float]:
    """Choose settled, non-blank timestamps near evenly spaced target ratios."""
    if not frames or sample_fps <= 0 or num_frames <= 0:
        return _sample_timestamps(duration, num_frames)

    n = len(frames)
    foreground_ratio = [
        (sum(1 for px in f if px > _BLANK_PIXEL_THRESHOLD) / len(f)) if f else 0.0 for f in frames
    ]
    if n == 1:
        motion = [0.0]
    else:
        motion = []
        for i in range(n):
            if i == 0:
                motion.append(_frame_diff(frames[0], frames[1]))
            elif i == n - 1:
                motion.append(_frame_diff(frames[n - 1], frames[n - 2]))
            else:
                motion.append(
                    max(
                        _frame_diff(frames[i], frames[i - 1]),
                        _frame_diff(frames[i], frames[i + 1]),
                    )
                )

    max_ts = max(0.05, duration - 0.05)
    half_win = max(0.35, duration * 0.12)
    selected_indices: set[int] = set()
    picked: list[float] = []

    for ratio in _target_ratios(num_frames):
        t_target = duration * ratio
        win_start = max(0.05, t_target - half_win)
        win_end = min(max_ts, t_target + half_win)
        in_window = [i for i in range(n) if win_start <= (i / sample_fps) <= win_end]
        unselected = [i for i in in_window if i not in selected_indices]
        pool = unselected if unselected else in_window
        non_blank = [i for i in pool if foreground_ratio[i] >= _MIN_FOREGROUND_RATIO]
        candidates = non_blank if non_blank else pool

        if candidates:
            best = min(
                candidates,
                key=lambda idx: (round(motion[idx], 3), abs((idx / sample_fps) - t_target)),
            )
            selected_indices.add(best)
            ts = best / sample_fps
        else:
            ts = t_target

        picked.append(round(max(0.05, min(max_ts, ts)), 3))

    return sorted(picked)


def _probe_settled_timestamps_host(
    video_path: Path,
    duration: float,
    num_frames: int,
) -> list[float]:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(video_path),
            "-vf",
            f"fps={_MOTION_PROBE_FPS:g},scale={_MOTION_PROBE_WIDTH}:{_MOTION_PROBE_HEIGHT},format=gray",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        capture_output=True,
        timeout=20,
        check=False,
    )
    frame_size = _MOTION_PROBE_WIDTH * _MOTION_PROBE_HEIGHT
    n_complete = len(proc.stdout) // frame_size
    if proc.returncode != 0 or n_complete < 2:
        return _sample_timestamps(duration, num_frames)
    chunks = [proc.stdout[i * frame_size : (i + 1) * frame_size] for i in range(n_complete)]
    return select_settled_timestamps(chunks, _MOTION_PROBE_FPS, duration, num_frames)


def extract_keyframes(
    video_path: Path,
    output_dir: Path,
    num_frames: int = 3,
    sandbox_image: str = "manim-harness-sandbox:latest",
) -> list[Path]:
    """Extract settled PNG keyframes using host ffmpeg or Docker sandbox fallback."""
    kf_dir = output_dir / "keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    for old in kf_dir.glob("keyframe_*.png"):
        old.unlink(missing_ok=True)

    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        duration = _probe_duration_host(video_path)
        frames: list[Path] = []
        for idx, ts in enumerate(
            _probe_settled_timestamps_host(video_path, duration, num_frames), start=1
        ):
            dest = kf_dir / f"keyframe_{idx}.png"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-ss",
                    str(ts),
                    "-i",
                    str(video_path),
                    "-frames:v",
                    "1",
                    "-q:v",
                    "2",
                    str(dest),
                ],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            if dest.exists() and dest.stat().st_size > 0:
                frames.append(dest)
        return frames

    # Docker fallback when host lacks ffmpeg/ffprobe
    try:
        os.chmod(kf_dir, 0o777)
    except OSError:
        pass
    ratios = _target_ratios(num_frames)
    py_script = (
        "import subprocess; "
        f"in_file = '/in/' + {video_path.name!r}; "
        "p = subprocess.run(['ffprobe','-v','error','-show_entries','format=duration',"
        "'-of','default=noprint_wrappers=1:nokey=1',in_file], capture_output=True, text=True); "
        "d = max(0.2, float(p.stdout.strip() or 4.0)) if p.returncode == 0 else 4.0; "
        f"fps = {_MOTION_PROBE_FPS}; w = {_MOTION_PROBE_WIDTH}; h = {_MOTION_PROBE_HEIGHT}; "
        f"ratios = {ratios!r}; max_ts = max(0.05, d - 0.05); "
        "raw = subprocess.run(['ffmpeg','-v','error','-i',in_file,'-vf',f'fps={fps:g},scale={w}:{h},format=gray','-f','rawvideo','pipe:1'], capture_output=True); "
        "fs = w * h; nc = len(raw.stdout) // fs; "
        "ts_list = []; "
        "\nif raw.returncode == 0 and nc >= 2:\n"
        "  fr = [raw.stdout[i*fs:(i+1)*fs] for i in range(nc)]\n"
        "  fg = [sum(1 for px in f if px > 25)/fs for f in fr]\n"
        "  df = lambda a, b: sum(abs(x-y) for x,y in zip(a,b))/fs\n"
        "  mot = [df(fr[0],fr[1]) if i==0 else (df(fr[-1],fr[-2]) if i==nc-1 else max(df(fr[i],fr[i-1]),df(fr[i],fr[i+1]))) for i in range(nc)]\n"
        "  hw = max(0.35, d * 0.12); used = set()\n"
        "  for r in ratios:\n"
        "    tt = d * r; ws = max(0.05, tt - hw); we = min(max_ts, tt + hw)\n"
        "    iw = [i for i in range(nc) if ws <= (i/fps) <= we]\n"
        "    pl = [i for i in iw if i not in used] or iw\n"
        "    nb = [i for i in pl if fg[i] >= 0.005] or pl\n"
        "    if nb:\n"
        "      b = min(nb, key=lambda idx: (round(mot[idx],3), abs(idx/fps - tt))); used.add(b); ts = b/fps\n"
        "    else:\n"
        "      ts = tt\n"
        "    ts_list.append(round(max(0.05, min(max_ts, ts)), 3))\n"
        "  ts_list.sort()\n"
        "else:\n"
        "  ts_list = [round(max(0.05, min(max_ts, d * r)), 3) for r in ratios]\n"
        "for i, ts in enumerate(ts_list, 1):\n"
        "  subprocess.run(['ffmpeg','-y','-ss',str(ts),'-i',in_file,'-frames:v','1',f'/out/keyframe_{i}.png'], check=False)\n"
    )
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--network=none",
            "-v",
            f"{video_path.parent.resolve()}:/in:ro",
            "-v",
            f"{kf_dir.resolve()}:/out:rw",
            sandbox_image,
            "python",
            "-c",
            py_script,
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    return sorted(p for p in kf_dir.glob("keyframe_*.png") if p.stat().st_size > 0)


class VLMVisualReviewer:
    """Visual quality & pedagogy gate backed by an OpenAI-compatible VLM."""

    def __init__(
        self,
        model: str = "openai/qwen3.8-flash",
        api_key: str = "",
        api_base: str | None = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        min_score: int = 7,
        num_frames: int = 3,
        sandbox_image: str = "manim-harness-sandbox:latest",
        client: VLMClient | None = None,
        keyframe_extractor: Callable[[Path, Path, int], list[Path]] | None = None,
        gateway: ModelGateway | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.api_base = api_base
        self.min_score = min_score
        self.num_frames = num_frames
        self.sandbox_image = sandbox_image
        self._client = client
        self._extractor = keyframe_extractor
        self._gateway = gateway

    @property
    def judge_protocol_hash(self) -> str:
        return hashlib.sha256(
            f"{_VLM_SYSTEM_PROMPT}|{self.num_frames}|parse-v1".encode()
        ).hexdigest()

    def _get_client(self) -> VLMClient | None:
        if self._client is not None:
            return self._client
        if not self.api_key.strip():
            return None
        return LiteLLMVLMClient(
            model=self.model,
            api_key=self.api_key,
            api_base=self.api_base,
            gateway=self._gateway,
        )

    def review(
        self,
        prompt: str,
        video_path: Path,
        output_dir: Path,
        rubric: str = "",
    ) -> VLMReviewResult:
        """Sample keyframes and review visual quality via VLM (skips gracefully if unconfigured)."""
        client = self._get_client()
        if client is None:
            return VLMReviewResult(
                passed=True,
                score=None,
                skipped=True,
                formatted_feedback="",
            )

        if self._extractor is not None:
            keyframes = self._extractor(video_path, output_dir, self.num_frames)
        else:
            keyframes = extract_keyframes(
                video_path=video_path,
                output_dir=output_dir,
                num_frames=self.num_frames,
                sandbox_image=self.sandbox_image,
            )

        if not keyframes:
            return VLMReviewResult(
                passed=False,
                score=None,
                skipped=True,
                formatted_feedback="No keyframes could be extracted; VLM review failed.",
            )

        rubric_block = (
            f"Task-specific evaluation rubric:\n{rubric.strip()}\n\n" if rubric.strip() else ""
        )
        user_text = (
            f"Original animation prompt:\n{prompt}\n\n"
            f"{rubric_block}"
            f"Please inspect these {len(keyframes)} keyframes and return the JSON verdict."
        )
        raw_text, p_toks, c_toks = client.review_images(
            _VLM_SYSTEM_PROMPT,
            user_text,
            keyframes,
        )
        parsed = parse_vlm_json(raw_text)

        raw_score = parsed.get("score", 5)
        try:
            score = max(1, min(10, int(raw_score)))
        except (TypeError, ValueError):
            score = 5

        raw_issues = parsed.get("issues", [])
        issues = [str(item) for item in raw_issues] if isinstance(raw_issues, list) else []
        fix_suggestion = str(parsed.get("fix_suggestion", "") or "").strip()
        passed = bool(parsed.get("passed", False)) and score >= self.min_score

        feedback = ""
        if not passed:
            lines = [
                f"VLM visual review rejected the animation (score={score}/10, min={self.min_score}):"
            ]
            for issue in issues:
                lines.append(f"- {issue}")
            if fix_suggestion:
                lines.append(f"Fix suggestion: {fix_suggestion}")
            feedback = "\n".join(lines)

        return VLMReviewResult(
            passed=passed,
            score=score,
            issues=issues,
            fix_suggestion=fix_suggestion,
            keyframes=[str(p) for p in keyframes],
            prompt_tokens=p_toks,
            completion_tokens=c_toks,
            skipped=False,
            formatted_feedback=feedback,
            io_payload={
                "system_prompt": _VLM_SYSTEM_PROMPT,
                "user_text": user_text,
                "keyframes": [str(p) for p in keyframes],
                "raw_response": raw_text,
            },
        )
