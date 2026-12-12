"""Quality-gated M+/M- lesson distillation from execution traces."""

from __future__ import annotations

import json
import re
from typing import Any

from manim_harness.memory.text_features import (
    _compact_snippet,
    _infer_manim_pattern_tags,
    _summarize_manim_apis,
)

_BOILERPLATE_PREFIXES = (
    "vlm visual review rejected",
    "deterministic geometry layout probe detected",
    "ast static precheck found",
)

_EXCEPTION_LINE_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception|Warning)|SyntaxError|IndentationError)\s*:"
)
_NOISE_PATH_MARKERS = ("partial_movie_files", "_probe_wrapper", "_wrapper", ".mp4")

_DISTILL_SYSTEM_PROMPT = """You are a Manim CE reflexion distiller.
Given a solved task's prompt, intermediate failure summaries, and final working code, extract GENERALIZED, cross-task Manim engineering lessons.
Strip all problem-specific variable names, numbers, colors, and frame indices so each rule transfers to new tasks.
Return ONLY valid JSON:
{
  "tags": ["snake_case_manim_pattern_1", "..."],
  "positive_pattern": "1-2 concise sentences describing the reusable Manim layout/animation strategy",
  "negative_lessons": [
    {"error_type": "RENDER_ERROR|LAYOUT_OVERLAP|LAYOUT_OOB|VLM_VISUAL|PRECHECK", "lesson": "generalized pitfall -> verified fix"}
  ]
}"""


def _extract_concrete_lines(err: str) -> list[str]:
    concrete: list[str] = []
    for raw_line in err.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        lower = line.lower()
        if any(lower.startswith(prefix) for prefix in _BOILERPLATE_PREFIXES):
            continue
        if line.startswith("- "):
            concrete.append(line[2:].strip())
        elif lower.startswith(("fix suggestion:", "fix:")):
            concrete.append(line)
        else:
            concrete.append(line)
    return concrete


def _summarize_failure_lesson(step: dict[str, Any]) -> tuple[str, str]:
    """Classify a failed step into (error_type, concise signal-only lesson)."""
    stage = str(step.get("stage", "render"))
    err = str(step.get("error_summary", "") or "").strip()
    if not err:
        return "", ""

    if stage == "precheck":
        lines = _extract_concrete_lines(err)
        if not lines:
            return "", ""
        summary = " | ".join(lines[:2])[:320]
        return "PRECHECK", summary

    if stage == "vlm_review":
        lines = _extract_concrete_lines(err)
        if not lines:
            return "", ""
        summary = " | ".join(lines[:3])[:320]
        return "VLM_VISUAL", summary

    if step.get("layout_passed") is False:
        lines = _extract_concrete_lines(err)
        if not lines:
            return "", ""
        summary = " | ".join(lines[:2])[:320]
        if "OUT_OF_BOUNDS" in err and "TEXT_OVERLAP" not in err:
            return "LAYOUT_OOB", summary
        return "LAYOUT_OVERLAP", summary

    # RENDER_ERROR: strip Manim progress/path noise and keep the real Python exception.
    clean_lines: list[str] = []
    for raw_line in err.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if any(marker in line for marker in _NOISE_PATH_MARKERS):
            continue
        if "%|" in line or line.startswith(("INFO ", "Animation ")):
            continue
        if line.startswith("[") and "] INFO" in line:
            continue
        clean_lines.append(line)

    if not clean_lines:
        return "", ""

    exc_lines = [line for line in clean_lines if _EXCEPTION_LINE_RE.search(line)]
    if exc_lines:
        chosen = exc_lines[-1][:320]
        return "RENDER_ERROR", chosen

    # If remaining lines look purely like file-system path fragments, drop them.
    last_line = clean_lines[-1]
    if "/" in last_line and " " not in last_line:
        return "", ""
    return "RENDER_ERROR", " | ".join(clean_lines[-2:])[:320]


def extract_lessons_from_trace(
    prompt: str,
    history: list[dict[str, Any]],
    final_code: str,
    final_vlm_score: int | None,
    status: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically extract M+ and M- only from converged high-quality runs (Quality Gate)."""
    if status != "succeeded" or (final_vlm_score is not None and final_vlm_score < 8):
        return [], []

    positives: list[dict[str, Any]] = []
    negatives: list[dict[str, Any]] = []
    topic = " ".join(prompt.strip().split())[:140]
    tags = _infer_manim_pattern_tags(f"{prompt}\n{final_code}")
    tag_suffix = f" [{' '.join(tags)}]" if tags else ""

    apis = _summarize_manim_apis(final_code)
    api_desc = ", ".join(apis) if apis else "clean Scene layout"
    positives.append(
        {
            "topic": topic,
            "pattern": f"Verified layout & visual design using [{api_desc}]{tag_suffix}",
            "code_snippet": _compact_snippet(final_code),
            "score": final_vlm_score if final_vlm_score is not None else 8,
        }
    )

    for step in history:
        if step.get("success") is False:
            error_type, lesson = _summarize_failure_lesson(step)
            if error_type and lesson:
                negatives.append(
                    {
                        "topic": topic,
                        "error_type": error_type,
                        "lesson": f"{lesson}{tag_suffix}",
                        "code_snippet": "",
                    }
                )

    return positives, negatives


def _parse_distill_json(raw_text: str) -> dict[str, Any] | None:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(text[start : end + 1])
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
    return None


def distill_lessons_with_llm(
    llm_client: Any,
    model: str,
    prompt: str,
    history: list[dict[str, Any]],
    final_code: str,
    final_vlm_score: int | None,
    status: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, int]:
    """Paper2Manim-style LLM reflexion distiller gated on converged runs (fallback to deterministic)."""
    if status != "succeeded" or (final_vlm_score is not None and final_vlm_score < 8):
        return [], [], 0, 0

    if llm_client is None:
        pos, neg = extract_lessons_from_trace(prompt, history, final_code, final_vlm_score, status)
        return pos, neg, 0, 0

    failures: list[str] = []
    for step in history:
        if step.get("success") is False:
            err_type, lesson = _summarize_failure_lesson(step)
            if err_type and lesson:
                failures.append(f"- [{err_type}] {lesson}")

    topic = " ".join(prompt.strip().split())[:140]
    snippet = _compact_snippet(final_code, max_lines=22, max_chars=1200)
    failure_block = "\n".join(failures[:4]) if failures else "(none - solved on first attempt)"
    user_msg = (
        f"Task prompt:\n{prompt[:500]}\n\n"
        f"Intermediate failures that were later fixed:\n{failure_block}\n\n"
        f"Final working Manim CE code excerpt:\n```python\n{snippet}\n```"
    )
    try:
        raw_text, p_toks, c_toks = llm_client.complete(
            [
                {"role": "system", "content": _DISTILL_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            model,
        )
    except Exception:  # noqa: BLE001
        pos, neg = extract_lessons_from_trace(prompt, history, final_code, final_vlm_score, status)
        return pos, neg, 0, 0

    parsed = _parse_distill_json(raw_text)
    if not parsed or not str(parsed.get("positive_pattern", "") or "").strip():
        pos, neg = extract_lessons_from_trace(prompt, history, final_code, final_vlm_score, status)
        return pos, neg, p_toks, c_toks

    raw_tags = parsed.get("tags", [])
    tags = (
        [str(t).strip().lower() for t in raw_tags if str(t).strip()][:5]
        if isinstance(raw_tags, list)
        else []
    )
    inferred = _infer_manim_pattern_tags(f"{prompt}\n{final_code}")
    for t in inferred:
        if t not in tags:
            tags.append(t)
    tag_suffix = f" [{' '.join(tags)}]" if tags else ""

    pos_pattern = str(parsed["positive_pattern"]).strip()
    positives = [
        {
            "topic": topic,
            "pattern": f"{pos_pattern}{tag_suffix}",
            "code_snippet": _compact_snippet(final_code),
            "score": final_vlm_score if final_vlm_score is not None else 8,
        }
    ]

    negatives: list[dict[str, Any]] = []
    if failures and isinstance(parsed.get("negative_lessons"), list):
        for item in parsed["negative_lessons"][:2]:
            if not isinstance(item, dict):
                continue
            err_type = str(item.get("error_type", "RENDER_ERROR") or "RENDER_ERROR").strip().upper()
            lesson = str(item.get("lesson", "") or "").strip()
            if lesson:
                negatives.append(
                    {
                        "topic": topic,
                        "error_type": err_type,
                        "lesson": f"{lesson}{tag_suffix}",
                        "code_snippet": "",
                    }
                )

    return positives, negatives, p_toks, c_toks
