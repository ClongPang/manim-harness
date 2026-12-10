"""Stratified benchmark loader, batch evaluator, and comparison report generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field

from manim_harness.agent.graph import LLMClient, run_pipeline
from manim_harness.memory.episodic_memory import DualChannelMemoryBank
from manim_harness.sandbox.docker_runner import DockerSandboxRunner
from manim_harness.verify.vlm_reviewer import VLMVisualReviewer


class BenchmarkTask(BaseModel):
    """Single benchmark problem definition."""

    id: str
    difficulty: str
    category: str
    prompt: str
    expected_concepts: list[str] = Field(default_factory=list)


class TaskEvalResult(BaseModel):
    """Evaluation outcome for a single benchmark task."""

    task_id: str
    difficulty: str
    category: str
    status: str
    passed: bool
    passed_at_1: bool
    attempts: int
    precheck_catches: int = 0
    precheck_ms_total: float = 0.0
    layout_probe_catches: int = 0
    zero_overlap: Optional[bool] = None
    vlm_rejections: int = 0
    vlm_score: Optional[int] = None
    memory_hits: int = 0
    memory_saved: int = 0
    render_seconds: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    video_path: Optional[str] = None
    last_error: str = ""
    render_passed: Optional[bool] = None
    visual_passed: Optional[bool] = None


class EvalSummary(BaseModel):
    """Aggregated benchmark summary metrics for one harness variant."""

    variant: str
    model: str
    total_tasks: int
    passed_count: int
    pass_at_1_count: int
    pass_at_1_rate: float
    pass_overall_rate: float
    avg_attempts: float
    total_precheck_catches: int
    avg_precheck_ms: float
    total_layout_probe_catches: int = 0
    zero_overlap_rate: Optional[float] = None
    total_vlm_rejections: int = 0
    avg_vlm_score: Optional[float] = None
    total_memory_hits: int = 0
    total_memory_saved: int = 0
    avg_render_seconds: float
    total_prompt_tokens: int
    total_completion_tokens: int
    render_pass_rate: Optional[float] = None
    visual_pass_rate: Optional[float] = None
    results: list[TaskEvalResult] = Field(default_factory=list)


def load_benchmark(
    path: Path,
    limit: Optional[int] = None,
    difficulties: Optional[list[str]] = None,
) -> list[BenchmarkTask]:
    """Load benchmark tasks from JSON with optional difficulty and count filters."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    tasks = [BenchmarkTask.model_validate(item) for item in raw]
    if difficulties:
        allowed = {d.strip().lower() for d in difficulties if d.strip()}
        tasks = [t for t in tasks if t.difficulty.lower() in allowed]
    if limit is not None and limit >= 0:
        tasks = tasks[:limit]
    return tasks


def _render_single_variant_markdown(summary: EvalSummary) -> str:
    vlm_score_str = f"{summary.avg_vlm_score:.2f}" if summary.avg_vlm_score is not None else "N/A"
    zero_overlap_str = (
        f"{summary.zero_overlap_rate:.1%}" if summary.zero_overlap_rate is not None else "N/A"
    )
    lines = [
        f"# Manim Harness Evaluation Report ({summary.variant})",
        "",
        f"- **Model**: `{summary.model}`",
        f"- **Tasks**: {summary.total_tasks}",
        f"- **Pass@1**: {summary.pass_at_1_count}/{summary.total_tasks} ({summary.pass_at_1_rate:.1%})",
        f"- **Overall Pass**: {summary.passed_count}/{summary.total_tasks} ({summary.pass_overall_rate:.1%})",
        f"- **Avg Attempts**: {summary.avg_attempts:.2f}",
        f"- **Precheck Catches**: {summary.total_precheck_catches}",
        f"- **Layout Probe Catches**: {summary.total_layout_probe_catches}",
        f"- **Zero-Overlap Rate**: {zero_overlap_str}",
        f"- **VLM Rejections**: {summary.total_vlm_rejections} (Avg Score: {vlm_score_str})",
        f"- **Memory Hits / Saved**: {summary.total_memory_hits} / {summary.total_memory_saved}",
        f"- **Avg Render Seconds / Task**: {summary.avg_render_seconds:.2f}s",
        f"- **Total Tokens (Prompt / Completion)**: {summary.total_prompt_tokens} / {summary.total_completion_tokens}",
        "",
        "## Per-Task Breakdown",
        "",
        "| ID | Difficulty | Status | Attempts | Precheck | Layout Catches | VLM Score | Mem Hits | Render (s) | Tokens (P/C) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in summary.results:
        score_cell = str(r.vlm_score) if r.vlm_score is not None else "-"
        lines.append(
            f"| {r.task_id} | {r.difficulty} | {r.status} | {r.attempts} | "
            f"{r.precheck_catches} | {r.layout_probe_catches} | {score_cell} | "
            f"{r.memory_hits} | {r.render_seconds:.2f} | {r.prompt_tokens}/{r.completion_tokens} |"
        )
    lines.extend(["", ""])
    return "\n".join(lines[:-1])


def effective_render_pass_stats(summary: EvalSummary) -> tuple[int, int, float]:
    """Compute (passed_count, total, rate) for renderability across old or new summaries."""
    total = summary.total_tasks or len(summary.results)
    if not summary.results:
        rate = summary.render_pass_rate or 0.0
        return round(rate * total), total, rate
    cnt = sum(
        1
        for r in summary.results
        if (r.render_passed if r.render_passed is not None else (bool(r.video_path) and r.status != "error"))
    )
    return cnt, total, round(cnt / (total or 1), 4)


def effective_visual_pass_stats(summary: EvalSummary) -> Optional[tuple[int, int, float]]:
    """Compute (passed_count, graded_total, rate) for unified VLM visual quality."""
    graded: list[bool] = []
    for r in summary.results:
        vp = (
            r.visual_passed
            if r.visual_passed is not None
            else (r.passed if r.vlm_score is not None else None)
        )
        if vp is not None:
            graded.append(vp)
    if not graded:
        if summary.visual_pass_rate is not None:
            total = summary.total_tasks or 1
            return round(summary.visual_pass_rate * total), summary.total_tasks, summary.visual_pass_rate
        return None
    cnt = sum(1 for v in graded if v)
    return cnt, len(graded), round(cnt / len(graded), 4)


def _refresh_summary_aggregates(summary: EvalSummary) -> None:
    _, _, r_rate = effective_render_pass_stats(summary)
    summary.render_pass_rate = r_rate
    v_stats = effective_visual_pass_stats(summary)
    summary.visual_pass_rate = v_stats[2] if v_stats is not None else None
    vlm_scores = [r.vlm_score for r in summary.results if r.vlm_score is not None]
    summary.avg_vlm_score = round(sum(vlm_scores) / len(vlm_scores), 2) if vlm_scores else None


def grade_summary_with_vlm(
    summary: EvalSummary,
    tasks_by_id: dict[str, BenchmarkTask],
    vlm_reviewer: VLMVisualReviewer,
    eval_dir: Path,
    force: bool = False,
) -> EvalSummary:
    """Offline VLM grading for ungraded videos (e.g., v0/v1 baselines) without altering pipeline outcomes."""
    for r in summary.results:
        if r.render_passed is None:
            r.render_passed = bool(r.video_path) and r.status != "error"
        if r.vlm_score is not None and not force:
            if r.visual_passed is None:
                r.visual_passed = r.passed
            continue
        if not r.video_path or r.status == "error":
            r.visual_passed = False
            continue

        candidates = [
            Path(r.video_path),
            eval_dir.parent / r.video_path,
            eval_dir / summary.variant / r.task_id / Path(r.video_path).name,
        ]
        resolved_vp = next((p for p in candidates if p.is_file()), None)
        if resolved_vp is None:
            continue

        task = tasks_by_id.get(r.task_id)
        prompt = task.prompt if task is not None else r.task_id
        review = vlm_reviewer.review(
            prompt=prompt,
            video_path=resolved_vp,
            output_dir=resolved_vp.parent,
        )
        if not review.skipped:
            r.vlm_score = review.score
            r.visual_passed = review.passed

    _refresh_summary_aggregates(summary)
    variant_dir = eval_dir / summary.variant
    variant_dir.mkdir(parents=True, exist_ok=True)
    (variant_dir / "summary.json").write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    (variant_dir / "report.md").write_text(_render_single_variant_markdown(summary), encoding="utf-8")
    return summary


def load_eval_summaries(
    eval_dir: Path,
    variants: Optional[list[str]] = None,
) -> list[EvalSummary]:
    """Load persisted variant summary.json files in ordered sequence."""
    order = variants or ["v0", "v1", "v2", "v3"]
    summaries: list[EvalSummary] = []
    for variant in order:
        summary_path = eval_dir / variant / "summary.json"
        if summary_path.exists():
            summaries.append(EvalSummary.model_validate_json(summary_path.read_text(encoding="utf-8")))
    return summaries


def render_ablation_markdown(summaries: list[EvalSummary]) -> str:
    """Render a multi-variant ablation report covering overall metrics, difficulty, and per-task matrix."""
    if not summaries:
        return "# Manim Harness Ablation Report\n\nNo evaluation summaries available.\n"

    headers = [s.variant.upper() for s in summaries]
    show_delta = len(summaries) >= 2
    first, last = summaries[0], summaries[-1]

    def _fmt_rate_delta(a: float, b: float) -> str:
        diff = (b - a) * 100
        return f"{'+' if diff > 0 else ''}{diff:.1f}pp"

    def _fmt_float_delta(a: Optional[float], b: Optional[float], suffix: str = "") -> str:
        if a is None or b is None:
            return "N/A"
        diff = b - a
        return f"{'+' if diff > 0 else ''}{diff:.2f}{suffix}"

    def _fmt_int_delta(a: int, b: int) -> str:
        return f"{b - a:+d}"

    col_headers = ["Metric", *headers]
    if show_delta:
        col_headers.append(f"{last.variant.upper()} vs {first.variant.upper()}")

    lines = [
        "# Manim Harness Multi-Variant Ablation Report",
        "",
        f"- **Model**: `{last.model}`",
        f"- **Variants**: {', '.join(headers)}",
        f"- **Tasks per Variant**: {', '.join(f'{s.variant.upper()}={s.total_tasks}' for s in summaries)}",
        "",
        "## Overall Comparison",
        "",
        "| " + " | ".join(col_headers) + " |",
        "| --- | " + " | ".join("---:" for _ in col_headers[1:]) + " |",
    ]

    def _add_metric_row(name: str, values: list[str], delta: str = "") -> None:
        row = [name, *values]
        if show_delta:
            row.append(delta)
        lines.append("| " + " | ".join(row) + " |")

    _add_metric_row(
        "Render Pass Rate",
        [
            f"{c}/{t} ({r:.1%})"
            for c, t, r in (effective_render_pass_stats(s) for s in summaries)
        ],
        _fmt_rate_delta(
            effective_render_pass_stats(first)[2],
            effective_render_pass_stats(last)[2],
        ),
    )
    first_vis = effective_visual_pass_stats(first)
    last_vis = effective_visual_pass_stats(last)
    _add_metric_row(
        "Visual Pass Rate",
        [
            f"{v[0]}/{v[1]} ({v[2]:.1%})" if v is not None else "N/A"
            for v in (effective_visual_pass_stats(s) for s in summaries)
        ],
        _fmt_rate_delta(first_vis[2], last_vis[2])
        if first_vis is not None and last_vis is not None
        else "N/A",
    )
    _add_metric_row(
        "Avg VLM Score",
        [f"{s.avg_vlm_score:.2f}" if s.avg_vlm_score is not None else "N/A" for s in summaries],
        _fmt_float_delta(first.avg_vlm_score, last.avg_vlm_score),
    )
    _add_metric_row(
        "Pass@1 Rate",
        [f"{s.pass_at_1_count}/{s.total_tasks} ({s.pass_at_1_rate:.1%})" for s in summaries],
        _fmt_rate_delta(first.pass_at_1_rate, last.pass_at_1_rate),
    )
    _add_metric_row(
        "Overall Pass Rate",
        [f"{s.passed_count}/{s.total_tasks} ({s.pass_overall_rate:.1%})" for s in summaries],
        _fmt_rate_delta(first.pass_overall_rate, last.pass_overall_rate),
    )
    _add_metric_row(
        "Zero-Overlap Rate",
        [f"{s.zero_overlap_rate:.1%}" if s.zero_overlap_rate is not None else "N/A" for s in summaries],
        _fmt_rate_delta(first.zero_overlap_rate, last.zero_overlap_rate)
        if first.zero_overlap_rate is not None and last.zero_overlap_rate is not None
        else "N/A",
    )
    _add_metric_row(
        "Avg Attempts",
        [f"{s.avg_attempts:.2f}" for s in summaries],
        _fmt_float_delta(first.avg_attempts, last.avg_attempts),
    )
    _add_metric_row(
        "Precheck Catches",
        [str(s.total_precheck_catches) for s in summaries],
        _fmt_int_delta(first.total_precheck_catches, last.total_precheck_catches),
    )
    _add_metric_row(
        "Layout Probe Catches",
        [str(s.total_layout_probe_catches) for s in summaries],
        _fmt_int_delta(first.total_layout_probe_catches, last.total_layout_probe_catches),
    )
    _add_metric_row(
        "VLM Rejections",
        [str(s.total_vlm_rejections) for s in summaries],
        _fmt_int_delta(first.total_vlm_rejections, last.total_vlm_rejections),
    )
    _add_metric_row(
        "Memory Hits / Saved",
        [f"{s.total_memory_hits} / {s.total_memory_saved}" for s in summaries],
        _fmt_int_delta(first.total_memory_hits, last.total_memory_hits),
    )
    _add_metric_row(
        "Avg Render Time / Task",
        [f"{s.avg_render_seconds:.2f}s" for s in summaries],
        _fmt_float_delta(first.avg_render_seconds, last.avg_render_seconds, "s"),
    )
    _add_metric_row(
        "Total Tokens",
        [str(s.total_prompt_tokens + s.total_completion_tokens) for s in summaries],
        _fmt_int_delta(
            first.total_prompt_tokens + first.total_completion_tokens,
            last.total_prompt_tokens + last.total_completion_tokens,
        ),
    )

    # Breakdown by difficulty
    seen_diffs: list[str] = []
    for d in ["easy", "medium", "hard"]:
        if any(r.difficulty == d for s in summaries for r in s.results):
            seen_diffs.append(d)
    for s in summaries:
        for r in s.results:
            if r.difficulty not in seen_diffs:
                seen_diffs.append(r.difficulty)

    if seen_diffs:
        lines.extend(
            [
                "",
                "## Breakdown by Difficulty",
                "",
                "| Difficulty | " + " | ".join(headers) + " |",
                "| --- | " + " | ".join("---:" for _ in headers) + " |",
            ]
        )
        for diff in seen_diffs:
            cells: list[str] = []
            for s in summaries:
                subset = [r for r in s.results if r.difficulty == diff]
                if not subset:
                    cells.append("-")
                    continue
                p_cnt = sum(1 for r in subset if r.passed)
                p1_cnt = sum(1 for r in subset if r.passed_at_1)
                cells.append(f"{p_cnt}/{len(subset)} ({p_cnt / len(subset):.0%}, P@1 {p1_cnt})")
            lines.append(f"| {diff} | " + " | ".join(cells) + " |")

    # Per-task matrix
    task_order: list[tuple[str, str]] = []
    seen_ids: set[str] = set()
    by_variant: list[dict[str, TaskEvalResult]] = []
    for s in summaries:
        mapping: dict[str, TaskEvalResult] = {}
        for r in s.results:
            mapping[r.task_id] = r
            if r.task_id not in seen_ids:
                seen_ids.add(r.task_id)
                task_order.append((r.task_id, r.difficulty))
        by_variant.append(mapping)

    def _fmt_task_cell(res: Optional[TaskEvalResult]) -> str:
        if res is None:
            return "-"
        if res.status == "error":
            return "ERR"
        if res.passed and res.visual_passed is False:
            if res.vlm_score is not None:
                return f"RENDER_ONLY (VLM {res.vlm_score})"
            return "RENDER_ONLY"
        label = "PASS" if res.passed else "FAIL"
        if res.vlm_score is not None:
            return f"{label} ({res.attempts}, VLM {res.vlm_score})"
        return f"{label} ({res.attempts})"

    if task_order:
        lines.extend(
            [
                "",
                "## Per-Task Matrix",
                "",
                "| Task ID | Difficulty | " + " | ".join(headers) + " |",
                "| --- | --- | " + " | ".join("---" for _ in headers) + " |",
            ]
        )
        for tid, diff in task_order:
            row_cells = [_fmt_task_cell(m.get(tid)) for m in by_variant]
            lines.append(f"| {tid} | {diff} | " + " | ".join(row_cells) + " |")

    lines.append("")
    return "\n".join(lines)


def render_comparison_markdown(base: EvalSummary, target: EvalSummary) -> str:
    """Render a side-by-side Markdown comparison table between two variants."""
    base_tokens = base.total_prompt_tokens + base.total_completion_tokens
    target_tokens = target.total_prompt_tokens + target.total_completion_tokens

    def _fmt_delta(a: float, b: float, suffix: str = "", pct: bool = False) -> str:
        diff = b - a
        sign = "+" if diff > 0 else ""
        if pct:
            return f"{sign}{diff * 100:.1f}pp"
        return f"{sign}{diff:.2f}{suffix}"

    base_zo = f"{base.zero_overlap_rate:.1%}" if base.zero_overlap_rate is not None else "N/A"
    target_zo = f"{target.zero_overlap_rate:.1%}" if target.zero_overlap_rate is not None else "N/A"
    zo_delta = (
        _fmt_delta(base.zero_overlap_rate, target.zero_overlap_rate, pct=True)
        if base.zero_overlap_rate is not None and target.zero_overlap_rate is not None
        else "N/A"
    )

    lines = [
        f"# {base.variant.upper()} vs {target.variant.upper()} Evaluation Comparison",
        "",
        f"- **Model**: `{target.model}`",
        f"- **Tasks**: {target.total_tasks}",
        "",
        f"| Metric | {base.variant.upper()} | {target.variant.upper()} | Delta |",
        "| --- | ---: | ---: | ---: |",
        f"| Pass@1 Rate | {base.pass_at_1_rate:.1%} | {target.pass_at_1_rate:.1%} | {_fmt_delta(base.pass_at_1_rate, target.pass_at_1_rate, pct=True)} |",
        f"| Overall Pass Rate | {base.pass_overall_rate:.1%} | {target.pass_overall_rate:.1%} | {_fmt_delta(base.pass_overall_rate, target.pass_overall_rate, pct=True)} |",
        f"| Zero-Overlap Rate | {base_zo} | {target_zo} | {zo_delta} |",
        f"| Avg Attempts | {base.avg_attempts:.2f} | {target.avg_attempts:.2f} | {_fmt_delta(base.avg_attempts, target.avg_attempts)} |",
        f"| Precheck Catches | {base.total_precheck_catches} | {target.total_precheck_catches} | {target.total_precheck_catches - base.total_precheck_catches:+d} |",
        f"| Layout Probe Catches | {base.total_layout_probe_catches} | {target.total_layout_probe_catches} | {target.total_layout_probe_catches - base.total_layout_probe_catches:+d} |",
        f"| VLM Rejections | {base.total_vlm_rejections} | {target.total_vlm_rejections} | {target.total_vlm_rejections - base.total_vlm_rejections:+d} |",
        f"| Memory Hits | {base.total_memory_hits} | {target.total_memory_hits} | {target.total_memory_hits - base.total_memory_hits:+d} |",
        f"| Avg Render Time / Task | {base.avg_render_seconds:.2f}s | {target.avg_render_seconds:.2f}s | {_fmt_delta(base.avg_render_seconds, target.avg_render_seconds, 's')} |",
        f"| Total Tokens | {base_tokens} | {target_tokens} | {target_tokens - base_tokens:+d} |",
        "",
    ]
    return "\n".join(lines)


def run_benchmark(
    tasks: list[BenchmarkTask],
    output_dir: Path,
    runner: DockerSandboxRunner,
    llm_client: Optional[LLMClient] = None,
    vlm_reviewer: Optional[VLMVisualReviewer] = None,
    memory_bank: Optional[DualChannelMemoryBank] = None,
    model: str = "deepseek/deepseek-chat",
    max_retries: int = 3,
    enable_precheck: bool = False,
    enable_layout_probe: bool = False,
    enable_vlm_review: bool = False,
    enable_memory: bool = False,
    memory_top_k_pos: int = 2,
    memory_top_k_neg: int = 3,
    memory_min_relevance: float = 0.25,
    variant: Optional[str] = None,
    pipeline_fn: Optional[Callable[..., dict[str, Any]]] = None,
) -> EvalSummary:
    """Execute a list of benchmark tasks and write summary.json and report.md."""
    if variant:
        resolved_variant = variant
    elif enable_memory:
        resolved_variant = "v3"
    elif enable_layout_probe or enable_vlm_review:
        resolved_variant = "v2"
    elif enable_precheck:
        resolved_variant = "v1"
    else:
        resolved_variant = "v0"

    variant_dir = output_dir / resolved_variant
    variant_dir.mkdir(parents=True, exist_ok=True)

    results: list[TaskEvalResult] = []
    for task in tasks:
        task_dir = variant_dir / task.id
        try:
            if pipeline_fn is not None:
                state = pipeline_fn(
                    prompt=task.prompt,
                    output_dir=task_dir,
                    runner=runner,
                    llm_client=llm_client,
                    model=model,
                    max_retries=max_retries,
                    enable_precheck=enable_precheck,
                    enable_layout_probe=enable_layout_probe,
                    enable_vlm_review=enable_vlm_review,
                    enable_memory=enable_memory,
                )
            else:
                state = run_pipeline(
                    prompt=task.prompt,
                    output_dir=task_dir,
                    runner=runner,
                    llm_client=llm_client,
                    vlm_reviewer=vlm_reviewer,
                    memory_bank=memory_bank,
                    model=model,
                    max_retries=max_retries,
                    enable_precheck=enable_precheck,
                    enable_layout_probe=enable_layout_probe,
                    enable_vlm_review=enable_vlm_review,
                    enable_memory=enable_memory,
                    memory_top_k_pos=memory_top_k_pos,
                    memory_top_k_neg=memory_top_k_neg,
                    memory_min_relevance=memory_min_relevance,
                )
        except Exception as exc:  # noqa: BLE001
            results.append(
                TaskEvalResult(
                    task_id=task.id,
                    difficulty=task.difficulty,
                    category=task.category,
                    status="error",
                    passed=False,
                    passed_at_1=False,
                    attempts=0,
                    precheck_catches=0,
                    precheck_ms_total=0.0,
                    layout_probe_catches=0,
                    zero_overlap=None,
                    vlm_rejections=0,
                    vlm_score=None,
                    memory_hits=0,
                    memory_saved=0,
                    render_seconds=0.0,
                    prompt_tokens=0,
                    completion_tokens=0,
                    video_path=None,
                    last_error=f"{type(exc).__name__}: {exc}",
                    render_passed=False,
                    visual_passed=False if enable_vlm_review else None,
                )
            )
            continue

        history = state.get("history", [])
        render_seconds = sum(
            float(step.get("duration_seconds", 0.0) or 0.0)
            for step in history
            if step.get("stage", "render") == "render"
        )
        status = str(state.get("status", "unknown"))
        attempts = int(state.get("attempt", 0) or 0)
        passed = status == "succeeded"
        passed_at_1 = passed and attempts == 1

        layout_passed = state.get("layout_passed")
        zero_overlap: Optional[bool]
        if layout_passed is None:
            zero_overlap = None
        else:
            zero_overlap = passed and bool(layout_passed)

        raw_vlm_score = state.get("last_vlm_score")
        render_passed = bool(state.get("video_path")) and status != "error"
        visual_passed: Optional[bool] = passed if raw_vlm_score is not None else None
        mem_hits = int(state.get("memory_pos_hits", 0) or 0) + int(
            state.get("memory_neg_hits", 0) or 0
        )
        mem_saved = int(state.get("memory_saved_pos", 0) or 0) + int(
            state.get("memory_saved_neg", 0) or 0
        )

        results.append(
            TaskEvalResult(
                task_id=task.id,
                difficulty=task.difficulty,
                category=task.category,
                status=status,
                passed=passed,
                passed_at_1=passed_at_1,
                attempts=attempts,
                precheck_catches=int(state.get("precheck_catches", 0) or 0),
                precheck_ms_total=round(float(state.get("precheck_ms_total", 0.0) or 0.0), 3),
                layout_probe_catches=int(state.get("layout_probe_catches", 0) or 0),
                zero_overlap=zero_overlap,
                vlm_rejections=int(state.get("vlm_rejections", 0) or 0),
                vlm_score=int(raw_vlm_score) if raw_vlm_score is not None else None,
                memory_hits=mem_hits,
                memory_saved=mem_saved,
                render_seconds=round(render_seconds, 3),
                prompt_tokens=int(state.get("total_prompt_tokens", 0) or 0),
                completion_tokens=int(state.get("total_completion_tokens", 0) or 0),
                video_path=state.get("video_path"),
                last_error=str(state.get("last_error", "") or ""),
                render_passed=render_passed,
                visual_passed=visual_passed,
            )
        )

    total = len(results)
    passed_count = sum(1 for r in results if r.passed)
    pass_at_1_count = sum(1 for r in results if r.passed_at_1)
    probed = [r for r in results if r.zero_overlap is not None]
    zero_overlap_rate = (
        round(sum(1 for r in probed if r.zero_overlap) / len(probed), 4) if probed else None
    )
    denom = total or 1

    summary = EvalSummary(
        variant=resolved_variant,
        model=model,
        total_tasks=total,
        passed_count=passed_count,
        pass_at_1_count=pass_at_1_count,
        pass_at_1_rate=round(pass_at_1_count / denom, 4),
        pass_overall_rate=round(passed_count / denom, 4),
        avg_attempts=round(sum(r.attempts for r in results) / denom, 3),
        total_precheck_catches=sum(r.precheck_catches for r in results),
        avg_precheck_ms=round(sum(r.precheck_ms_total for r in results) / denom, 3),
        total_layout_probe_catches=sum(r.layout_probe_catches for r in results),
        zero_overlap_rate=zero_overlap_rate,
        total_vlm_rejections=sum(r.vlm_rejections for r in results),
        avg_vlm_score=None,
        total_memory_hits=sum(r.memory_hits for r in results),
        total_memory_saved=sum(r.memory_saved for r in results),
        avg_render_seconds=round(sum(r.render_seconds for r in results) / denom, 3),
        total_prompt_tokens=sum(r.prompt_tokens for r in results),
        total_completion_tokens=sum(r.completion_tokens for r in results),
        results=results,
    )
    _refresh_summary_aggregates(summary)

    (variant_dir / "summary.json").write_text(
        summary.model_dump_json(indent=2),
        encoding="utf-8",
    )
    (variant_dir / "report.md").write_text(
        _render_single_variant_markdown(summary),
        encoding="utf-8",
    )
    return summary
