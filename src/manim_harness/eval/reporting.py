"""Markdown report formatters for single-variant, comparison, and ablation views."""

from __future__ import annotations

from manim_harness.eval.metrics import (
    effective_avg_visual_score,
    effective_render_pass_stats,
    effective_visual_pass_stats,
    wilson_ci,
)
from manim_harness.eval.models import EvalSummary, TaskEvalResult


def render_run_markdown(summary: EvalSummary) -> str:
    """Single-run quality, failure, recovery and cost report."""
    n = summary.total_tasks
    render = effective_render_pass_stats(summary)
    visual = effective_visual_pass_stats(summary)
    pipeline_lo, pipeline_hi = wilson_ci(summary.passed_count, n)
    visual_label = "N/A (ungraded)"
    if visual is not None:
        lo, hi = wilson_ci(visual[0], n)
        visual_label = f"{visual[0]}/{n} ({visual[2]:.1%}); Wilson 95% CI [{lo:.1%}, {hi:.1%}]"
    lines = [
        f"# Evaluation Run `{summary.run_id}`",
        "",
        f"- Model: `{summary.model}`",
        f"- Benchmark: `{summary.benchmark_name}`",
        f"- Tasks: {n}",
        f"- Pipeline Pass@1: {summary.pass_at_1_count}/{n} ({summary.pass_at_1_rate:.1%})",
        f"- Pipeline Overall Pass: {summary.passed_count}/{n} ({summary.pass_overall_rate:.1%}); Wilson 95% CI [{pipeline_lo:.1%}, {pipeline_hi:.1%}]",
        f"- Render Pass: {render[0]}/{n} ({render[2]:.1%})",
        f"- Visual Pass: {visual_label}",
        f"- Avg Visual Score (N denominator): {effective_avg_visual_score(summary) if visual is not None else 'N/A'}",
        f"- Transport retries: {sum(r.transport_retries for r in summary.results)}",
        f"- Gateway elapsed (ms): {summary.gateway_stats.get('total_elapsed_ms', 0):.1f}",
        "",
    ]
    if len(summary.code_identities) > 1:
        lines += ["> [!WARNING] Mixed-code Run: resumed under multiple code identities.", ""]
    for title, values in (
        ("Failure categories", summary.failure_category_counts),
        ("Recovered stages", summary.recovered_stage_counts),
        ("Diagnostic flags", summary.diagnostic_flag_counts),
    ):
        lines += [f"## {title}", "", "| Label | Count |", "| --- | ---: |"]
        lines += [f"| {key} | {value} |" for key, value in sorted(values.items())]
        if not values:
            lines.append("| None | 0 |")
        lines.append("")
    lines += ["## Stage cost", "", "| Stage | Time (ms) | Tokens |", "| --- | ---: | ---: |"]
    for stage in sorted(set(summary.stage_latency_ms) | set(summary.stage_tokens)):
        label = "render (incl. in-container probe)" if stage == "render" else stage
        lines.append(
            f"| {label} | {summary.stage_latency_ms.get(stage, 0):.1f} | {summary.stage_tokens.get(stage, 0)} |"
        )
    lines += [
        "",
        "## Tasks",
        "",
        "| ID | Status | Visual | Attempts | Failure | Recovery | Budget | Diagnostics | Judge reason | Trajectory |",
        "| --- | --- | --- | ---: | --- | --- | --- | --- | --- | --- |",
    ]
    for r in summary.results:
        category = (
            f"{r.attribution.terminal_failure_stage}/{r.attribution.terminal_failure_category}"
            if r.attribution and r.attribution.terminal_failure_category
            else ""
        )
        recovery = ", ".join(r.attribution.recovered_stages) if r.attribution else ""
        budget = r.attribution.budget_exhausted_reason if r.attribution else ""
        flags = ", ".join(r.attribution.diagnostic_flags) if r.attribution else ""
        reason = (r.judge_reason or "").replace("|", "\\|").replace("\n", " ")[:180]
        lines.append(
            f"| {r.task_id} | {r.status} | {r.visual_status} | {r.attempts} | {category or '-'} | {recovery or '-'} | {budget or '-'} | {flags or '-'} | {reason or '-'} | {r.trajectory_path or '-'} |"
        )
    lines += [
        "",
        "## Difficulty",
        "",
        "| Difficulty | Tasks | Pipeline pass | Visual pass |",
        "| --- | ---: | ---: | ---: |",
    ]
    for difficulty in sorted({r.difficulty for r in summary.results}):
        subset = [r for r in summary.results if r.difficulty == difficulty]
        lines.append(
            f"| {difficulty} | {len(subset)} | {sum(r.passed for r in subset)} | {sum(r.visual_passed is True for r in subset)} |"
        )
    return "\n".join(lines) + "\n"


def render_run_comparison_markdown(base: EvalSummary, target: EvalSummary) -> str:
    """Compare matched tasks with one explicitly stated acceptance basis."""
    a = {r.task_id: r for r in base.results}
    b = {r.task_id: r for r in target.results}
    matched = [
        tid
        for tid in a.keys() & b.keys()
        if base.task_content_hashes.get(tid) == target.task_content_hashes.get(tid)
        and base.task_content_hashes.get(tid) is not None
    ]
    modified = sorted((a.keys() & b.keys()) - set(matched))
    same_judge = bool(
        base.judge_model
        and target.judge_model
        and base.judge_model == target.judge_model
        and base.config_snapshot.get("judge_protocol_hash")
        and base.config_snapshot.get("judge_protocol_hash")
        == target.config_snapshot.get("judge_protocol_hash")
        and base.config_snapshot.get("judge_min_score") is not None
        and base.config_snapshot.get("judge_min_score")
        == target.config_snapshot.get("judge_min_score")
    )
    acceptance_keys = (
        "enable_precheck",
        "enable_layout_probe",
        "enable_vlm_review",
        "vlm_model",
        "vlm_min_score",
        "vlm_num_frames",
        "vlm_endpoint_hash",
    )
    same_acceptance = all(
        base.config_snapshot.get(k) == target.config_snapshot.get(k) for k in acceptance_keys
    )
    comparable = same_judge or same_acceptance
    basis = (
        f"Offline Visual Pass (judge={base.judge_model})"
        if same_judge
        else "Pipeline Pass (in-loop)"
        if comparable
        else "Diagnostic only"
    )

    def matched_tokens(items: dict[str, TaskEvalResult]) -> int:
        return sum(items[tid].prompt_tokens + items[tid].completion_tokens for tid in matched)

    def matched_render(items: dict[str, TaskEvalResult]) -> float:
        return sum(items[tid].render_seconds for tid in matched)

    def matched_elapsed(items: dict[str, TaskEvalResult]) -> float:
        return sum(sum(items[tid].stage_latency_ms.values()) for tid in matched)

    def matched_failures(items: dict[str, TaskEvalResult]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for tid in matched:
            result = items[tid]
            category = result.attribution.terminal_failure_category if result.attribution else None
            if not result.passed and category:
                counts[category] = counts.get(category, 0) + 1
        return counts

    base_failures, target_failures = matched_failures(a), matched_failures(b)
    lines = [
        f"# Run comparison: `{base.run_id}` → `{target.run_id}`",
        "",
        f"- Comparison Basis: **{basis}**",
        f"- Matched tasks: {len(matched)}",
        f"- Matched-task tokens: {matched_tokens(a)} → {matched_tokens(b)}",
        f"- Matched-task stage time (ms): {matched_elapsed(a):.1f} → {matched_elapsed(b):.1f}",
        f"- Matched-task render seconds: {matched_render(a):.2f} → {matched_render(b):.2f}",
        "",
    ]
    if not same_judge and (base.judge_model or target.judge_model):
        lines += [
            "> [!WARNING] Offline judge protocols differ or one run is ungraded; using Pipeline Pass when acceptance policies match.",
            "",
        ]
    if not comparable:
        lines += [
            "> [!WARNING] Acceptance policies differ. Fixed/Regressed are not calculated; grade both runs with one offline judge protocol.",
            "",
        ]
    if modified:
        lines += [f"> [!WARNING] Modified Tasks excluded: {', '.join(modified)}", ""]
    if a.keys() != b.keys():
        lines += [
            f"> [!WARNING] Partial task overlap: {len(a)} base tasks, {len(b)} target tasks, {len(matched)} matched.",
            "",
        ]
    if len(base.code_identities) > 1 or len(target.code_identities) > 1:
        lines += ["> [!WARNING] One or both runs contain mixed code identities.", ""]
    if comparable:

        def passed(r: TaskEvalResult) -> bool:
            return r.visual_passed is True if same_judge else r.passed

        fixed = [tid for tid in matched if not passed(a[tid]) and passed(b[tid])]
        regressed = [tid for tid in matched if passed(a[tid]) and not passed(b[tid])]
        for title, ids in (("Fixed", fixed), ("Regressed", regressed)):
            lines += [f"## {title} ({len(ids)})", ""]
            lines += [
                f"- `{tid}`: {a[tid].attribution.terminal_failure_category if a[tid].attribution else '-'} → {b[tid].attribution.terminal_failure_category if b[tid].attribution else '-'}"
                for tid in sorted(ids)
            ]
            if not ids:
                lines.append("None.")
            lines.append("")
    lines += [
        "## Failure category change",
        "",
        "| Category | Base | Target |",
        "| --- | ---: | ---: |",
    ]
    for category in sorted(set(base_failures) | set(target_failures)):
        lines.append(
            f"| {category} | {base_failures.get(category, 0)} | {target_failures.get(category, 0)} |"
        )
    if not (base_failures or target_failures):
        lines.append("| None | 0 | 0 |")
    lines += ["## Per-task status", "", "| Task | Base | Target |", "| --- | --- | --- |"]
    lines += [
        f"| {tid} | {a[tid].status} / {a[tid].visual_status} | {b[tid].status} / {b[tid].visual_status} |"
        for tid in sorted(matched)
    ]
    return "\n".join(lines) + "\n"


def render_single_variant_markdown(summary: EvalSummary) -> str:
    """Format a Markdown evaluation report for a single variant."""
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


_render_single_variant_markdown = render_single_variant_markdown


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

    def _fmt_float_delta(a: float | None, b: float | None, suffix: str = "") -> str:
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
    ]
    bench_name = next((s.benchmark_name for s in reversed(summaries) if s.benchmark_name), None)
    if bench_name:
        lines.append(f"- **Benchmark**: `{bench_name}`")
    judge_name = next((s.judge_model for s in reversed(summaries) if s.judge_model), None)
    if judge_name:
        lines.append(f"- **Visual Judge**: `{judge_name}`")
    mem_snap = next((s for s in reversed(summaries) if s.memory_frozen is not None), None)
    if mem_snap is not None:
        lines.append(
            f"- **Memory Snapshot ({mem_snap.variant.upper()})**: "
            f"frozen={mem_snap.memory_frozen}, entries_at_start={mem_snap.memory_entries_at_start}"
        )

    err_counts = [sum(1 for r in s.results if r.status == "error") for s in summaries]
    if any(c > 0 for c in err_counts):
        err_desc = ", ".join(
            f"{s.variant.upper()}={c}" for s, c in zip(summaries, err_counts) if c > 0
        )
        lines.extend(
            [
                "",
                f"> [!WARNING] Infra errors detected ({err_desc}). Failed tasks count as 0 in the locked N={last.total_tasks} denominator.",
            ]
        )
    judge_labels = [s.judge_model or "ungraded/in-loop" for s in summaries]
    if len(set(judge_labels)) > 1:
        judge_desc = ", ".join(
            f"{s.variant.upper()}=`{lbl}`" for s, lbl in zip(summaries, judge_labels)
        )
        lines.extend(
            [
                "",
                f"> [!WARNING] Mixed visual judges across variants ({judge_desc}). Run `manim-harness report --out <dir> --grade-all --judge-model <model>` for a strictly aligned comparison.",
            ]
        )

    lines.extend(
        [
            "",
            "## Unified Comparison (Denominator = N)",
            "",
            "| " + " | ".join(col_headers) + " |",
            "| --- | " + " | ".join("---:" for _ in col_headers[1:]) + " |",
        ]
    )

    def _add_metric_row(name: str, values: list[str], delta: str = "") -> None:
        row = [name, *values]
        if show_delta:
            row.append(delta)
        lines.append("| " + " | ".join(row) + " |")

    _add_metric_row(
        "Render Pass",
        [f"{c}/{t} ({r:.1%})" for c, t, r in (effective_render_pass_stats(s) for s in summaries)],
        _fmt_rate_delta(
            effective_render_pass_stats(first)[2],
            effective_render_pass_stats(last)[2],
        ),
    )
    first_vis = effective_visual_pass_stats(first)
    last_vis = effective_visual_pass_stats(last)
    _add_metric_row(
        "Visual Pass",
        [
            f"{v[0]}/{v[1]} ({v[2]:.1%})" if v is not None else "N/A"
            for v in (effective_visual_pass_stats(s) for s in summaries)
        ],
        _fmt_rate_delta(first_vis[2], last_vis[2])
        if first_vis is not None and last_vis is not None
        else "N/A",
    )

    def _fmt_ci(v: tuple[int, int, float] | None) -> str:
        if v is None or v[1] <= 0:
            return "N/A"
        lo, hi = wilson_ci(v[0], v[1])
        return f"[{lo:.1%}, {hi:.1%}]"

    _add_metric_row(
        "Visual Pass 95% CI",
        [_fmt_ci(effective_visual_pass_stats(s)) for s in summaries],
        "-",
    )
    _add_metric_row(
        "Avg Visual Score",
        [
            f"{score:.2f}" if score is not None else "N/A"
            for score in (effective_avg_visual_score(s) for s in summaries)
        ],
        _fmt_float_delta(
            effective_avg_visual_score(first),
            effective_avg_visual_score(last),
        ),
    )
    _add_metric_row(
        "Infra Errors",
        [str(c) for c in err_counts],
        _fmt_int_delta(err_counts[0], err_counts[-1]),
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

    lines.extend(
        [
            "",
            "## Internal Harness Diagnostics",
            "",
            "| " + " | ".join(col_headers) + " |",
            "| --- | " + " | ".join("---:" for _ in col_headers[1:]) + " |",
        ]
    )
    _add_metric_row(
        "Pipeline Pass@1",
        [f"{s.pass_at_1_count}/{s.total_tasks} ({s.pass_at_1_rate:.1%})" for s in summaries],
        _fmt_rate_delta(first.pass_at_1_rate, last.pass_at_1_rate),
    )
    _add_metric_row(
        "Pipeline Overall Pass",
        [f"{s.passed_count}/{s.total_tasks} ({s.pass_overall_rate:.1%})" for s in summaries],
        _fmt_rate_delta(first.pass_overall_rate, last.pass_overall_rate),
    )
    _add_metric_row(
        "Zero-Overlap Rate",
        [
            f"{s.zero_overlap_rate:.1%}" if s.zero_overlap_rate is not None else "N/A"
            for s in summaries
        ],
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
                ren_cnt = sum(
                    1
                    for r in subset
                    if (
                        r.render_passed
                        if r.render_passed is not None
                        else (bool(r.video_path) and r.status != "error")
                    )
                )
                has_vis = any(
                    r.visual_passed is not None or r.vlm_score is not None for r in subset
                )
                if has_vis:
                    vis_cnt = sum(
                        1
                        for r in subset
                        if (
                            r.visual_passed
                            if r.visual_passed is not None
                            else (r.passed if r.vlm_score is not None else False)
                        )
                    )
                    cells.append(
                        f"{vis_cnt}/{len(subset)} ({vis_cnt / len(subset):.0%}, Render {ren_cnt})"
                    )
                else:
                    cells.append(f"{ren_cnt}/{len(subset)} ({ren_cnt / len(subset):.0%} Render)")
            lines.append(f"| {diff} | " + " | ".join(cells) + " |")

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

    def _fmt_task_cell(res: TaskEvalResult | None) -> str:
        if res is None:
            return "-"
        if res.status == "error":
            return "ERR"
        render_ok = res.render_passed if res.render_passed is not None else bool(res.video_path)
        if res.visual_passed is True:
            return f"VIS_PASS (VLM {res.vlm_score})" if res.vlm_score is not None else "VIS_PASS"
        if res.visual_passed is False and render_ok:
            return (
                f"RENDER_ONLY (VLM {res.vlm_score})" if res.vlm_score is not None else "RENDER_ONLY"
            )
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
