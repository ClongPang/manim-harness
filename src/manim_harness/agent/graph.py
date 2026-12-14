"""LangGraph self-healing loop with memory, precheck, layout probe, and VLM."""

from __future__ import annotations

import json
import logging
import shutil
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from manim_harness.agent.checkpoint import SQLiteCheckpointSaver
from manim_harness.agent.llm_client import LiteLLMClient, LLMClient
from manim_harness.agent.nodes import (
    GraphRuntimeConfig,
    HarnessNodeSet,
    route_after_precheck,
    route_after_render,
    route_after_vlm,
)
from manim_harness.agent.retry_policy import StageRetryPolicy
from manim_harness.agent.state import HarnessState
from manim_harness.agent.trajectory import (
    ActiveStepTracker,
    TaskTrajectory,
    TraceStep,
    classify_failure,
    save_attempt_code,
    save_step_io,
    write_task_trajectory,
)
from manim_harness.audio.timeline import (
    NarrationSyncConfig,
    TimelineManifest,
    analyze_timeline_manifest,
    build_narration_beats_payload,
    is_complete_timeline_manifest,
    render_webvtt_from_timeline,
    stitch_audio_from_timeline,
)
from manim_harness.audio.tts import (
    NarrationPlan,
    build_narration_plan,
    format_narration_timing_prompt,
    mux_audio_video,
    render_webvtt,
    resolve_tts_voice,
    stitch_narration_audio,
)
from manim_harness.llm.gateway import gateway_call_context
from manim_harness.memory.episodic_memory import DualChannelMemoryBank
from manim_harness.memory.judge import MemoryRelevanceJudge
from manim_harness.precheck.ast_checker import ManimASTPrechecker
from manim_harness.sandbox.docker_runner import DockerSandboxRunner
from manim_harness.verify.vlm_reviewer import VLMVisualReviewer

logger = logging.getLogger(__name__)


def build_graph(
    runner: DockerSandboxRunner,
    llm_client: LLMClient,
    prechecker: ManimASTPrechecker | None = None,
    vlm_reviewer: VLMVisualReviewer | None = None,
    memory_bank: DualChannelMemoryBank | None = None,
    enable_precheck: bool = True,
    enable_layout_probe: bool = True,
    enable_vlm_review: bool = True,
    enable_memory: bool = True,
    memory_top_k_pos: int = 2,
    memory_top_k_neg: int = 3,
    memory_min_relevance: float = 0.25,
    checkpointer: BaseCheckpointSaver | None = None,
    cancel_event: threading.Event | None = None,
    freeze_memory: bool = False,
    retry_policy: StageRetryPolicy | None = None,
    narration_sync_config: NarrationSyncConfig | None = None,
    task_id: str | None = None,
    scene_id: str | None = None,
    save_io: bool = False,
    active_tracker: ActiveStepTracker | None = None,
    memory_judge: MemoryRelevanceJudge | None = None,
    memory_coarse_top_k_pos: int = 5,
    memory_coarse_top_k_neg: int = 5,
    memory_coarse_min_relevance: float = 0.05,
):
    """Compile the LangGraph self-healing state machine."""
    config = GraphRuntimeConfig(
        enable_precheck=enable_precheck,
        enable_layout_probe=enable_layout_probe,
        enable_vlm_review=enable_vlm_review,
        enable_memory=enable_memory,
        memory_top_k_pos=memory_top_k_pos,
        memory_top_k_neg=memory_top_k_neg,
        memory_min_relevance=memory_min_relevance,
        memory_coarse_top_k_pos=memory_coarse_top_k_pos,
        memory_coarse_top_k_neg=memory_coarse_top_k_neg,
        memory_coarse_min_relevance=memory_coarse_min_relevance,
        freeze_memory=freeze_memory,
        cancel_event=cancel_event,
        retry_policy=retry_policy,
        narration_sync_config=narration_sync_config,
        task_id=task_id,
        scene_id=scene_id,
        save_io=save_io,
    )
    nodes = HarnessNodeSet(
        runner=runner,
        llm_client=llm_client,
        prechecker=prechecker or ManimASTPrechecker(),
        vlm_reviewer=vlm_reviewer or VLMVisualReviewer(),
        memory_bank=memory_bank,
        memory_judge=memory_judge,
        config=config,
    )

    tracker = active_tracker if active_tracker is not None else ActiveStepTracker()

    def instrument(stage: str, fn):
        def wrapped(state: HarnessState) -> dict[str, Any]:
            attempt = (
                state.get("attempt", 0) + 1
                if stage in {"generate", "fix", "precheck", "render"}
                else state.get("attempt", 0)
            )
            tracker.start(stage, attempt, time.perf_counter())
            with gateway_call_context(
                task_id=state.get("task_id"),
                scene_id=state.get("scene_id"),
                attempt=attempt,
                stage=stage,
            ) as calls:
                try:
                    out = fn(state)
                except Exception as exc:
                    tracker.failed_step = TraceStep(
                        step_index=len(state.get("trace_steps", [])) + 1,
                        attempt=attempt,
                        stage=stage,
                        outcome="fail",
                        error_category=(
                            "cancelled" if "cancel" in str(exc).lower() else "infra_or_llm"
                        ),
                        duration_ms=round((time.perf_counter() - tracker.started_at) * 1000, 3),
                        prompt_tokens=sum(c.prompt_tokens for c in calls),
                        completion_tokens=sum(c.completion_tokens for c in calls),
                        transport_retries=sum(max(0, c.attempts - 1) for c in calls),
                        gateway_elapsed_ms=round(sum(c.elapsed_ms for c in calls), 3),
                        detail={"error": f"{type(exc).__name__}: {exc}"},
                    ).model_dump()
                    raise
            elapsed = round((time.perf_counter() - tracker.started_at) * 1000, 3)
            io_payload = out.pop("_io_payload", None)
            history = out.get("history", state.get("history", []))
            last = history[-1] if history else {}
            status = out.get("status", state.get("status", ""))
            outcome = "pass"
            category = None
            if out.pop("_budget_blocked", False):
                outcome, category = "fail", "token_budget_exceeded"
            elif stage == "precheck" and not out.get("precheck_passed", True):
                outcome, category = "fail", "ast_precheck"
            elif stage == "precheck" and out.get("precheck_warnings"):
                outcome = "warn"
            elif stage == "render" and not out.get("video_path") and status != "succeeded":
                outcome = "fail"
                category = classify_failure(
                    "render", str(out.get("last_error", "")), timed_out=bool(last.get("timed_out"))
                )
            elif stage == "vlm_review":
                if out.get("visual_status") == "ungraded":
                    outcome = "skip" if status == "succeeded" else "fail"
                    category = None if outcome == "skip" else "infra_or_llm"
                elif status != "succeeded":
                    outcome, category = "fail", "vlm_reject"
            elif (
                (stage == "memory_retrieve" and not state.get("enable_memory"))
                or (
                    stage == "distill_memory"
                    and (
                        out.pop("_distill_skipped", False)
                        or config.freeze_memory
                        or not state.get("enable_memory")
                    )
                )
                or (stage == "precheck" and not state.get("enable_precheck"))
            ):
                outcome = "skip"
            tokens_p = int(
                out.get("total_prompt_tokens", state.get("total_prompt_tokens", 0)) or 0
            ) - int(state.get("total_prompt_tokens", 0) or 0)
            tokens_c = int(
                out.get("total_completion_tokens", state.get("total_completion_tokens", 0)) or 0
            ) - int(state.get("total_completion_tokens", 0) or 0)
            layout_ms = nodes.last_layout_analyze_ms if stage == "render" else 0.0
            duration_ms = nodes.last_duration_check_ms if stage == "render" else 0.0
            step = TraceStep(
                step_index=len(state.get("trace_steps", [])) + 1,
                attempt=attempt,
                stage=stage,
                outcome=outcome,
                error_category=category,
                duration_ms=max(0.0, elapsed - layout_ms - duration_ms),
                prompt_tokens=max(0, tokens_p),
                completion_tokens=max(0, tokens_c),
                transport_retries=sum(max(0, c.attempts - 1) for c in calls),
                gateway_elapsed_ms=round(sum(c.elapsed_ms for c in calls), 3),
                detail={
                    "status": status,
                    "memory_ids": out.get("retrieved_memory_ids", []),
                    "memory_pos_hits": out.get("memory_pos_hits"),
                    "memory_neg_hits": out.get("memory_neg_hits"),
                    "memory_saved_pos": out.get("memory_saved_pos"),
                    "memory_saved_neg": out.get("memory_saved_neg"),
                    "warnings": out.get("precheck_warnings", []),
                    "vlm_score": out.get("last_vlm_score"),
                    "vlm_skipped": out.get("vlm_skipped"),
                    "vlm_passed": out.get("vlm_passed"),
                    "best_video_updated": bool(out.get("best_video_path")),
                    "error": out.get("last_error", ""),
                },
            )
            if stage == "render" and out.get("timeline_manifest"):
                missing = {
                    str(entry["beat_id"]): entry["missing_bookmarks"]
                    for entry in out["timeline_manifest"]["entries"]
                    if entry.get("missing_bookmarks")
                }
                if missing:
                    step.detail["missing_bookmarks"] = missing
            if stage == "memory_retrieve":
                step.detail.update(
                    memory_judge_status=out["memory_judge_status"],
                    memory_judge_decisions=out.pop("memory_judge_decisions", []),
                    fallback_reason=out.pop("fallback_reason", ""),
                )
                if out["memory_judge_status"] == "fallback" and step.outcome != "fail":
                    step.outcome = "fallback"
            if stage in {"generate", "fix"}:
                step.code_snapshot_path = save_attempt_code(
                    Path(state["output_dir"]), attempt, out.get("current_code", "")
                )
            if config.save_io and io_payload:
                step.io_path = save_step_io(
                    Path(state["output_dir"]), step.step_index, stage, io_payload
                )
            steps = [*state.get("trace_steps", []), step.model_dump()]
            if stage == "render" and state.get("enable_layout_probe") and out.get("video_path"):
                layout_fail = out.get("layout_passed") is False
                layout_error = str(out.get("last_error", "")) if layout_fail else ""
                steps.append(
                    TraceStep(
                        step_index=len(steps) + 1,
                        attempt=attempt,
                        stage="layout_probe",
                        outcome="fail" if layout_fail else "pass",
                        error_category=classify_failure("layout_probe", layout_error)
                        if layout_fail
                        else None,
                        duration_ms=layout_ms,
                        detail={"error": layout_error},
                    ).model_dump()
                )
            elif stage == "render" and not state.get("enable_layout_probe"):
                steps.append(
                    TraceStep(
                        step_index=len(steps) + 1,
                        attempt=attempt,
                        stage="layout_probe",
                        outcome="skip",
                    ).model_dump()
                )
            if stage == "render" and out.get("duration_failed"):
                steps.append(
                    TraceStep(
                        step_index=len(steps) + 1,
                        attempt=attempt,
                        stage="duration_check",
                        outcome="fail",
                        error_category="duration_overflow",
                        duration_ms=duration_ms,
                    ).model_dump()
                )
            elif stage == "render":
                steps.append(
                    TraceStep(
                        step_index=len(steps) + 1,
                        attempt=attempt,
                        stage="duration_check",
                        outcome="pass" if nodes.last_duration_checked else "skip",
                        duration_ms=duration_ms,
                    ).model_dump()
                )
            out["trace_steps"] = steps
            tracker.clear()
            return out

        return wrapped

    builder = StateGraph(HarnessState)
    for name, stage, fn in (
        ("retrieve_memory", "memory_retrieve", nodes.retrieve_memory),
        ("generate", "generate", nodes.generate),
        ("precheck", "precheck", nodes.precheck),
        ("render", "render", nodes.render),
        ("vlm_review", "vlm_review", nodes.vlm_review),
        ("fix", "fix", nodes.fix),
        ("distill_memory", "distill_memory", nodes.distill_memory),
    ):
        builder.add_node(name, instrument(stage, fn))

    builder.add_edge(START, "retrieve_memory")
    builder.add_conditional_edges(
        "retrieve_memory",
        lambda state: END if state.get("budget_exhausted_reason") else "generate",
        [END, "generate"],
    )
    builder.add_edge("generate", "precheck")
    builder.add_conditional_edges(
        "precheck",
        route_after_precheck,
        {"render": "render", "fix": "fix", "distill_memory": "distill_memory"},
    )
    builder.add_conditional_edges(
        "render",
        route_after_render,
        {"vlm_review": "vlm_review", "fix": "fix", "distill_memory": "distill_memory"},
    )
    builder.add_conditional_edges(
        "vlm_review",
        route_after_vlm,
        {"fix": "fix", "distill_memory": "distill_memory"},
    )
    builder.add_edge("fix", "precheck")
    builder.add_edge("distill_memory", END)

    saver = checkpointer if checkpointer is not None else MemorySaver()
    return builder.compile(checkpointer=saver)


def _restore_best_artifact(final_state: dict[str, Any], output_dir: Path) -> None:
    """Restore highest-scoring video/code if final retry regressed, then clean backup."""
    best_vp_str = final_state.get("best_video_path")
    if final_state.get("status") != "succeeded" and best_vp_str:
        final_video = final_state.get("video_path")
        best_score = final_state.get("best_vlm_score")
        last_score = final_state.get("last_vlm_score")
        regressed = (not final_video) or (
            best_score is not None and (last_score is None or best_score > last_score)
        )
        best_vp = Path(best_vp_str)
        if regressed and best_vp.is_file():
            restored_vp = output_dir / "GeneratedScene.mp4"
            shutil.copy2(best_vp, restored_vp)
            final_state["video_path"] = str(restored_vp)
            if final_state.get("best_code"):
                final_state["current_code"] = final_state["best_code"]
            if best_score is not None:
                final_state["last_vlm_score"] = best_score
            final_state["timeline_manifest"] = final_state.get("best_timeline_manifest")
            final_state["used_best_rollback"] = True
            steps = list(final_state.get("trace_steps", []))
            steps.append(
                TraceStep(
                    step_index=len(steps) + 1,
                    attempt=int(final_state.get("attempt", 0)),
                    stage="rollback_best",
                    outcome="fallback",
                    detail={"best_vlm_score": best_score},
                ).model_dump()
            )
            final_state["trace_steps"] = steps
    (output_dir / ".best_scene.mp4").unlink(missing_ok=True)


def _write_trace(
    *,
    output_dir: Path,
    final_state: dict[str, Any],
    enable_precheck: bool,
    enable_layout_probe: bool,
    enable_vlm_review: bool,
    enable_memory: bool,
    enable_narration: bool,
    narration_plan: NarrationPlan | None,
    tts_voice: str | None,
    narration_sync_mode: str | None = None,
) -> None:
    trace_payload = {
        "prompt": final_state.get("prompt"),
        "model": final_state.get("model"),
        "status": final_state.get("status"),
        "attempt": final_state.get("attempt"),
        "max_retries": final_state.get("max_retries"),
        "enable_precheck": enable_precheck,
        "enable_layout_probe": enable_layout_probe,
        "enable_vlm_review": enable_vlm_review,
        "enable_memory": enable_memory,
        "precheck_catches": final_state.get("precheck_catches", 0),
        "precheck_ms_total": final_state.get("precheck_ms_total", 0.0),
        "layout_probe_catches": final_state.get("layout_probe_catches", 0),
        "vlm_rejections": final_state.get("vlm_rejections", 0),
        "last_vlm_score": final_state.get("last_vlm_score"),
        "memory_pos_hits": final_state.get("memory_pos_hits", 0),
        "memory_neg_hits": final_state.get("memory_neg_hits", 0),
        "memory_saved_pos": final_state.get("memory_saved_pos", 0),
        "memory_saved_neg": final_state.get("memory_saved_neg", 0),
        "enable_narration": enable_narration,
        "tts_voice": narration_plan.voice if narration_plan else tts_voice,
        "narration_duration_sec": narration_plan.total_duration_sec if narration_plan else None,
        "narration_beats": len(narration_plan.beats) if narration_plan else 0,
        "narration_sync_mode": narration_sync_mode,
        "video_path": final_state.get("video_path"),
        "total_prompt_tokens": final_state.get("total_prompt_tokens"),
        "total_completion_tokens": final_state.get("total_completion_tokens"),
        "stage_failures": final_state.get("stage_failures", {}),
        "budget_exhausted_reason": final_state.get("budget_exhausted_reason", ""),
        "history": final_state.get("history", []),
    }
    (output_dir / "trace.json").write_text(
        json.dumps(trace_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def run_pipeline(
    prompt: str,
    output_dir: Path,
    runner: DockerSandboxRunner,
    llm_client: LLMClient | None = None,
    prechecker: ManimASTPrechecker | None = None,
    vlm_reviewer: VLMVisualReviewer | None = None,
    memory_bank: DualChannelMemoryBank | None = None,
    model: str = "deepseek/deepseek-chat",
    max_retries: int = 3,
    enable_precheck: bool = True,
    enable_layout_probe: bool = True,
    enable_vlm_review: bool = True,
    enable_memory: bool = True,
    memory_top_k_pos: int = 2,
    memory_top_k_neg: int = 3,
    memory_min_relevance: float = 0.25,
    thread_id: str | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    enable_narration: bool = False,
    tts_voice: str | None = None,
    narration_builder: Callable[..., NarrationPlan] | None = None,
    mux_fn: Callable[[Path, Path, Path], Path | None] | None = None,
    timeline_stitch_fn: Callable[[NarrationPlan, TimelineManifest, Path], Path | None] | None = None,
    vlm_rubric: str = "",
    style_context: str = "",
    cancel_event: threading.Event | None = None,
    freeze_memory: bool = False,
    retry_policy: StageRetryPolicy | None = None,
    narration_sync_config: NarrationSyncConfig | None = None,
    task_id: str | None = None,
    scene_id: str | None = None,
    save_io: bool = False,
    code_identity: str | None = None,
    eval_rubric: str = "",
    memory_judge: MemoryRelevanceJudge | None = None,
    memory_coarse_top_k_pos: int = 5,
    memory_coarse_top_k_neg: int = 5,
    memory_coarse_min_relevance: float = 0.05,
    checkpoint_db: Path | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Run the LangGraph self-healing loop and persist scene.py and trace.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    client = llm_client or LiteLLMClient()

    resolved_checkpoint_db: Path | None = (
        checkpoint_db
        if checkpoint_db is not None
        else (output_dir / "checkpoints.db" if resume else None)
    )
    checkpointer: SQLiteCheckpointSaver | None = (
        SQLiteCheckpointSaver(resolved_checkpoint_db)
        if resolved_checkpoint_db is not None
        else None
    )
    thread_file = output_dir / ".checkpoint_thread_id"
    if resume:
        if thread_id:
            effective_thread_id = thread_id
        elif thread_file.is_file():
            effective_thread_id = thread_file.read_text(encoding="utf-8").strip()
        else:
            raise ValueError(
                f"Cannot resume run in {output_dir}: missing {thread_file.name} and no thread_id provided."
            )
        if (
            not effective_thread_id
            or checkpointer is None
            or not checkpointer.has_checkpoint(effective_thread_id)
        ):
            raise ValueError(
                f"Cannot resume run in {output_dir}: no checkpoint found for thread_id={effective_thread_id!r}."
            )
    else:
        effective_thread_id = thread_id or uuid.uuid4().hex
        if resolved_checkpoint_db is not None:
            thread_file.write_text(effective_thread_id, encoding="utf-8")

    sync_cfg = narration_sync_config or NarrationSyncConfig()
    use_beat_timeline = sync_cfg.sync_mode == "beat_timeline"

    narration_plan: NarrationPlan | None = None
    narration_context = ""
    nar_p_toks = 0
    nar_c_toks = 0
    nar_json_path = output_dir / "narration.json"
    if enable_narration and not resume:
        voice_hint = resolve_tts_voice(prompt, voice=tts_voice)
        if on_event is not None:
            on_event({"type": "narration_started", "voice": voice_hint})
        if narration_builder is not None:
            narration_plan = narration_builder(
                prompt=prompt,
                output_dir=output_dir,
                llm_client=client,
                model=model,
                voice=tts_voice,
            )
            if resolved_checkpoint_db is not None:
                nar_json_path.write_text(narration_plan.model_dump_json(indent=2), encoding="utf-8")
        else:
            narration_plan = build_narration_plan(
                prompt=prompt,
                output_dir=output_dir,
                llm_client=client,
                model=model,
                voice=tts_voice,
                sandbox_image=runner.config.image,
                enable_bookmarks=use_beat_timeline and sync_cfg.enable_bookmarks,
                cache_dir=sync_cfg.cache_dir,
                defer_stitch=use_beat_timeline,
            )
        narration_context = format_narration_timing_prompt(
            narration_plan,
            use_beat_context=use_beat_timeline,
        )
        nar_p_toks = narration_plan.prompt_tokens
        nar_c_toks = narration_plan.completion_tokens
        if on_event is not None:
            on_event(
                {
                    "type": "narration_ready",
                    "voice": narration_plan.voice,
                    "beats": len(narration_plan.beats),
                    "total_duration_sec": narration_plan.total_duration_sec,
                }
            )

    active_tracker = ActiveStepTracker()
    graph = build_graph(
        runner=runner,
        llm_client=client,
        prechecker=prechecker,
        vlm_reviewer=vlm_reviewer,
        memory_bank=memory_bank,
        memory_judge=memory_judge,
        enable_precheck=enable_precheck,
        enable_layout_probe=enable_layout_probe,
        enable_vlm_review=enable_vlm_review,
        enable_memory=enable_memory,
        memory_top_k_pos=memory_top_k_pos,
        memory_top_k_neg=memory_top_k_neg,
        memory_min_relevance=memory_min_relevance,
        memory_coarse_top_k_pos=memory_coarse_top_k_pos,
        memory_coarse_top_k_neg=memory_coarse_top_k_neg,
        memory_coarse_min_relevance=memory_coarse_min_relevance,
        checkpointer=checkpointer,
        cancel_event=cancel_event,
        freeze_memory=freeze_memory,
        retry_policy=retry_policy,
        narration_sync_config=narration_sync_config,
        task_id=task_id,
        scene_id=scene_id,
        save_io=save_io,
        active_tracker=active_tracker,
    )

    initial_state: HarnessState = {
        "prompt": prompt,
        "model": model,
        "max_retries": max_retries,
        "attempt": 0,
        "current_code": "",
        "last_error": "",
        "video_path": None,
        "status": "pending",
        "history": [],
        "total_prompt_tokens": nar_p_toks,
        "total_completion_tokens": nar_c_toks,
        "output_dir": str(output_dir),
        "enable_precheck": enable_precheck,
        "precheck_catches": 0,
        "precheck_ms_total": 0.0,
        "precheck_passed": False,
        "enable_layout_probe": enable_layout_probe,
        "enable_vlm_review": enable_vlm_review,
        "layout_probe_catches": 0,
        "vlm_rejections": 0,
        "last_vlm_score": None,
        "layout_passed": None,
        "vlm_passed": False,
        "enable_memory": enable_memory,
        "retrieved_memory_context": "",
        "retrieved_memory_ids": [],
        "memory_judge_status": "disabled",
        "memory_pos_hits": 0,
        "memory_neg_hits": 0,
        "memory_saved_pos": 0,
        "memory_saved_neg": 0,
        "narration_context": narration_context,
        "style_context": style_context,
        "target_duration_sec": narration_plan.total_duration_sec if narration_plan else None,
        "narration_beats_payload": (
            build_narration_beats_payload(narration_plan, config=sync_cfg)
            if (narration_plan and use_beat_timeline)
            else None
        ),
        "timeline_manifest": None,
        "vlm_rubric": vlm_rubric,
        "best_code": "",
        "best_video_path": None,
        "best_vlm_score": None,
        "best_timeline_manifest": None,
        "stage_failures": {},
        "budget_exhausted_reason": "",
        "task_id": task_id,
        "scene_id": scene_id,
        "trace_steps": [],
        "used_best_rollback": False,
        "visual_status": "ungraded",
        "code_identity": code_identity,
    }

    def persist_trajectory(values: dict[str, Any]) -> None:
        trajectory = TaskTrajectory(
            task_id=task_id,
            scene_id=scene_id,
            prompt=prompt,
            eval_rubric=eval_rubric,
            model=model,
            status=str(values.get("status", "error")),
            video_path=values.get("video_path"),
            visual_status=values.get("visual_status", "ungraded"),
            code_identity=code_identity,
            attempts=int(values.get("attempt", 0) or 0),
            max_retries=max_retries,
            config_snapshot={
                "enable_precheck": enable_precheck,
                "enable_layout_probe": enable_layout_probe,
                "enable_vlm_review": enable_vlm_review,
                "enable_memory": enable_memory,
                "freeze_memory": freeze_memory,
                "memory_judge_enabled": bool(enable_memory and memory_judge is not None),
                "memory_judge_model": (
                    memory_judge.model if (enable_memory and memory_judge is not None) else None
                ),
                "budget_exhausted_reason": values.get("budget_exhausted_reason", ""),
            },
            steps=[TraceStep.model_validate(s) for s in values.get("trace_steps", [])],
        )
        write_task_trajectory(output_dir, trajectory)

    config = {"configurable": {"thread_id": effective_thread_id}}
    graph_input: HarnessState | None = initial_state
    skip_graph_exec = False
    if resume:
        saved_snapshot = graph.get_state(config)
        # Resume uses the saved beat payload and script, even without repeating --narration.
        enable_narration = saved_snapshot.values.get("target_duration_sec") is not None
        if enable_narration:
            use_beat_timeline = saved_snapshot.values.get("narration_beats_payload") is not None
            narration_plan = NarrationPlan.model_validate_json(nar_json_path.read_bytes())
        if not saved_snapshot.next:
            final_state = dict(saved_snapshot.values)
            skip_graph_exec = True
        else:
            if "vlm_review" in saved_snapshot.next:
                saved_vp = saved_snapshot.values.get("video_path")
                if not saved_vp or not Path(str(saved_vp)).is_file():
                    raise FileNotFoundError(
                        f"Cannot resume into vlm_review: rendered video missing at {saved_vp!r}."
                    )
            graph_input = None

    try:
        if not skip_graph_exec:
            if on_event is None:
                final_state = graph.invoke(graph_input, config=config)
            else:
                for update in graph.stream(graph_input, config=config, stream_mode="updates"):
                    if not isinstance(update, dict):
                        continue
                    for node_name, node_out in update.items():
                        if isinstance(node_out, dict):
                            on_event(
                                {
                                    "type": "node_update",
                                    "node": node_name,
                                    "attempt": node_out.get("attempt"),
                                    "status": node_out.get("status"),
                                    "precheck_passed": node_out.get("precheck_passed"),
                                    "layout_passed": node_out.get("layout_passed"),
                                    "vlm_passed": node_out.get("vlm_passed"),
                                    "last_vlm_score": node_out.get("last_vlm_score"),
                                    "memory_pos_hits": node_out.get("memory_pos_hits"),
                                    "memory_neg_hits": node_out.get("memory_neg_hits"),
                                    "last_error": str(node_out.get("last_error", "") or "")[:300],
                                }
                            )
                final_state = dict(graph.get_state(config).values)
    except Exception:
        try:
            failed_state = dict(graph.get_state(config).values or initial_state)
        except Exception:  # noqa: BLE001 - checkpoint access can fail after node failure
            failed_state = dict(initial_state)
        failed_state["status"] = "error"
        if active_tracker.failed_step:
            failed_state["trace_steps"] = [
                *failed_state.get("trace_steps", []),
                active_tracker.failed_step,
            ]
        try:
            persist_trajectory(failed_state)
        except Exception as persist_exc:  # noqa: BLE001 - preserve the original node failure
            logger.warning("Could not write failed task trajectory: %s", persist_exc)
        finally:
            if resolved_checkpoint_db is None:
                try:
                    (output_dir / ".best_scene.mp4").unlink(missing_ok=True)
                except OSError as cleanup_exc:
                    logger.warning("Could not clean failed task backup: %s", cleanup_exc)
        raise

    _restore_best_artifact(final_state, output_dir)

    scene_path = output_dir / "scene.py"
    scene_path.write_text(final_state.get("current_code", ""), encoding="utf-8")

    narration_sync_mode: str | None = None
    if narration_plan is not None and final_state.get("video_path"):
        raw_manifest = final_state.get("timeline_manifest")
        timeline_mp3 = None
        if use_beat_timeline and is_complete_timeline_manifest(raw_manifest, narration_plan):
            manifest = analyze_timeline_manifest(raw_manifest, narration_plan, config=sync_cfg)
            timeline_out = output_dir / "narration_timeline.mp3"
            if timeline_stitch_fn is not None:
                timeline_mp3 = timeline_stitch_fn(narration_plan, manifest, timeline_out)
            else:
                timeline_mp3 = stitch_audio_from_timeline(
                    narration_plan,
                    manifest,
                    timeline_out,
                    config=sync_cfg,
                    sandbox_image=runner.config.image,
                )

        manifest_path = output_dir / "timeline_manifest.json"
        subtitles_path = output_dir / "subtitles.vtt"
        if timeline_mp3 is not None:
            narration_sync_mode = "beat_timeline"
            chosen_audio_path = str(timeline_mp3)
            manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
            subtitles_path.write_text(
                render_webvtt_from_timeline(narration_plan, manifest), encoding="utf-8"
            )
        else:
            narration_sync_mode = "total_duration_fallback"
            chosen_audio_path = narration_plan.audio_path
            # A previous timeline mix cannot serve as the fixed-duration fallback.
            if not chosen_audio_path or (
                Path(chosen_audio_path).resolve() == (output_dir / "narration_timeline.mp3").resolve()
            ):
                fallback = stitch_narration_audio(
                    [Path(b.audio_path) for b in narration_plan.beats],
                    output_dir / "narration.mp3",
                    sandbox_image=runner.config.image,
                )
                chosen_audio_path = str(fallback) if fallback else None
            if manifest_path.exists() or not subtitles_path.exists():
                subtitles_path.write_text(render_webvtt(narration_plan.beats), encoding="utf-8")
            manifest_path.unlink(missing_ok=True)

        muxed = None
        if chosen_audio_path:
            if narration_plan.audio_path != chosen_audio_path:
                narration_plan = narration_plan.model_copy(update={"audio_path": chosen_audio_path})
                nar_json_path.write_text(narration_plan.model_dump_json(indent=2), encoding="utf-8")
            muxer = mux_fn or (
                lambda vp, ap, out: mux_audio_video(vp, ap, out, sandbox_image=runner.config.image)
            )
            muxed = muxer(
                Path(str(final_state["video_path"])),
                Path(chosen_audio_path),
                output_dir / "GeneratedScene_narrated.mp4",
            )
        if muxed is not None and muxed.is_file() and muxed.stat().st_size:
            final_state["video_path"] = str(muxed)
        elif final_state.get("status") == "succeeded":
            final_state["status"] = "error"
            final_state["last_error"] = "Narration mux failed. Only the silent video is available."
            logger.error(final_state["last_error"])

    persist_trajectory(final_state)
    _write_trace(
        output_dir=output_dir,
        final_state=final_state,
        enable_precheck=enable_precheck,
        enable_layout_probe=enable_layout_probe,
        enable_vlm_review=enable_vlm_review,
        enable_memory=enable_memory,
        enable_narration=enable_narration,
        narration_plan=narration_plan,
        tts_voice=tts_voice,
        narration_sync_mode=narration_sync_mode,
    )
    return final_state


__all__ = [
    "GraphRuntimeConfig",
    "HarnessNodeSet",
    "LLMClient",
    "LiteLLMClient",
    "StageRetryPolicy",
    "build_graph",
    "run_pipeline",
]
