"""LangGraph V0/V1/V2/V3 self-healing loop with memory, precheck, layout probe, and VLM."""

from __future__ import annotations

import json
import shutil
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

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
from manim_harness.audio.tts import (
    NarrationPlan,
    build_narration_plan,
    format_narration_timing_prompt,
    mux_audio_video,
    resolve_tts_voice,
)
from manim_harness.memory.episodic_memory import DualChannelMemoryBank
from manim_harness.precheck.ast_checker import ManimASTPrechecker
from manim_harness.sandbox.docker_runner import DockerSandboxRunner
from manim_harness.verify.vlm_reviewer import VLMVisualReviewer


def build_graph(
    runner: DockerSandboxRunner,
    llm_client: LLMClient,
    prechecker: ManimASTPrechecker | None = None,
    vlm_reviewer: VLMVisualReviewer | None = None,
    memory_bank: DualChannelMemoryBank | None = None,
    enable_precheck: bool = True,
    enable_layout_probe: bool = False,
    enable_vlm_review: bool = False,
    enable_memory: bool = False,
    memory_top_k_pos: int = 2,
    memory_top_k_neg: int = 3,
    memory_min_relevance: float = 0.25,
    checkpointer: BaseCheckpointSaver | None = None,
    cancel_event: threading.Event | None = None,
    freeze_memory: bool = False,
    retry_policy: StageRetryPolicy | None = None,
):
    """Compile the LangGraph self-healing state machine (V0, V1, V2, or V3)."""
    config = GraphRuntimeConfig(
        enable_precheck=enable_precheck,
        enable_layout_probe=enable_layout_probe,
        enable_vlm_review=enable_vlm_review,
        enable_memory=enable_memory,
        memory_top_k_pos=memory_top_k_pos,
        memory_top_k_neg=memory_top_k_neg,
        memory_min_relevance=memory_min_relevance,
        freeze_memory=freeze_memory,
        cancel_event=cancel_event,
        retry_policy=retry_policy,
    )
    nodes = HarnessNodeSet(
        runner=runner,
        llm_client=llm_client,
        prechecker=prechecker or ManimASTPrechecker(),
        vlm_reviewer=vlm_reviewer or VLMVisualReviewer(),
        memory_bank=memory_bank,
        config=config,
    )

    builder = StateGraph(HarnessState)
    builder.add_node("retrieve_memory", nodes.retrieve_memory)
    builder.add_node("generate", nodes.generate)
    builder.add_node("precheck", nodes.precheck)
    builder.add_node("render", nodes.render)
    builder.add_node("vlm_review", nodes.vlm_review)
    builder.add_node("fix", nodes.fix)
    builder.add_node("distill_memory", nodes.distill_memory)

    builder.add_edge(START, "retrieve_memory")
    builder.add_edge("retrieve_memory", "generate")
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


def build_v0_graph(
    runner: DockerSandboxRunner,
    llm_client: LLMClient,
    checkpointer: BaseCheckpointSaver | None = None,
    cancel_event: threading.Event | None = None,
    freeze_memory: bool = False,
    retry_policy: StageRetryPolicy | None = None,
):
    """Backward-compatible V0 graph (precheck, layout probe, VLM, and memory disabled)."""
    return build_graph(
        runner=runner,
        llm_client=llm_client,
        enable_precheck=False,
        enable_layout_probe=False,
        enable_vlm_review=False,
        enable_memory=False,
        checkpointer=checkpointer,
        cancel_event=cancel_event,
        freeze_memory=freeze_memory,
        retry_policy=retry_policy,
    )


def _resolve_variant(
    *,
    enable_precheck: bool,
    enable_layout_probe: bool,
    enable_vlm_review: bool,
    enable_memory: bool,
) -> str:
    if enable_memory:
        return "v3"
    if enable_layout_probe or enable_vlm_review:
        return "v2"
    if enable_precheck:
        return "v1"
    return "v0"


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
    (output_dir / ".best_scene.mp4").unlink(missing_ok=True)


def _write_trace(
    *,
    output_dir: Path,
    final_state: dict[str, Any],
    variant: str,
    enable_precheck: bool,
    enable_layout_probe: bool,
    enable_vlm_review: bool,
    enable_memory: bool,
    enable_narration: bool,
    narration_plan: NarrationPlan | None,
    tts_voice: str | None,
) -> None:
    trace_payload = {
        "variant": variant,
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
    enable_layout_probe: bool = False,
    enable_vlm_review: bool = False,
    enable_memory: bool = False,
    memory_top_k_pos: int = 2,
    memory_top_k_neg: int = 3,
    memory_min_relevance: float = 0.25,
    thread_id: str | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    enable_narration: bool = False,
    tts_voice: str | None = None,
    narration_builder: Callable[..., NarrationPlan] | None = None,
    mux_fn: Callable[[Path, Path, Path], Path | None] | None = None,
    vlm_rubric: str = "",
    cancel_event: threading.Event | None = None,
    freeze_memory: bool = False,
    retry_policy: StageRetryPolicy | None = None,
) -> dict[str, Any]:
    """Run the LangGraph self-healing loop and persist scene.py and trace.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    client = llm_client or LiteLLMClient()

    narration_plan: NarrationPlan | None = None
    narration_context = ""
    nar_p_toks = 0
    nar_c_toks = 0
    if enable_narration:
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
        else:
            narration_plan = build_narration_plan(
                prompt=prompt,
                output_dir=output_dir,
                llm_client=client,
                model=model,
                voice=tts_voice,
                sandbox_image=runner.config.image,
            )
        narration_context = format_narration_timing_prompt(narration_plan)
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

    graph = build_graph(
        runner=runner,
        llm_client=client,
        prechecker=prechecker,
        vlm_reviewer=vlm_reviewer,
        memory_bank=memory_bank,
        enable_precheck=enable_precheck,
        enable_layout_probe=enable_layout_probe,
        enable_vlm_review=enable_vlm_review,
        enable_memory=enable_memory,
        memory_top_k_pos=memory_top_k_pos,
        memory_top_k_neg=memory_top_k_neg,
        memory_min_relevance=memory_min_relevance,
        cancel_event=cancel_event,
        freeze_memory=freeze_memory,
        retry_policy=retry_policy,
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
        "memory_pos_hits": 0,
        "memory_neg_hits": 0,
        "memory_saved_pos": 0,
        "memory_saved_neg": 0,
        "narration_context": narration_context,
        "target_duration_sec": narration_plan.total_duration_sec if narration_plan else None,
        "vlm_rubric": vlm_rubric,
        "best_code": "",
        "best_video_path": None,
        "best_vlm_score": None,
        "stage_failures": {},
        "budget_exhausted_reason": "",
    }

    config = {"configurable": {"thread_id": thread_id or uuid.uuid4().hex}}
    if on_event is None:
        final_state: dict[str, Any] = graph.invoke(initial_state, config=config)
    else:
        for update in graph.stream(initial_state, config=config, stream_mode="updates"):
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

    _restore_best_artifact(final_state, output_dir)

    scene_path = output_dir / "scene.py"
    scene_path.write_text(final_state.get("current_code", ""), encoding="utf-8")

    if (
        narration_plan is not None
        and final_state.get("video_path")
        and narration_plan.audio_path
    ):
        muxer = mux_fn or (
            lambda vp, ap, out: mux_audio_video(
                vp, ap, out, sandbox_image=runner.config.image
            )
        )
        muxed = muxer(
            Path(str(final_state["video_path"])),
            Path(narration_plan.audio_path),
            output_dir / "GeneratedScene_narrated.mp4",
        )
        if muxed is not None and muxed.exists():
            final_state["video_path"] = str(muxed)

    variant = _resolve_variant(
        enable_precheck=enable_precheck,
        enable_layout_probe=enable_layout_probe,
        enable_vlm_review=enable_vlm_review,
        enable_memory=enable_memory,
    )
    _write_trace(
        output_dir=output_dir,
        final_state=final_state,
        variant=variant,
        enable_precheck=enable_precheck,
        enable_layout_probe=enable_layout_probe,
        enable_vlm_review=enable_vlm_review,
        enable_memory=enable_memory,
        enable_narration=enable_narration,
        narration_plan=narration_plan,
        tts_voice=tts_voice,
    )
    return final_state


def run_v0_pipeline(
    prompt: str,
    output_dir: Path,
    runner: DockerSandboxRunner,
    llm_client: LLMClient | None = None,
    model: str = "deepseek/deepseek-chat",
    max_retries: int = 3,
    thread_id: str | None = None,
) -> dict[str, Any]:
    """Backward-compatible V0 pipeline wrapper (all enhancements disabled)."""
    return run_pipeline(
        prompt=prompt,
        output_dir=output_dir,
        runner=runner,
        llm_client=llm_client,
        model=model,
        max_retries=max_retries,
        enable_precheck=False,
        enable_layout_probe=False,
        enable_vlm_review=False,
        enable_memory=False,
        thread_id=thread_id,
    )


__all__ = [
    "GraphRuntimeConfig",
    "HarnessNodeSet",
    "LLMClient",
    "LiteLLMClient",
    "StageRetryPolicy",
    "build_graph",
    "build_v0_graph",
    "run_pipeline",
    "run_v0_pipeline",
]
