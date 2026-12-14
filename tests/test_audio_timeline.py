"""Tests for Beat-Timeline audio narration synchronization and manifest assembly."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from manim_harness.agent.graph import run_pipeline
from manim_harness.audio.timeline import (
    BeatTimelineEntry,
    NarrationSyncConfig,
    TimelineManifest,
    analyze_timeline_manifest,
    build_combined_wrapper_source,
    build_narration_beats_payload,
    build_narration_hook_source,
    build_timeline_ffmpeg_filter,
    render_webvtt_from_timeline,
)
from manim_harness.audio.tts import NarrationBeat, NarrationPlan
from manim_harness.precheck.ast_checker import ManimASTPrechecker
from manim_harness.sandbox.docker_runner import SandboxResult


def _sample_plan(tmp_path: Path) -> NarrationPlan:
    return NarrationPlan(
        voice="en-US-AriaNeural",
        beats=[
            NarrationBeat(
                index=1,
                text="First draw the axes.",
                visual_cue="Create Axes",
                audio_path=str(tmp_path / "beat_01.mp3"),
                audio_duration_sec=2.0,
                target_run_time=1.5,
                target_wait_time=0.9,
                total_sec=2.4,
            ),
            NarrationBeat(
                index=2,
                text="Now plot the curve.",
                visual_cue="Plot parabola",
                audio_path=str(tmp_path / "beat_02.mp3"),
                audio_duration_sec=1.5,
                target_run_time=1.1,
                target_wait_time=0.75,
                total_sec=1.85,
            ),
            NarrationBeat(
                index=3,
                text="Finally highlight the minimum.",
                visual_cue="Highlight dot",
                audio_path=str(tmp_path / "beat_03.mp3"),
                audio_duration_sec=1.0,
                target_run_time=0.7,
                target_wait_time=0.65,
                total_sec=1.35,
            ),
        ],
        audio_path=str(tmp_path / "narration.mp3"),
        total_duration_sec=5.6,
    )


def test_narration_hook_runtime_padding_and_overflow(tmp_path: Path, monkeypatch) -> None:
    beats_json = tmp_path / "narration_beats.json"
    manifest_json = tmp_path / "timeline_manifest.json"
    plan = _sample_plan(tmp_path)
    plan.beats[1].bookmarks = {"curve": 0.8}
    payload = build_narration_beats_payload(plan)
    assert payload["beats"]["2"] == {"audio_duration_sec": 1.5, "bookmarks": {"curve": 0.8}}
    beats_json.write_text(json.dumps(payload), encoding="utf-8")

    class FakeRenderer:
        def __init__(self) -> None:
            self.time = 0.0

    class FakeScene:
        def __init__(self) -> None:
            self.renderer = FakeRenderer()
            self.waits: list[float] = []

        def play(self, dur: float) -> None:
            self.renderer.time += dur

        def wait(self, dur: float) -> None:
            self.waits.append(dur)
            self.renderer.time += dur

        def tear_down(self) -> None:
            pass

    fake_manim = types.SimpleNamespace(Scene=FakeScene)
    monkeypatch.setitem(sys.modules, "manim", fake_manim)

    ns: dict = {}
    hook_src = "import manim\n" + build_narration_hook_source()
    hook_src = hook_src.replace('"/work/narration_beats.json"', repr(str(beats_json)))
    hook_src = hook_src.replace('"/work/timeline_manifest.json"', repr(str(manifest_json)))
    exec(compile(hook_src, "<narration_hook>", "exec"), ns)  # noqa: S102

    scene = FakeScene()
    # Beat 1: audio=2.0 + lead_in=0.10 + tail_pad=0.35 = 2.45s required; play 1.0s -> auto wait 1.45s
    with scene.narration_beat(1):
        scene.play(1.0)
    # Beat 2: audio=1.5 + 0.45 = 1.95s required; play 3.0s -> no wait, overflow 1.05s
    with scene.narration_beat(2) as tracker:
        assert tracker.duration == 1.5
        assert tracker.elapsed == 0.0
        assert tracker.get_remaining_duration() == 1.6
        assert tracker.time_until_bookmark("missing") == 0.5
        assert tracker.time_until_bookmark("curve") == 0.9
        scene.play(0.4)
        assert tracker.time_until_bookmark("curve") == 0.5
        scene.play(2.6)
        assert tracker.get_remaining_duration() == 0.1
        assert tracker.time_until_bookmark("curve") == 0.1
        assert tracker.time_until_bookmark("missing") == 0.1
        assert tracker.missing_bookmarks == ["missing"]
    # Beat 3: audio=1.0 + 0.45 = 1.45s required; play 0.5s -> auto wait 0.95s
    with scene.narration_beat(3) as tracker:
        scene.play(0.5)
        assert tracker.elapsed == 0.5
        assert tracker.get_remaining_duration() == 0.6
    # Beat 4 (missing in beats JSON -> audio=0, no wait; also test sub-0.05 epsilon guard)
    with scene.narration_beat(1):
        # Play 2.42s when required is 2.45s -> diff 0.03 < 0.05 -> must NOT call wait(0.03)
        scene.play(2.42)
    scene.play(0.8)  # Legacy outro outside the last narration block.
    scene.tear_down()

    assert scene.waits == [1.45, 0.95]
    raw = json.loads(manifest_json.read_text(encoding="utf-8"))
    assert raw["sync_mode"] == "beat_timeline"
    entries = raw["entries"]
    assert len(entries) == 4
    assert raw["total_video_sec"] == round(entries[-1]["video_end_sec"] + 0.8, 3)
    # analyze_timeline_manifest deduplicates duplicate beat_id entries
    assert len(analyze_timeline_manifest(raw, plan).entries) == 3
    assert analyze_timeline_manifest(raw, plan).entries[1].missing_bookmarks == ["missing"]

    # Beat 1: 0.0 -> 2.45, audio at [0.10, 2.10]
    assert entries[0]["video_start_sec"] == 0.0
    assert entries[0]["video_end_sec"] == 2.45
    assert entries[0]["audio_start_sec"] == 0.1
    assert entries[0]["wait_padded_sec"] == 1.45

    # Beat 2: 2.45 -> 5.45, audio at [2.55, 4.05], overflow=1.05
    assert entries[1]["video_start_sec"] == 2.45
    assert entries[1]["video_end_sec"] == 5.45
    assert entries[1]["overflow_sec"] == 1.05

    # Beat 3 shifted forward cleanly after Beat 2's overflow
    assert entries[2]["video_start_sec"] == 5.45
    assert entries[2]["audio_start_sec"] == 5.55
    assert entries[2]["audio_end_sec"] == 6.55


def test_combined_wrapper_compiles_for_all_modes() -> None:
    for probe, nar in ((True, False), (False, True), (True, True)):
        src = build_combined_wrapper_source(
            "DemoScene",
            enable_layout_probe=probe,
            enable_narration_timeline=nar,
        )
        compile(src, f"<wrapper_{probe}_{nar}>", "exec")


def test_manifest_analysis_webvtt_and_ffmpeg_filter(tmp_path: Path) -> None:
    plan = _sample_plan(tmp_path)
    raw = {
        "sync_mode": "beat_timeline",
        "total_video_sec": 12.0,
        "entries": [
            {
                "beat_id": 1,
                "video_start_sec": 0.0,
                "video_end_sec": 2.45,
                "audio_start_sec": 0.10,
                "audio_end_sec": 2.10,
                "audio_duration_sec": 2.0,
                "wait_padded_sec": 1.45,
                "overflow_sec": 0.0,
            },
            {
                "beat_id": 2,
                "video_start_sec": 2.45,
                "video_end_sec": 9.45,
                "audio_start_sec": 2.55,
                "audio_end_sec": 4.05,
                "audio_duration_sec": 1.5,
                "wait_padded_sec": 0.0,
                "overflow_sec": 5.05,
            },
        ],
    }
    cfg = NarrationSyncConfig(max_overflow_sec=4.0, max_overflow_ratio=1.8)
    manifest = analyze_timeline_manifest(raw, plan, config=cfg)
    assert len(manifest.overflow_warnings) == 1
    assert "Beat 2" in manifest.overflow_warnings[0]

    vtt = render_webvtt_from_timeline(plan, manifest)
    assert "00:00:00.100 --> 00:00:02.100" in vtt
    assert "00:00:02.550 --> 00:00:04.050" in vtt
    assert "First draw the axes." in vtt
    assert "Now plot the curve." in vtt

    inputs, flt = build_timeline_ffmpeg_filter(plan, manifest, config=cfg)
    assert len(inputs) == 2
    assert "adelay=100|100" in flt
    assert "adelay=2550|2550" in flt
    assert "amix=inputs=2:duration=longest:normalize=0[outa]" in flt


def test_tracker_precheck() -> None:
    result = ManimASTPrechecker().check("""
from manim import *
class Example(Scene):
    def construct(self):
        with self.narration_beat(1) as tracker:
            dot = Dot()
            self.play(FadeIn(dot), run_time=tracker.duration * 0.2)
            self.play(dot.animate.shift(RIGHT), run_time=tracker.time_until_bookmark("stop"))
            self.play(FadeOut(dot), run_time=tracker.get_remaining_duration())
""")
    assert result.passed and not result.warnings


def test_run_pipeline_beat_timeline_and_fallback(tmp_path: Path, monkeypatch) -> None:
    clean_code = """```python
from manim import *
class DemoScene(Scene):
    def construct(self):
        with self.narration_beat(1):
            self.play(Create(Circle()))
```"""

    class FakeLLM:
        def complete(self, messages: list[dict[str, str]], model: str) -> tuple[str, int, int]:
            return clean_code, 50, 20

    audio_mp3 = tmp_path / "narration.mp3"
    audio_mp3.write_bytes(b"mp3")

    def fake_builder(**kwargs) -> NarrationPlan:
        return NarrationPlan(
            voice="en-US-AriaNeural",
            beats=[
                NarrationBeat(
                    index=1,
                    text="Draw a circle.",
                    visual_cue="Create Circle",
                    audio_path=str(audio_mp3),
                    audio_duration_sec=2.0,
                    target_run_time=1.5,
                    target_wait_time=0.9,
                    total_sec=2.4,
                )
            ],
            audio_path=str(audio_mp3),
            total_duration_sec=2.4,
            prompt_tokens=10,
            completion_tokens=10,
        )

    # Case 1: beat_timeline manifest emitted by sandbox
    dir_tl = tmp_path / "tl"
    dir_tl.mkdir()
    vid_tl = dir_tl / "DemoScene.mp4"
    vid_tl.write_bytes(b"mp4")
    runner_tl = MagicMock()
    runner_tl.config.image = "manim-harness-sandbox:latest"
    runner_tl.run.return_value = SandboxResult(
        success=True,
        exit_code=0,
        video_path=vid_tl,
        duration_seconds=1.0,
        timeline_manifest=TimelineManifest(
            total_video_sec=2.45,
            entries=[
                BeatTimelineEntry(
                    beat_id=1,
                    video_start_sec=0.0,
                    video_end_sec=2.45,
                    audio_start_sec=0.10,
                    audio_end_sec=2.10,
                    audio_duration_sec=2.0,
                    wait_padded_sec=1.45,
                    missing_bookmarks=["typo"],
                )
            ],
        ).model_dump(),
    )

    mixed = dir_tl / "narration_timeline.mp3"
    mixed.write_bytes(b"beat-aligned audio")
    stitch = MagicMock(return_value=mixed)
    monkeypatch.setattr("manim_harness.agent.graph.stitch_audio_from_timeline", stitch)
    state_tl = run_pipeline(
        prompt="Draw a circle",
        output_dir=dir_tl,
        runner=runner_tl,
        llm_client=FakeLLM(),
        enable_precheck=True,
        enable_layout_probe=False,
        enable_narration=True,
        narration_builder=fake_builder,
        mux_fn=lambda vp, ap, out: (out.write_bytes(ap.read_bytes()), out)[1],
    )
    assert state_tl["status"] == "succeeded"
    stitch.assert_called_once()
    assert Path(state_tl["video_path"]).read_bytes() == mixed.read_bytes()
    assert (dir_tl / "timeline_manifest.json").is_file()
    assert "00:00:00.100 --> 00:00:02.100" in (dir_tl / "subtitles.vtt").read_text(encoding="utf-8")
    trace_tl = json.loads((dir_tl / "trace.json").read_text(encoding="utf-8"))
    assert trace_tl["narration_sync_mode"] == "beat_timeline"
    trajectory = json.loads((dir_tl / "trajectory.json").read_text())
    assert trajectory["video_path"] == trace_tl["video_path"] == state_tl["video_path"]
    render = next(step for step in trajectory["steps"] if step["stage"] == "render")
    assert render["detail"]["missing_bookmarks"] == {"1": ["typo"]}
    assert "narration_beats" in runner_tl.run.call_args.kwargs

    # Case 2: fallback when LLM omitted narration_beat (no timeline_manifest emitted)
    dir_fb = tmp_path / "fb"
    dir_fb.mkdir()
    vid_fb = dir_fb / "DemoScene.mp4"
    vid_fb.write_bytes(b"mp4")
    runner_fb = MagicMock()
    runner_fb.config.image = "manim-harness-sandbox:latest"
    runner_fb.run.return_value = SandboxResult(
        success=True,
        exit_code=0,
        video_path=vid_fb,
        duration_seconds=1.0,
        timeline_manifest=None,
    )
    state_fb = run_pipeline(
        prompt="Draw a circle",
        output_dir=dir_fb,
        runner=runner_fb,
        llm_client=FakeLLM(),
        enable_precheck=True,
        enable_layout_probe=False,
        enable_narration=True,
        narration_builder=fake_builder,
        mux_fn=lambda vp, ap, out: (out.write_bytes(b"muxed"), out)[1],
    )
    assert state_fb["status"] == "succeeded"
    trace_fb = json.loads((dir_fb / "trace.json").read_text(encoding="utf-8"))
    assert trace_fb["narration_sync_mode"] == "total_duration_fallback"


def test_partial_manifest_falls_back_and_overflow_policy_retry_and_best_restore(
    tmp_path: Path, monkeypatch,
) -> None:
    from manim_harness.pipeline.multi_scene import SceneRunResult, merge_scene_subtitles
    from manim_harness.verify.layout_probe import LayoutProbeResult
    from manim_harness.verify.vlm_reviewer import VLMReviewResult

    clean_code = """```python
from manim import *
class DemoScene(Scene):
    def construct(self):
        self.play(Create(Circle()))
```"""

    class FakeLLM:
        def complete(self, messages: list[dict[str, str]], model: str) -> tuple[str, int, int]:
            return clean_code, 30, 10

    plan_2beats = _sample_plan(tmp_path)
    plan_2beats = NarrationPlan(
        voice=plan_2beats.voice,
        beats=plan_2beats.beats[:2],
        audio_path=str(tmp_path / "narration.mp3"),
        total_duration_sec=4.25,
    )
    (tmp_path / "narration.mp3").write_bytes(b"mp3")

    # 1) Partial manifest (only beat 1 of 2) must fall back to total_duration_fallback
    dir_part = tmp_path / "partial"
    dir_part.mkdir()
    vid_part = dir_part / "DemoScene.mp4"
    vid_part.write_bytes(b"mp4")
    runner_part = MagicMock()
    runner_part.config.image = "manim-harness-sandbox:latest"
    runner_part.run.return_value = SandboxResult(
        success=True,
        exit_code=0,
        video_path=vid_part,
        duration_seconds=1.0,
        timeline_manifest={
            "sync_mode": "beat_timeline",
            "total_video_sec": 2.45,
            "entries": [
                {
                    "beat_id": 1,
                    "video_start_sec": 0.0,
                    "video_end_sec": 2.45,
                    "audio_start_sec": 0.10,
                    "audio_end_sec": 2.10,
                    "audio_duration_sec": 2.0,
                }
            ],
        },
    )
    state_part = run_pipeline(
        prompt="Draw",
        output_dir=dir_part,
        runner=runner_part,
        llm_client=FakeLLM(),
        enable_precheck=True,
        enable_layout_probe=False,
        enable_narration=True,
        narration_builder=lambda **kw: plan_2beats,
        mux_fn=lambda vp, ap, out: (out.write_bytes(b"muxed"), out)[1],
    )
    assert state_part["status"] == "succeeded"
    trace_part = json.loads((dir_part / "trace.json").read_text(encoding="utf-8"))
    assert trace_part["narration_sync_mode"] == "total_duration_fallback"
    assert not (dir_part / "timeline_manifest.json").exists()

    # 2) overflow_policy="retry" triggers duration_mismatch retry and recovers;
    #    plus best_timeline_manifest is restored when later VLM retry regresses!
    dir_ov = tmp_path / "overflow_retry"
    dir_ov.mkdir()
    vid_ov = dir_ov / "DemoScene.mp4"
    vid_ov.write_bytes(b"mp4-v1")
    runner_ov = MagicMock()
    runner_ov.config.image = "manim-harness-sandbox:latest"
    good_manifest = {
        "sync_mode": "beat_timeline",
        "total_video_sec": 4.4,
        "entries": [
            {
                "beat_id": 1,
                "video_start_sec": 0.0,
                "video_end_sec": 2.45,
                "audio_start_sec": 0.10,
                "audio_end_sec": 2.10,
                "audio_duration_sec": 2.0,
                "overflow_sec": 0.0,
            },
            {
                "beat_id": 2,
                "video_start_sec": 2.45,
                "video_end_sec": 4.40,
                "audio_start_sec": 2.55,
                "audio_end_sec": 4.05,
                "audio_duration_sec": 1.5,
                "overflow_sec": 0.0,
            },
        ],
    }
    runner_ov.run.side_effect = [
        SandboxResult(
            success=True,
            exit_code=0,
            video_path=vid_ov,
            duration_seconds=1.0,
            layout_probe=LayoutProbeResult(passed=True, frames_checked=1, violations=[]),
            timeline_manifest={
                "sync_mode": "beat_timeline",
                "total_video_sec": 10.0,
                "entries": [
                    {
                        "beat_id": 1,
                        "video_start_sec": 0.0,
                        "video_end_sec": 8.0,
                        "audio_start_sec": 0.10,
                        "audio_end_sec": 2.10,
                        "audio_duration_sec": 2.0,
                        "overflow_sec": 5.55,
                    },
                    good_manifest["entries"][1],
                ],
            },
        ),
        SandboxResult(
            success=True,
            exit_code=0,
            video_path=vid_ov,
            duration_seconds=1.0,
            layout_probe=LayoutProbeResult(passed=True, frames_checked=1, violations=[]),
            timeline_manifest=good_manifest,
        ),
        SandboxResult(
            success=False,
            exit_code=1,
            error_summary="RuntimeError: regression",
            duration_seconds=0.5,
        ),
    ]
    vlm_ov = MagicMock()
    vlm_ov.review.return_value = VLMReviewResult(
        passed=False,
        score=6,
        issues=["Minor"],
        formatted_feedback="VLM 6/10",
    )
    mixed = dir_ov / "narration_timeline.mp3"
    mixed.write_bytes(b"mixed")
    stitch = MagicMock(return_value=mixed)
    monkeypatch.setattr("manim_harness.agent.graph.stitch_audio_from_timeline", stitch)
    state_ov = run_pipeline(
        prompt="Draw",
        output_dir=dir_ov,
        runner=runner_ov,
        llm_client=FakeLLM(),
        vlm_reviewer=vlm_ov,
        max_retries=3,
        enable_precheck=True,
        enable_layout_probe=True,
        enable_vlm_review=True,
        enable_narration=True,
        narration_builder=lambda **kw: plan_2beats,
        narration_sync_config=NarrationSyncConfig(overflow_policy="retry", max_overflow_sec=2.0),
        mux_fn=lambda vp, ap, out: (out.write_bytes(b"muxed"), out)[1],
    )
    assert state_ov["status"] == "failed_max_retries"
    assert state_ov["timeline_manifest"] == good_manifest
    stitch.assert_called_once()
    assert stitch.call_args.args[1].total_video_sec == good_manifest["total_video_sec"]
    assert (dir_ov / "timeline_manifest.json").is_file()

    # 3) merge_scene_subtitles uses scene_1/timeline_manifest.json real timestamps
    ms_dir = tmp_path / "multi_sub"
    s1_dir = ms_dir / "scene_1"
    s1_dir.mkdir(parents=True)
    (s1_dir / "narration.json").write_text(plan_2beats.model_dump_json(), encoding="utf-8")
    shifted_manifest = TimelineManifest(
        total_video_sec=7.0,
        entries=[
            BeatTimelineEntry(
                beat_id=1,
                video_start_sec=0.0,
                video_end_sec=3.0,
                audio_start_sec=0.10,
                audio_end_sec=2.10,
                audio_duration_sec=2.0,
            ),
            BeatTimelineEntry(
                beat_id=2,
                video_start_sec=3.0,
                video_end_sec=7.0,
                audio_start_sec=3.10,
                audio_end_sec=4.60,
                audio_duration_sec=1.5,
            ),
        ],
    )
    (s1_dir / "timeline_manifest.json").write_text(
        shifted_manifest.model_dump_json(),
        encoding="utf-8",
    )
    out_vtt = ms_dir / "subtitles.vtt"
    merged = merge_scene_subtitles(
        [SceneRunResult(index=1, title="S1", prompt="p", status="succeeded", attempts=1)],
        ms_dir,
        out_vtt,
    )
    assert merged == out_vtt
    vtt_content = out_vtt.read_text(encoding="utf-8")
    assert "00:00:03.100 --> 00:00:04.600" in vtt_content


def test_sync_mode_fallback_stitch_failure_cue_order_and_stale_clear(
    tmp_path: Path,
    monkeypatch,
) -> None:
    plan = _sample_plan(tmp_path)

    # 1) Out-of-order beat_ids sort monotonically by audio_start_sec
    ooo_manifest = TimelineManifest(
        total_video_sec=5.0,
        entries=[
            BeatTimelineEntry(
                beat_id=2,
                video_start_sec=0.0,
                video_end_sec=2.0,
                audio_start_sec=0.10,
                audio_end_sec=1.60,
                audio_duration_sec=1.5,
            ),
            BeatTimelineEntry(
                beat_id=1,
                video_start_sec=2.0,
                video_end_sec=4.5,
                audio_start_sec=2.10,
                audio_end_sec=4.10,
                audio_duration_sec=2.0,
            ),
        ],
    )
    vtt_ooo = render_webvtt_from_timeline(plan, ooo_manifest)
    assert vtt_ooo.index("00:00:00.100") < vtt_ooo.index("00:00:02.100")

    # 2) sync_mode="total_duration_fallback" omits narration_beat from prompt and runner.run
    clean_code = """```python
from manim import *
class DemoScene(Scene):
    def construct(self):
        self.play(Create(Circle()))
```"""

    class CapturingLLM:
        def __init__(self) -> None:
            self.prompts: list[str] = []

        def complete(self, messages: list[dict[str, str]], model: str) -> tuple[str, int, int]:
            self.prompts.append(messages[1]["content"])
            return clean_code, 20, 10

    llm_fb = CapturingLLM()
    dir_mode = tmp_path / "mode_fb"
    dir_mode.mkdir()
    vid_mode = dir_mode / "DemoScene.mp4"
    vid_mode.write_bytes(b"mp4")
    (tmp_path / "narration.mp3").write_bytes(b"mp3")
    runner_mode = MagicMock()
    runner_mode.config.image = "manim-harness-sandbox:latest"
    runner_mode.run.return_value = SandboxResult(
        success=True,
        exit_code=0,
        video_path=vid_mode,
        duration_seconds=1.0,
    )
    state_mode = run_pipeline(
        prompt="Draw",
        output_dir=dir_mode,
        runner=runner_mode,
        llm_client=llm_fb,
        enable_precheck=True,
        enable_layout_probe=False,
        enable_narration=True,
        narration_builder=lambda **kw: NarrationPlan(
            voice="en-US-AriaNeural",
            beats=plan.beats[:1],
            audio_path=str(tmp_path / "narration.mp3"),
            total_duration_sec=2.4,
        ),
        narration_sync_config=NarrationSyncConfig(sync_mode="total_duration_fallback"),
        mux_fn=lambda vp, ap, out: (out.write_bytes(b"muxed"), out)[1],
    )
    assert state_mode["status"] == "succeeded"
    assert "narration_beat" not in llm_fb.prompts[0]
    assert "narration_beats" not in runner_mode.run.call_args.kwargs

    # 3) stitch_audio_from_timeline returning None keeps subtitles in total_duration_fallback
    #    and muxes original narration.mp3 instead of desynchronizing audio & subtitles.
    import manim_harness.agent.graph as graph_mod

    dir_st = tmp_path / "stitch_fail"
    dir_st.mkdir()
    vid_st = dir_st / "DemoScene.mp4"
    vid_st.write_bytes(b"mp4")
    (dir_st / "subtitles.vtt").write_text("WEBVTT\n\nORIG\n", encoding="utf-8")
    runner_st = MagicMock()
    runner_st.config.image = "manim-harness-sandbox:latest"
    runner_st.run.return_value = SandboxResult(
        success=True,
        exit_code=0,
        video_path=vid_st,
        duration_seconds=1.0,
        timeline_manifest={
            "sync_mode": "beat_timeline",
            "total_video_sec": 2.45,
            "entries": [
                {
                    "beat_id": 1,
                    "video_start_sec": 0.0,
                    "video_end_sec": 2.45,
                    "audio_start_sec": 0.10,
                    "audio_end_sec": 2.10,
                    "audio_duration_sec": 2.0,
                }
            ],
        },
    )
    monkeypatch.setattr(graph_mod, "stitch_audio_from_timeline", lambda *a, **kw: None)
    mux_called_with: list[tuple[Path, Path]] = []
    monkeypatch.setattr(
        graph_mod,
        "mux_audio_video",
        lambda vp, ap, out, sandbox_image="": (
            mux_called_with.append((vp, ap)),
            out.write_bytes(b"m"),
            out,
        )[2],
    )
    run_pipeline(
        prompt="Draw",
        output_dir=dir_st,
        runner=runner_st,
        llm_client=CapturingLLM(),
        enable_precheck=True,
        enable_layout_probe=False,
        enable_narration=True,
        narration_builder=lambda **kw: NarrationPlan(
            voice="en-US-AriaNeural",
            beats=plan.beats[:1],
            audio_path=str(tmp_path / "narration.mp3"),
            total_duration_sec=2.4,
        ),
    )
    trace_st = json.loads((dir_st / "trace.json").read_text(encoding="utf-8"))
    assert trace_st["narration_sync_mode"] == "total_duration_fallback"
    assert not (dir_st / "timeline_manifest.json").exists()
    assert (dir_st / "subtitles.vtt").read_text(encoding="utf-8") == "WEBVTT\n\nORIG\n"
    assert mux_called_with and mux_called_with[0][1] == tmp_path / "narration.mp3"

    # 4) Render failure clears stale timeline_manifest from earlier attempt
    from manim_harness.verify.vlm_reviewer import VLMReviewResult

    dir_cl = tmp_path / "clear_stale"
    dir_cl.mkdir()
    vid_cl = dir_cl / "DemoScene.mp4"
    vid_cl.write_bytes(b"mp4")
    runner_cl = MagicMock()
    runner_cl.config.image = "manim-harness-sandbox:latest"
    runner_cl.run.side_effect = [
        SandboxResult(
            success=True,
            exit_code=0,
            video_path=vid_cl,
            duration_seconds=1.0,
            timeline_manifest={
                "sync_mode": "beat_timeline",
                "total_video_sec": 2.45,
                "entries": [
                    {
                        "beat_id": 1,
                        "video_start_sec": 0.0,
                        "video_end_sec": 2.45,
                        "audio_start_sec": 0.10,
                        "audio_end_sec": 2.10,
                        "audio_duration_sec": 2.0,
                    }
                ],
            },
        ),
        SandboxResult(
            success=False,
            exit_code=1,
            error_summary="RuntimeError: boom",
            duration_seconds=0.5,
        ),
    ]
    vlm_cl = MagicMock()
    vlm_cl.review.return_value = VLMReviewResult(
        passed=False,
        score=5,
        issues=["bad"],
        formatted_feedback="bad",
    )
    state_cl = run_pipeline(
        prompt="Draw",
        output_dir=dir_cl,
        runner=runner_cl,
        llm_client=CapturingLLM(),
        vlm_reviewer=vlm_cl,
        max_retries=2,
        enable_precheck=True,
        enable_layout_probe=False,
        enable_vlm_review=True,
        enable_narration=True,
        narration_builder=lambda **kw: NarrationPlan(
            voice="en-US-AriaNeural",
            beats=plan.beats[:1],
            audio_path=str(tmp_path / "narration.mp3"),
            total_duration_sec=2.4,
        ),
        mux_fn=lambda vp, ap, out: (out.write_bytes(b"muxed"), out)[1],
    )
    # Best-of-attempts restored attempt 1's manifest, while attempt 2's render crash cleared stale state before restore
    assert state_cl["status"] == "failed_max_retries"
    assert state_cl["timeline_manifest"] is not None
    assert state_cl["timeline_manifest"]["total_video_sec"] == 2.45


def test_restore_clears_manifest_settings_and_multiscene_offset(tmp_path: Path) -> None:
    from manim_harness.agent.graph import _restore_best_artifact
    from manim_harness.config import Settings
    from manim_harness.pipeline.multi_scene import SceneRunResult, merge_scene_subtitles

    # 1) _restore_best_artifact clears timeline_manifest when best attempt had None
    best_mp4 = tmp_path / ".best_scene.mp4"
    best_mp4.write_bytes(b"best")
    state: dict = {
        "status": "failed_max_retries",
        "video_path": None,
        "best_video_path": str(best_mp4),
        "best_code": "pass",
        "best_vlm_score": 8,
        "last_vlm_score": 5,
        "best_timeline_manifest": None,
        "timeline_manifest": {"entries": [{"beat_id": 1}]},
    }
    _restore_best_artifact(state, tmp_path)
    assert state["timeline_manifest"] is None

    # 2) Settings.build_narration_sync_config() reflects settings fields
    cfg = Settings(
        narration_sync_mode="total_duration_fallback",
        narration_lead_in_sec=0.2,
        narration_tail_pad_sec=0.5,
        narration_overflow_policy="retry",
        narration_max_overflow_sec=3.0,
        narration_max_overflow_ratio=1.5,
        narration_bookmarks_enabled=True,
        narration_tts_cache_dir="example-cache",
    ).build_narration_sync_config()
    assert cfg.sync_mode == "total_duration_fallback"
    assert cfg.lead_in_sec == 0.2
    assert cfg.tail_pad_sec == 0.5
    assert cfg.overflow_policy == "retry"
    assert cfg.max_overflow_sec == 3.0
    assert cfg.max_overflow_ratio == 1.5
    assert cfg.enable_bookmarks
    assert cfg.cache_dir == "example-cache"

    # 3) merge_scene_subtitles uses Scene 1's manifest.total_video_sec when video file is absent
    plan = _sample_plan(tmp_path)
    ms_dir = tmp_path / "ms_offset"
    s1 = ms_dir / "scene_1"
    s2 = ms_dir / "scene_2"
    s1.mkdir(parents=True)
    s2.mkdir(parents=True)
    (s1 / "narration.json").write_text(plan.model_dump_json(), encoding="utf-8")
    (s2 / "narration.json").write_text(plan.model_dump_json(), encoding="utf-8")
    (s1 / "timeline_manifest.json").write_text(
        TimelineManifest(
            total_video_sec=10.0,
            entries=[
                BeatTimelineEntry(
                    beat_id=1,
                    video_start_sec=0.0,
                    video_end_sec=4.0,
                    audio_start_sec=0.10,
                    audio_end_sec=2.10,
                    audio_duration_sec=2.0,
                ),
                BeatTimelineEntry(
                    beat_id=2,
                    video_start_sec=4.0,
                    video_end_sec=7.0,
                    audio_start_sec=4.10,
                    audio_end_sec=5.60,
                    audio_duration_sec=1.5,
                ),
                BeatTimelineEntry(
                    beat_id=3,
                    video_start_sec=7.0,
                    video_end_sec=10.0,
                    audio_start_sec=7.10,
                    audio_end_sec=8.10,
                    audio_duration_sec=1.0,
                ),
            ],
        ).model_dump_json(),
        encoding="utf-8",
    )
    out_vtt = ms_dir / "subtitles.vtt"
    merge_scene_subtitles(
        [
            SceneRunResult(index=1, title="S1", prompt="p", status="succeeded", attempts=1),
            SceneRunResult(index=2, title="S2", prompt="p", status="succeeded", attempts=1),
        ],
        ms_dir,
        out_vtt,
    )
    # Scene 2's first cue must start at 10.0s (Scene 1's manifest.total_video_sec), not 5.6s
    assert "00:00:10.000 --> 00:00:12.000" in out_vtt.read_text(encoding="utf-8")


def test_checkpoint_keeps_narration_and_rolls_back_failed_fix(tmp_path: Path, monkeypatch) -> None:
    from manim_harness.verify.vlm_reviewer import VLMReviewResult

    scene = """from manim import *
class Demo(Scene):
    def construct(self):
        with self.narration_beat(1) as tracker:
            self.play(Create(Circle()), run_time=tracker.duration)
"""
    llm = MagicMock()
    llm.complete.side_effect = [
        (json.dumps([{"text": "画<bookmark mark='circle'/>圆"}]), 1, 2),
        (scene, 1, 2),
        ("from manim import *\nclass Broken(Scene):\n    def construct(self):\n        (", 1, 2),
    ]
    runner = MagicMock()
    video = tmp_path / "GeneratedScene.mp4"
    video.write_bytes(b"silent")
    entry = BeatTimelineEntry(
        beat_id=1,
        video_start_sec=0,
        video_end_sec=2.45,
        audio_start_sec=0.1,
        audio_end_sec=2.1,
        audio_duration_sec=2,
    )
    manifest = TimelineManifest(total_video_sec=2.45, entries=[entry]).model_dump()
    runner.run.return_value = SandboxResult(
        success=True,
        exit_code=0,
        video_path=video,
        timeline_manifest=manifest,
    )
    vlm = MagicMock()
    vlm.review.side_effect = [
        RuntimeError("interrupted"),
        VLMReviewResult(passed=False, score=6, formatted_feedback="Improve layout"),
    ]

    def synth(text, voice, path, *, return_timings):
        path.write_bytes(b"spoken")
        return path, []

    synthesis = MagicMock(side_effect=synth)
    monkeypatch.setattr("manim_harness.audio.tts.synthesize_edge_tts", synthesis)
    monkeypatch.setattr("manim_harness.audio.tts.probe_media_duration", lambda *a, **kw: 2)
    fallback = MagicMock()
    monkeypatch.setattr("manim_harness.audio.tts.stitch_narration_audio", fallback)
    mixed = tmp_path / "narration_timeline.mp3"
    mixed.write_bytes(b"mixed")
    mix = MagicMock(return_value=mixed)
    monkeypatch.setattr("manim_harness.agent.graph.stitch_audio_from_timeline", mix)
    options = {
        "prompt": "画圆",
        "output_dir": tmp_path,
        "runner": runner,
        "llm_client": llm,
        "vlm_reviewer": vlm,
        "max_retries": 2,
        "enable_layout_probe": False,
        "enable_memory": False,
        "checkpoint_db": tmp_path / "checkpoints.db",
        "mux_fn": lambda vp, ap, out: (out.write_bytes(vp.read_bytes() + ap.read_bytes()), out)[1],
    }
    with pytest.raises(RuntimeError, match="interrupted"):
        run_pipeline(
            **options,
            enable_narration=True,
            narration_sync_config=NarrationSyncConfig(enable_bookmarks=True, cache_dir=""),
        )
    fallback.assert_not_called()
    mix.assert_not_called()
    assert not (tmp_path / "subtitles.vtt").exists()
    state = run_pipeline(**options, resume=True)
    synthesis.assert_called_once()
    runner.run.assert_called_once()
    assert runner.run.call_args.kwargs["narration_beats"]["beats"]["1"]["bookmarks"] == {
        "circle": 1.0
    }
    mix.assert_called_once()
    assert state["used_best_rollback"]
    assert state["timeline_manifest"] == manifest
    assert "class Demo" in (tmp_path / "scene.py").read_text()
    assert Path(state["video_path"]).read_bytes() == b"silentmixed"
    assert "画圆" in (tmp_path / "subtitles.vtt").read_text()


def test_run_pipeline_supports_injected_timeline_stitch_fn_with_mux_fn(tmp_path: Path) -> None:
    plan = _sample_plan(tmp_path)
    video_path = tmp_path / "Demo.mp4"
    video_path.write_bytes(b"silent")
    manifest = {
        "sync_mode": "beat_timeline",
        "total_video_sec": 7.25,
        "entries": [
            {
                "beat_id": 1,
                "video_start_sec": 0.0,
                "video_end_sec": 2.45,
                "audio_start_sec": 0.1,
                "audio_end_sec": 2.1,
                "audio_duration_sec": 2.0,
                "wait_padded_sec": 0.45,
                "overflow_sec": 0.0,
            },
            {
                "beat_id": 2,
                "video_start_sec": 2.45,
                "video_end_sec": 4.4,
                "audio_start_sec": 2.55,
                "audio_end_sec": 4.05,
                "audio_duration_sec": 1.5,
                "wait_padded_sec": 0.45,
                "overflow_sec": 0.0,
            },
            {
                "beat_id": 3,
                "video_start_sec": 4.4,
                "video_end_sec": 7.25,
                "audio_start_sec": 4.5,
                "audio_end_sec": 5.5,
                "audio_duration_sec": 1.0,
                "wait_padded_sec": 0.45,
                "overflow_sec": 0.0,
            },
        ],
    }

    llm = MagicMock()
    llm.complete.return_value = (
        "```python\nfrom manim import *\n\nclass Demo(Scene):\n    def construct(self):\n        pass\n```",
        10,
        20,
    )
    runner = MagicMock()
    runner.config.image = "manim-harness-sandbox:latest"
    runner.run.return_value = SandboxResult(
        success=True,
        exit_code=0,
        video_path=video_path,
        timeline_manifest=manifest,
    )

    stitch_calls: list[Path] = []

    def fake_timeline_stitch(p: NarrationPlan, m: TimelineManifest, out: Path) -> Path:
        assert len(p.beats) == 3
        assert len(m.entries) == 3
        stitch_calls.append(out)
        out.write_bytes(b"timeline_mp3")
        return out

    state = run_pipeline(
        prompt="Draw axes and curve",
        output_dir=tmp_path,
        runner=runner,
        llm_client=llm,
        enable_layout_probe=False,
        enable_vlm_review=False,
        enable_memory=False,
        enable_narration=True,
        narration_builder=lambda **_: plan,
        timeline_stitch_fn=fake_timeline_stitch,
        mux_fn=lambda vp, ap, out: (out.write_bytes(vp.read_bytes() + ap.read_bytes()), out)[1],
    )

    assert len(stitch_calls) == 1
    assert state["status"] == "succeeded"
    assert Path(state["video_path"]).read_bytes() == b"silenttimeline_mp3"
    assert (tmp_path / "timeline_manifest.json").is_file()
    assert (tmp_path / "subtitles.vtt").is_file()
    trace = json.loads((tmp_path / "trace.json").read_text(encoding="utf-8"))
    assert trace["narration_sync_mode"] == "beat_timeline"
