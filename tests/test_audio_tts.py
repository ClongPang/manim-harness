"""Unit tests for Edge TTS voiceover timing constraints and pipeline muxing."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock

from manim_harness.agent.graph import run_pipeline
from manim_harness.audio.tts import (
    NarrationBeat,
    NarrationPlan,
    WordTiming,
    build_narration_plan,
    compute_beat_timing,
    format_narration_timing_prompt,
    format_vtt_timestamp,
    render_webvtt,
    resolve_tts_voice,
    strip_and_parse_bookmarks,
    synthesize_edge_tts,
)
from manim_harness.sandbox.docker_runner import SandboxResult


class FakeNarrationAndSceneLLM:
    def __init__(self, responses: list[tuple[str, int, int]]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages: list[dict[str, str]], model: str) -> tuple[str, int, int]:
        self.calls.append(messages)
        return self._responses.pop(0)


def test_resolve_tts_voice_and_compute_beat_timing() -> None:
    assert resolve_tts_voice("用中文讲解梯度下降") == "zh-CN-XiaoxiaoNeural"
    assert resolve_tts_voice("Explain gradient descent") == "en-US-AriaNeural"
    assert resolve_tts_voice("Explain gradient descent", voice="en-US-GuyNeural") == "en-US-GuyNeural"
    assert resolve_tts_voice("Explain", voice="auto") == "en-US-AriaNeural"

    for dur in (0.8, 1.5, 3.2, 6.0):
        run_t, wait_t, total_t = compute_beat_timing(dur, pause_sec=0.4)
        assert run_t >= 0.6
        assert wait_t >= 0.3
        assert round(run_t + wait_t, 2) == total_t
        assert abs(total_t - (max(0.8, dur) + 0.4)) < 0.02


def test_build_narration_plan_and_prompt_formatting(tmp_path: Path) -> None:
    llm = FakeNarrationAndSceneLLM(
        [
            (
                """```json
[
  {"text": "First draw the parabola.", "visual_cue": "Create Axes and parabola"},
  {"text": "Next slide the tangent line down.", "visual_cue": "Move dot and tangent"}
]
```""",
                40,
                55,
            )
        ]
    )

    durations = {"beat_01.mp3": 2.4, "beat_02.mp3": 3.2}

    def fake_synth(text: str, voice: str, out_path: Path) -> Path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"mp3-" + text.encode("utf-8"))
        return out_path

    def fake_dur(p: Path) -> float:
        return durations[p.name]

    def fake_stitch(paths: list[Path], out_mp3: Path, pause_sec: float) -> Path:
        out_mp3.write_bytes(b"".join(p.read_bytes() for p in paths))
        return out_mp3

    plan = build_narration_plan(
        prompt="Animate gradient descent",
        output_dir=tmp_path,
        llm_client=llm,
        model="deepseek/deepseek-flash",
        pause_sec=0.4,
        synth_fn=fake_synth,
        duration_fn=fake_dur,
        stitch_fn=fake_stitch,
    )

    assert plan.voice == "en-US-AriaNeural"
    assert len(plan.beats) == 2
    assert plan.total_duration_sec == round((2.4 + 0.4) + (3.2 + 0.4), 2)
    assert plan.audio_path == str(tmp_path / "narration.mp3")
    assert (tmp_path / "narration.json").exists()
    vtt_path = tmp_path / "subtitles.vtt"
    assert vtt_path.exists()
    vtt_text = vtt_path.read_text(encoding="utf-8")
    assert vtt_text.startswith("WEBVTT\n\n")
    assert "00:00:00.000 --> 00:00:02.400" in vtt_text
    assert "00:00:02.800 --> 00:00:06.000" in vtt_text
    assert "First draw the parabola." in vtt_text
    assert format_vtt_timestamp(3661.25) == "01:01:01.250"
    assert render_webvtt([]) == "WEBVTT\n\n"

    prompt_block = format_narration_timing_prompt(plan)
    assert "Audio Narration Timing Constraints" in prompt_block
    assert "run_time=tracker.duration * 0.3" in prompt_block
    assert "run_time=tracker.get_remaining_duration()" in prompt_block
    assert "tracker.get_remaining_duration() / (n - i)" in prompt_block
    assert "self.wait(" not in prompt_block
    assert "bookmark" not in prompt_block
    assert "bookmark" not in llm.calls[0][0]["content"]
    fallback = format_narration_timing_prompt(plan, use_beat_context=False)
    assert f"run_time={plan.beats[0].target_run_time:.2f}" in fallback
    assert f"self.wait({plan.beats[1].target_wait_time:.2f})" in fallback
    assert "tracker" not in fallback
    assert f"{plan.total_duration_sec:.2f}s" in prompt_block


def test_run_pipeline_with_narration_injects_constraints_and_muxes(tmp_path: Path) -> None:
    broken_code = """```python
from manim import *
class BadScene(Scene):
    def construct(self):
        ShowCreation(Circle())
```"""
    clean_code = """```python
from manim import *
class GoodScene(Scene):
    def construct(self):
        self.play(Create(Circle()), run_time=2.4)
        self.wait(1.2)
```"""

    llm = FakeNarrationAndSceneLLM([(broken_code, 80, 100), (clean_code, 90, 110)])

    audio_mp3 = tmp_path / "narration.mp3"
    audio_mp3.write_bytes(b"fake-audio")

    def fake_builder(**kwargs) -> NarrationPlan:
        return NarrationPlan(
            voice="en-US-AriaNeural",
            beats=[
                NarrationBeat(
                    index=1,
                    text="Draw the circle smoothly.",
                    visual_cue="Create Circle",
                    audio_path=str(audio_mp3),
                    audio_duration_sec=3.2,
                    target_run_time=2.4,
                    target_wait_time=1.2,
                    total_sec=3.6,
                )
            ],
            audio_path=str(audio_mp3),
            total_duration_sec=3.6,
            prompt_tokens=30,
            completion_tokens=40,
        )

    silent_mp4 = tmp_path / "GoodScene.mp4"
    silent_mp4.write_bytes(b"silent-mp4")
    runner = MagicMock()
    runner.config.image = "manim-harness-sandbox:latest"
    runner.run.return_value = SandboxResult(
        success=True,
        exit_code=0,
        video_path=silent_mp4,
        duration_seconds=1.1,
    )

    mux_calls: list[tuple[Path, Path, Path]] = []

    def fake_mux(vp: Path, ap: Path, out: Path) -> Path:
        mux_calls.append((vp, ap, out))
        out.write_bytes(b"muxed-mp4-with-aac")
        return out

    events: list[dict] = []
    state = run_pipeline(
        prompt="Draw a circle",
        output_dir=tmp_path,
        runner=runner,
        llm_client=llm,
        enable_precheck=True,
        enable_layout_probe=False,
        enable_vlm_review=False,
        enable_memory=False,
        enable_narration=True,
        tts_voice="en-US-AriaNeural",
        narration_builder=fake_builder,
        mux_fn=fake_mux,
        on_event=lambda ev: events.append(ev),
    )

    assert state["status"] == "succeeded"
    # Verify timing constraints were passed into both generate and fix LLM calls
    assert len(llm.calls) == 2
    for call in llm.calls:
        assert "with self.narration_beat(1) as tracker:" in call[1]["content"]
        assert "run_time=tracker.get_remaining_duration()" in call[1]["content"]

    assert len(mux_calls) == 1
    assert state["video_path"] == str(tmp_path / "GeneratedScene_narrated.mp4")
    assert Path(state["video_path"]).read_bytes() == b"muxed-mp4-with-aac"

    trace = json.loads((tmp_path / "trace.json").read_text(encoding="utf-8"))
    assert trace["enable_narration"] is True
    assert trace["tts_voice"] == "en-US-AriaNeural"
    assert trace["narration_duration_sec"] == 3.6
    assert trace["narration_beats"] == 1
    assert trace["total_prompt_tokens"] == 30 + 80 + 90

    ev_types = [e["type"] for e in events]
    assert "narration_started" in ev_types
    assert "narration_ready" in ev_types


def test_bookmark_offsets_and_linear_fallback(tmp_path: Path) -> None:
    raw = """  画出  <bookmark mark='a'/> 切线<bookmark mark="b"/>。<bookmark mark='a'/>"""
    clean, offsets = strip_and_parse_bookmarks(raw)
    assert clean == "画出 切线。"
    assert offsets == {"a": 3, "b": 5}
    llm = FakeNarrationAndSceneLLM([(json.dumps([{"text": raw}]), 12, 20)])

    def synth(text: str, voice: str, output: Path) -> Path:
        assert text == clean
        output.write_bytes(b"audio")
        return output

    plan = build_narration_plan(
        prompt="画切线",
        output_dir=tmp_path,
        llm_client=llm,
        model="test",
        enable_bookmarks=True,
        synth_fn=synth,
        duration_fn=lambda _: 3.0,
        stitch_fn=lambda *_: None,
    )
    assert "<bookmark" in llm.calls[0][0]["content"]
    beat = plan.beats[0]
    assert beat.bookmarks == {"a": 1.5, "b": 2.5}
    assert beat.raw_text == raw.strip()
    assert beat.word_timings == []
    assert beat.text == beat.visual_cue == clean
    assert "<bookmark" not in (tmp_path / "subtitles.vtt").read_text()
    assert 'tracker.time_until_bookmark("a")' in format_narration_timing_prompt(plan)
    assert "bookmark" not in format_narration_timing_prompt(plan, use_beat_context=False)


def test_stream_and_cache_remap_repeated_words(tmp_path: Path, monkeypatch) -> None:
    calls = []

    class FakeCommunicate:
        def __init__(self, *, text, voice, boundary):
            calls.append((text, voice, boundary))

        async def stream(self):
            yield {"type": "audio", "data": b"one"}
            for offset in (1_000_000, 13_000_000):
                yield {
                    "type": "WordBoundary",
                    "text": "go",
                    "offset": offset,
                    "duration": 6_000_000,
                }
            yield {"type": "audio", "data": b"two"}

    monkeypatch.setattr("edge_tts.Communicate", FakeCommunicate)
    cache = tmp_path / "cache"

    def build(index: int) -> NarrationBeat:
        raw = (
            "go <bookmark mark='second'/>g<bookmark mark='inside'/>o"
            if index % 2
            else "<bookmark mark='first'/>go go"
        )
        llm = FakeNarrationAndSceneLLM([(json.dumps([{"text": raw}]), 1, 2)])
        plan = build_narration_plan(
            prompt="go",
            output_dir=tmp_path / str(index),
            llm_client=llm,
            model="test",
            enable_bookmarks=True,
            cache_dir=cache,
            duration_fn=lambda _: 2.0,
            stitch_fn=lambda *_: None,
        )
        return plan.beats[0]

    with ThreadPoolExecutor(max_workers=4) as pool:
        beats = list(pool.map(build, range(4)))
    beats.append(build(4))
    assert calls == [("go go", "en-US-AriaNeural", "WordBoundary")]
    assert not list(cache.glob("*.tmp"))
    for i, beat in enumerate(beats):
        assert Path(beat.audio_path).read_bytes() == b"onetwo"
        assert beat.text == "go go"
        assert [(w.char_start, w.char_end) for w in beat.word_timings] == [(0, 2), (3, 5)]
        assert beat.bookmarks == ({"second": 1.3, "inside": 1.6} if i % 2 else {"first": 0.1})

    output = tmp_path / "legacy.mp3"
    assert synthesize_edge_tts("go go", "en-US-AriaNeural", output) == output

    cached_audio = next(cache.glob("*.mp3"))
    for index, damaged in enumerate((b"", b"broken"), start=5):
        cached_audio.write_bytes(damaged)
        assert Path(build(index).audio_path).read_bytes() == b"onetwo"
        assert cached_audio.read_bytes() == b"onetwo"
    assert len(calls) == 4  # One initial synthesis, legacy API, two cache repairs.


def test_skip_tag_only_beats_and_align_word_timings_without_offsets(tmp_path: Path) -> None:
    script = [
        {"text": "<bookmark mark='empty'/>"},
        {"text": "画出<bookmark mark='切线'/>切线<bookmark/>。"},
    ]
    llm = FakeNarrationAndSceneLLM([(json.dumps(script), 2, 3)])

    def synth(text, voice, output):
        assert text == "画出切线。"
        output.write_bytes(b"audio")
        return output, [
            WordTiming(text="画出", start_sec=0.1, duration_sec=0.6),
            WordTiming(text="切线", start_sec=1.6, duration_sec=0.3),
        ]

    plan = build_narration_plan(
        prompt="画切线",
        output_dir=tmp_path,
        llm_client=llm,
        model="test",
        max_beats=1,
        enable_bookmarks=True,
        synth_fn=synth,
        duration_fn=lambda _: 2,
        stitch_fn=lambda *_: None,
    )
    assert len(plan.beats) == 1
    assert plan.beats[0].bookmarks == {"切线": 1.6}
    assert "<bookmark" not in (tmp_path / "subtitles.vtt").read_text()


def test_align_words_case_insensitive_fallback_maps_bookmark(tmp_path: Path) -> None:
    script = [
        {
            "text": "Draw the <bookmark mark='gd'/>Gradient Descent curve",
            "visual_cue": "Draw curve",
        }
    ]
    llm = FakeNarrationAndSceneLLM([(json.dumps(script), 2, 3)])

    def synth(text: str, voice: str, output: Path) -> tuple[Path, list[WordTiming]]:
        assert text == "Draw the Gradient Descent curve"
        output.write_bytes(b"audio")
        return output, [
            WordTiming(text="Draw", start_sec=0.0, duration_sec=0.3),
            WordTiming(text="the", start_sec=0.3, duration_sec=0.2),
            WordTiming(text="gradient", start_sec=0.55, duration_sec=0.4),
            WordTiming(text="DESCENT", start_sec=0.95, duration_sec=0.4),
            WordTiming(text="curve", start_sec=1.35, duration_sec=0.35),
        ]

    plan = build_narration_plan(
        prompt="Gradient descent",
        output_dir=tmp_path,
        llm_client=llm,
        model="test",
        max_beats=1,
        enable_bookmarks=True,
        synth_fn=synth,
        duration_fn=lambda _: 2.0,
        stitch_fn=lambda *_: None,
    )
    assert plan.beats[0].bookmarks == {"gd": 0.55}
    assert plan.beats[0].word_timings[2].char_start == 9
    assert plan.beats[0].word_timings[3].char_start == 18
